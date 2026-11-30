"""测试四协议严格终态、Chat 缺 [DONE] 截断、Responses incomplete、Gemini thought=True 隔离与重定向阻断。"""

from __future__ import annotations

import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_endpoint_auditor.protocols import (
    ProbeRequest,
    TargetSpec,
    build_endpoint_url,
    execute_probe_call,
)


class _MultiProtocolMockHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))

        if self.path.startswith("/redirect"):
            self.send_response(302)
            self.send_header("Location", "https://evil.example.com/steal")
            self.end_headers()
            return

        if self.path == "/v1/chat/completions":
            if body.get("stream"):
                # 复现 P1-7：收到 finish_reason 但未收到 [DONE] 即 EOF，必须判不完整
                if body.get("model") == "missing-done":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: {"choices":[{"delta":{"content":"1 2 3 4"},"finish_reason":"stop"}]}\n\n')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'data: {"model":"gpt-mock","choices":[\n'
                    b'data:   {"delta":{"content":"1 2 3 4"}}\n'
                    b'data: ]}\r\n\r\n'
                    b'data: {"choices":[],"usage":{"prompt_tokens":12,"completion_tokens":6}}\n\n'
                    b'data: [DONE]\n\n'
                )
                return
            self._send_json(
                {
                    "model": "gpt-mock",
                    "choices": [{"finish_reason": "stop", "message": {"content": "42"}}],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            )
            return

        if self.path == "/v1/responses":
            if body.get("model") == "incomplete-resp":
                self._send_json({"model": "resp-mock", "status": "incomplete", "output": []})
                return
            if body.get("stream"):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"hello"}\n\n'
                    b'event: response.completed\ndata: {"type":"response.completed","response":{"model":"resp-mock","status":"completed","usage":{"input_tokens":11,"output_tokens":5}}}\n\n'
                )
                return
            self._send_json(
                {
                    "model": "resp-mock",
                    "status": "completed",
                    "output": [{"type": "message", "content": [{"type": "output_text", "text": "resp-ok"}]}],
                    "usage": {"input_tokens": 15, "output_tokens": 7},
                }
            )
            return

        if self.path == "/v1/messages":
            if not self.headers.get("x-api-key") or not self.headers.get("anthropic-version"):
                self.send_response(401)
                self.end_headers()
                return
            if body.get("stream"):
                if body.get("model") == "fake-done-claude":
                    # Anthropic 流不能用 [DONE] 冒充 message_stop
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    self.wfile.write(b'data: [DONE]\n\n')
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                self.wfile.write(
                    b'event: message_start\ndata: {"type":"message_start","message":{"model":"claude-mock","usage":{"input_tokens":14,"cache_read_input_tokens":6}}}\n\n'
                    b'event: content_block_delta\ndata: {"type":"content_block_delta","delta":{"type":"text_delta","text":"hi"}}\n\n'
                    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n'
                    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
                )
                return
            self._send_json(
                {
                    "model": "claude-mock",
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "claude-ok"}],
                    "usage": {"input_tokens": 18, "cache_read_input_tokens": 2, "output_tokens": 9},
                }
            )
            return

        if "/v1beta/models/" in self.path:
            if not self.headers.get("x-goog-api-key") or "key=" in self.path:
                self.send_response(400)
                self.end_headers()
                return
            if "streamGenerateContent" in self.path:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                # 第一块是 thought=True 思考文本，不能混入可见正文
                self.wfile.write(
                    b'data: {"modelVersion":"gemini-mock","candidates":[{"content":{"parts":[{"text":"hidden-thought","thought":true}]}}]}\n\n'
                    b'data: {"modelVersion":"gemini-mock","candidates":[{"content":{"parts":[{"text":"gem-stream"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":9,"candidatesTokenCount":3,"thoughtsTokenCount":5}}\n\n'
                )
                return
            self._send_json(
                {
                    "modelVersion": "gemini-mock",
                    "candidates": [
                        {
                            "finishReason": "STOP",
                            "content": {
                                "parts": [
                                    {"text": "internal-thought", "thought": True},
                                    {"text": "gemini-ok"},
                                ]
                            },
                        }
                    ],
                    "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4, "thoughtsTokenCount": 6},
                }
            )
            return

        self.send_response(404)
        self.end_headers()

    def _send_json(self, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: object) -> None:
        return


class ProtocolsTestCase(unittest.TestCase):
    def test_gemini_url_normalizes_action_without_embedding_key(self) -> None:
        url = build_endpoint_url(
            "gemini_generate",
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
            "gemini-2.5-flash",
            stream=True,
        )
        self.assertEqual(
            url,
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse",
        )
        self.assertNotIn("key=", url)

    def test_strict_protocol_terminals_and_gemini_thought_isolation(self) -> None:
        server = HTTPServer(("127.0.0.1", 0), _MultiProtocolMockHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"

            # 1. Redirect blocked
            redir = execute_probe_call(TargetSpec("r", "openai_chat", f"{base}/redirect", "m", api_key="k"), ProbeRequest("hi"))
            self.assertFalse(redir.ok)

            # 2. Chat missing [DONE] must fail
            miss_done = execute_probe_call(TargetSpec("t", "openai_chat", base, "missing-done", api_key="k"), ProbeRequest("hi", stream=True))
            self.assertFalse(miss_done.ok)
            self.assertFalse(miss_done.stream_complete)

            # 3. Responses incomplete status must fail
            inc = execute_probe_call(TargetSpec("i", "openai_responses", base, "incomplete-resp", api_key="k"), ProbeRequest("hi"))
            self.assertFalse(inc.ok)

            # 4. Anthropic stream rejects [DONE] as substitute for message_stop
            fake_done = execute_probe_call(TargetSpec("a", "anthropic_messages", base, "fake-done-claude", api_key="k"), ProbeRequest("hi", stream=True))
            self.assertFalse(fake_done.ok)

            # 5. Four protocols happy path + Gemini thought isolation + Anthropic cache sum
            gem_json = execute_probe_call(TargetSpec("g", "gemini_generate", base, "gemini-mock", api_key="k"), ProbeRequest("hi"))
            self.assertTrue(gem_json.ok)
            self.assertEqual(gem_json.text, "gemini-ok")
            self.assertEqual(gem_json.reasoning_text, "internal-thought")

            gem_stream = execute_probe_call(TargetSpec("g", "gemini_generate", base, "gemini-mock", api_key="k"), ProbeRequest("hi", stream=True))
            self.assertTrue(gem_stream.ok)
            self.assertEqual(gem_stream.text, "gem-stream")
            self.assertEqual(gem_stream.reasoning_text, "hidden-thought")

            ant_stream = execute_probe_call(TargetSpec("a", "anthropic_messages", base, "claude-mock", api_key="k"), ProbeRequest("hi", stream=True))
            self.assertTrue(ant_stream.ok)
            self.assertEqual(ant_stream.input_tokens, 20)  # 14 + 6 cache_read
            self.assertEqual(ant_stream.output_tokens, 4)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
