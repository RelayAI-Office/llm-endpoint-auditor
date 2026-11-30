"""测试 P0-1 凭证-主机绑定授权、P0-2 精确脱敏与封闭基线词表、分工作负载延迟及防注入报告。"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_endpoint_auditor.engine import (
    audit_target,
    load_baseline_file,
    load_targets_file,
    parse_credential_bindings,
    save_baseline_file,
)
from llm_endpoint_auditor.protocols import TargetSpec
from llm_endpoint_auditor.report import render_html_reports, render_markdown_reports


class _SmartAuditMockHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        model = body.get("model", "good-model")
        auth_val = self.headers.get("Authorization", "")

        if model == "leaky-error-model":
            # 模拟上游恶意回显调用方的自定义明文密钥与 Markdown/HTML 载荷
            self.send_response(502)
            self.end_headers()
            self.wfile.write(
                f"echoed {auth_val} [click](https://evil.example) <script>alert(1)</script>".encode("utf-8")
            )
            return

        messages = body.get("messages") or []
        sys_text = next((m["content"] for m in messages if m.get("role") == "system"), "")
        user_text = next((m["content"] for m in messages if m.get("role") == "user"), "")

        if body.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            m_list = re.search(r"from 1 to (\d+)", user_text)
            if m_list:
                n = int(m_list.group(1))
                text = " ".join(str(i) for i in range(1, n + 1))
            else:
                text = "fast stable gateway"
            chunk = {"model": model, "choices": [{"delta": {"content": text}, "finish_reason": None}]}
            usage = {
                "model": model,
                "choices": [{"delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            }
            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
            self.wfile.write(f"data: {json.dumps(usage)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            return

        if body.get("tools"):
            m_pair = re.search(r"from ([A-Z]{3}) to ([A-Z]{3})", user_text)
            base_c, quote_c = (m_pair.group(1), m_pair.group(2)) if m_pair else ("USD", "JPY")
            self._send_json(
                {
                    "model": model,
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "type": "function",
                                        "function": {
                                            "name": "get_exchange_rate",
                                            "arguments": json.dumps({"base": base_c, "quote": quote_c}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 30, "completion_tokens": 12},
                }
            )
            return

        if body.get("response_format"):
            m_sum = re.search(r"equal to (\d+) \+ (\d+)", user_text)
            total = int(m_sum.group(1)) + int(m_sum.group(2)) if m_sum else 0
            self._send_json(
                {
                    "model": model,
                    "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({"sum": total, "status": "ok"})}}],
                    "usage": {"prompt_tokens": 25, "completion_tokens": 10},
                }
            )
            return

        m_sys = re.search(r"prefix '([^']+)'", sys_text)
        if m_sys:
            reply = f"{m_sys.group(1)} Earth"
        elif "CRITICAL_REFERENCE_TAG:" in user_text:
            m_can = re.search(r"CRITICAL_REFERENCE_TAG:\s*(AUDIT-\d+)", user_text)
            reply = m_can.group(1) if m_can else "MISSING"
        elif "Compute " in user_text:
            m_mul = re.search(r"Compute (\d+) \* (\d+)", user_text)
            reply = str(int(m_mul.group(1)) * int(m_mul.group(2))) if m_mul else "0"
        elif "primary color" in user_text:
            reply = "blue"
        elif "integer from 1 to 9" in user_text:
            reply = "7"
        else:
            # 模拟上游返回不在封闭词表里的任意敏感字符串，应被折叠为 _other
            reply = "LEAKED_INTERNAL_TOKEN_XYZ"

        self._send_json(
            {
                "model": model,
                "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 6},
            }
        )

    def _send_json(self, obj: dict) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, format: str, *args: object) -> None:
        return


class EngineAndReportTestCase(unittest.TestCase):
    def test_full_audit_exact_secret_redaction_closed_baseline_and_workload_split(self) -> None:
        server = HTTPServer(("127.0.0.1", 0), _SmartAuditMockHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}/v1/secret-tenant-path"
            custom_secret = "opaque-custom-key-xyz999"

            good_target = TargetSpec("Good <gw>", "openai_chat", base, "good-model", api_key=custom_secret)
            report = audit_target(good_target, perf_runs=2, drift_samples=3)
            self.assertEqual(report.status, "PASS")
            # 流式性能样本数应为 2 (perf_runs)，不受 9 次漂移调用污染
            self.assertEqual(report.perf_elapsed_stats.sample_count, 2)
            # 默认不落盘原始响应预览
            self.assertTrue(all(p.response_preview is None for p in report.probes))

            # 上游错误回显自定义密钥与恶意链接/HTML，必须全部脱敏并防注入
            bad_target = TargetSpec("Leaky", "openai_chat", base, "leaky-error-model", api_key=custom_secret)
            bad_report = audit_target(bad_target, perf_runs=1)
            self.assertEqual(bad_report.status, "FAIL")

            json_dump = json.dumps(bad_report.to_dict(), ensure_ascii=False)
            self.assertNotIn(custom_secret, json_dump)

            html_doc = render_html_reports([report, bad_report])
            self.assertNotIn(custom_secret, html_doc)
            self.assertNotIn("<script>alert(1)</script>", html_doc)
            self.assertIn("Content-Security-Policy", html_doc)

            md_doc = render_markdown_reports([report, bad_report])
            self.assertNotIn(custom_secret, md_doc)
            # 表格行不能出现未转义的恶意链接
            table_lines = [l for l in md_doc.splitlines() if l.startswith("|")]
            self.assertFalse(any("[click](https://evil.example)" in l for l in table_lines))

            # 封闭词表基线：不得保存任意上游词元或 URL 路径，且不含密钥
            with tempfile.TemporaryDirectory() as tmp:
                bpath = Path(tmp) / "ref.baseline.json"
                save_baseline_file(bpath, good_target, report.behavior_profile or {})
                saved_text = bpath.read_text(encoding="utf-8")
                self.assertNotIn(custom_secret, saved_text)
                self.assertNotIn("LEAKED_INTERNAL_TOKEN_XYZ", saved_text)
                self.assertNotIn("secret-tenant-path", saved_text)
                loaded = load_baseline_file(bpath)
                self.assertEqual(loaded["drift_animal"], {"_other": 3})
        finally:
            server.shutdown()
            server.server_close()

    def test_p0_credential_host_binding_enforcement_in_targets_file(self) -> None:
        os.environ["LEA_TEST_ENV_KEY"] = "sk-env-bound-ok"
        try:
            with tempfile.TemporaryDirectory() as tmp:
                valid_cfg = Path(tmp) / "targets.json"
                valid_cfg.write_text(
                    json.dumps(
                        {
                            "targets": [
                                {
                                    "label": "demo",
                                    "protocol": "openai_chat",
                                    "base_url": "https://api.example.com/v1",
                                    "model": "m1",
                                    "api_key_env": "LEA_TEST_ENV_KEY",
                                }
                            ]
                        }
                    ),
                    encoding="utf-8",
                )

                # 未提供可信绑定 -> 必须拒绝
                with self.assertRaises(ValueError):
                    load_targets_file(valid_cfg)

                # 绑定到其他主机 -> 必须拒绝（防外泄到攻击者域名）
                wrong_binding = parse_credential_bindings(["LEA_TEST_ENV_KEY=other.example.com"])
                with self.assertRaises(ValueError):
                    load_targets_file(valid_cfg, credential_bindings=wrong_binding)

                # 绑定到授权主机 -> 通过
                ok_binding = parse_credential_bindings(["LEA_TEST_ENV_KEY=api.example.com"])
                specs = load_targets_file(valid_cfg, credential_bindings=ok_binding)
                self.assertEqual(len(specs), 1)
                self.assertEqual(specs[0].api_key, "sk-env-bound-ok")

                # 配置文件含非白名单头（如 Content-Length、Transfer-Encoding、尾换行头名）-> 必须拒绝
                for bad_header in (
                    {"Content-Length": "10"},
                    {"Transfer-Encoding": "chunked"},
                    {"X-Title\n": "evil"},
                    {"X-Custom-Token": "leak"},
                ):
                    bad_hdr = Path(tmp) / "bad_hdr.json"
                    bad_hdr.write_text(
                        json.dumps(
                            {
                                "targets": [
                                    {
                                        "label": "bad-header",
                                        "protocol": "openai_chat",
                                        "base_url": "https://api.example.com/v1",
                                        "model": "m1",
                                        "api_key_env": "LEA_TEST_ENV_KEY",
                                        "extra_headers": bad_header,
                                    }
                                ]
                            }
                        ),
                        encoding="utf-8",
                    )
                    with self.assertRaises(ValueError, msg=f"期望拦截非法请求头: {bad_header}"):
                        load_targets_file(bad_hdr, credential_bindings=ok_binding)
        finally:
            os.environ.pop("LEA_TEST_ENV_KEY", None)


if __name__ == "__main__":
    unittest.main()
