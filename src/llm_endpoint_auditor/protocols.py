"""四协议统一探测适配器：OpenAI Chat / OpenAI Responses / Anthropic Messages / Gemini GenerateContent。

关键协议保证：
- Gemini 使用 `x-goog-api-key` 请求头鉴权，URL 仅可带 `alt=sse`，绝不写入密钥；
- 严格按各协议规范判定流式与 JSON 终态：
  - `openai_chat` 流必须收到 `[DONE]`；
  - `openai_responses` 仅 `response.completed`（或 JSON `status == "completed"`）计为完成；
  - `anthropic_messages` 流必须收到 `message_stop`（不接受 `[DONE]`）；
  - `gemini_generate` 仅 `finishReason == "STOP"` 计为正常完成，且将 `thought=True` 文本隔离至 `reasoning_text`；
- 区分 `first_event_s`（首个协议有效事件）与 `ttft_s`（首个非思考可见正文片段）；
- 四协议在流式与非流式下均保留 reasoning/cache 细项并汇总。
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote, urlparse, urlunparse

from .http_client import (
    MAX_RESPONSE_BYTES,
    MAX_SSE_LINE_BYTES,
    open_no_redirect,
    redact_text,
    safe_read_http_error,
    validate_base_url,
    validate_timeout,
)

SUPPORTED_PROTOCOLS = (
    "openai_chat",
    "openai_responses",
    "anthropic_messages",
    "gemini_generate",
)


@dataclass(frozen=True)
class TargetSpec:
    """单个待审计端点配置（密钥仅存内存，不落盘）。"""

    label: str
    protocol: str
    base_url: str
    model: str
    api_key: str = ""
    api_key_env: str = ""
    max_tokens_param: str = "max_tokens"  # OpenAI Chat 可选 "max_tokens" 或 "max_completion_tokens"
    temperature_supported: bool = True
    extra_headers: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ProbeRequest:
    """协议无关的单次探针请求描述。"""

    user_prompt: str
    system_prompt: Optional[str] = None
    max_tokens: int = 256
    temperature: Optional[float] = 0.0
    json_mode: bool = False
    json_schema: Optional[Dict[str, Any]] = None
    tools: Optional[List[Dict[str, Any]]] = None
    stream: bool = False
    reasoning_effort: Optional[str] = None


@dataclass
class CallOutcome:
    """单次模型调用的规范化观测结果。"""

    ok: bool
    http_status: Optional[int]
    text: str = ""
    reasoning_text: str = ""
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    reported_model: Optional[str] = None
    system_fingerprint: Optional[str] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    reasoning_tokens: Optional[int] = None
    cache_read_tokens: Optional[int] = None
    cache_creation_tokens: Optional[int] = None
    ttft_s: Optional[float] = None
    first_event_s: Optional[float] = None
    elapsed_s: float = 0.0
    finish_reason: Optional[str] = None
    stream_complete: Optional[bool] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_endpoint_url(
    protocol: str,
    base_url: str,
    model: str,
    *,
    stream: bool = False,
    allow_insecure_http: bool = False,
) -> str:
    """按协议规范化目标请求完整 URL（不含任何密钥 query 参数）。"""
    if protocol not in SUPPORTED_PROTOCOLS:
        raise ValueError(f"不支持的协议 '{protocol}'，可选：{', '.join(SUPPORTED_PROTOCOLS)}")
    cleaned = validate_base_url(base_url, allow_insecure_http=allow_insecure_http)
    parsed = urlparse(cleaned)
    path = parsed.path.rstrip("/")

    if protocol == "openai_chat":
        if path.endswith("/chat/completions"):
            new_path = path
        elif path.endswith("/v1"):
            new_path = f"{path}/chat/completions"
        else:
            new_path = f"{path}/v1/chat/completions"
        return urlunparse((parsed.scheme, parsed.netloc, new_path, "", "", ""))

    if protocol == "openai_responses":
        if path.endswith("/responses"):
            new_path = path
        elif path.endswith("/v1"):
            new_path = f"{path}/responses"
        else:
            new_path = f"{path}/v1/responses"
        return urlunparse((parsed.scheme, parsed.netloc, new_path, "", "", ""))

    if protocol == "anthropic_messages":
        if path.endswith("/v1/messages"):
            new_path = path
        elif path.endswith("/v1"):
            new_path = f"{path}/messages"
        else:
            new_path = f"{path}/v1/messages"
        return urlunparse((parsed.scheme, parsed.netloc, new_path, "", "", ""))

    # gemini_generate：统一规范化，避免传入带 :generateContent/:streamGenerateContent 时重复拼接
    safe_model = quote(model.strip(), safe="")
    action = "streamGenerateContent" if stream else "generateContent"
    for known_action in (":generateContent", ":streamGenerateContent"):
        if path.endswith(known_action):
            new_path = path[: -len(known_action)] + f":{action}"
            query = "alt=sse" if stream else ""
            return urlunparse((parsed.scheme, parsed.netloc, new_path, "", query, ""))

    if "/v1beta" in path or "/v1/" in f"{path}/":
        new_path = f"{path}/models/{safe_model}:{action}"
    else:
        new_path = f"{path}/v1beta/models/{safe_model}:{action}"
    query = "alt=sse" if stream else ""
    return urlunparse((parsed.scheme, parsed.netloc, new_path, "", query, ""))


def _build_payload_and_headers(
    target: TargetSpec,
    probe: ProbeRequest,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """按协议和模型能力构造请求体与请求头。"""
    headers: Dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream" if probe.stream else "application/json",
        "User-Agent": "llm-endpoint-auditor/0.1.0",
    }
    for k, v in (target.extra_headers or {}).items():
        headers[str(k)] = str(v)

    proto = target.protocol
    send_temp = (
        probe.temperature is not None
        and target.temperature_supported
        and not probe.reasoning_effort
    )

    if proto == "openai_chat":
        headers["Authorization"] = f"Bearer {target.api_key}"
        messages: List[Dict[str, str]] = []
        if probe.system_prompt:
            messages.append({"role": "system", "content": probe.system_prompt})
        messages.append({"role": "user", "content": probe.user_prompt})
        token_key = (
            "max_completion_tokens"
            if target.max_tokens_param == "max_completion_tokens"
            else "max_tokens"
        )
        body: Dict[str, Any] = {
            "model": target.model,
            "messages": messages,
            token_key: probe.max_tokens,
            "stream": probe.stream,
        }
        if send_temp:
            body["temperature"] = probe.temperature
        if probe.json_mode:
            body["response_format"] = {"type": "json_object"}
        if probe.tools:
            body["tools"] = probe.tools
            body["tool_choice"] = "auto"
        if probe.stream:
            body["stream_options"] = {"include_usage": True}
        if probe.reasoning_effort:
            body["reasoning_effort"] = probe.reasoning_effort
        return body, headers

    if proto == "openai_responses":
        headers["Authorization"] = f"Bearer {target.api_key}"
        body = {
            "model": target.model,
            "input": probe.user_prompt,
            "max_output_tokens": probe.max_tokens,
            "stream": probe.stream,
        }
        if probe.system_prompt:
            body["instructions"] = probe.system_prompt
        if send_temp:
            body["temperature"] = probe.temperature
        if probe.json_mode:
            body["text"] = {"format": {"type": "json_object"}}
        if probe.tools:
            body["tools"] = [
                {
                    "type": "function",
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in probe.tools
                if isinstance(t, dict) and isinstance(t.get("function"), dict)
            ]
        if probe.reasoning_effort:
            body["reasoning"] = {"effort": probe.reasoning_effort}
        return body, headers

    if proto == "anthropic_messages":
        headers["x-api-key"] = target.api_key
        headers["anthropic-version"] = "2023-06-01"
        max_toks = max(probe.max_tokens, 2048) if probe.reasoning_effort else probe.max_tokens
        body = {
            "model": target.model,
            "max_tokens": max_toks,
            "messages": [{"role": "user", "content": probe.user_prompt}],
            "stream": probe.stream,
        }
        if probe.system_prompt:
            body["system"] = probe.system_prompt
        if send_temp:
            body["temperature"] = probe.temperature
        if probe.json_mode and probe.json_schema:
            body["output_config"] = {
                "format": {
                    "type": "json_schema",
                    "schema": probe.json_schema,
                }
            }
        if probe.reasoning_effort:
            body["thinking"] = {"type": "enabled", "budget_tokens": 1024}
        if probe.tools:
            body["tools"] = [
                {
                    "name": t["function"]["name"],
                    "description": t["function"].get("description", ""),
                    "input_schema": t["function"].get("parameters", {"type": "object", "properties": {}}),
                }
                for t in probe.tools
                if isinstance(t, dict) and isinstance(t.get("function"), dict)
            ]
        return body, headers

    # gemini_generate：强制通过 x-goog-api-key 传密钥
    headers["x-goog-api-key"] = target.api_key
    gen_cfg: Dict[str, Any] = {"maxOutputTokens": probe.max_tokens}
    if send_temp:
        gen_cfg["temperature"] = probe.temperature
    if probe.json_mode:
        gen_cfg["responseMimeType"] = "application/json"
    if probe.reasoning_effort:
        gen_cfg["thinkingConfig"] = {"thinkingBudget": 1024}
    body = {
        "contents": [{"role": "user", "parts": [{"text": probe.user_prompt}]}],
        "generationConfig": gen_cfg,
    }
    if probe.system_prompt:
        body["systemInstruction"] = {"parts": [{"text": probe.system_prompt}]}
    if probe.tools:
        body["tools"] = [
            {
                "functionDeclarations": [
                    {
                        "name": t["function"]["name"],
                        "description": t["function"].get("description", ""),
                        "parameters": t["function"].get("parameters", {"type": "object", "properties": {}}),
                    }
                    for t in probe.tools
                    if isinstance(t, dict) and isinstance(t.get("function"), dict)
                ]
            }
        ]
    return body, headers


def _extract_error_obj(data: Any, secrets: List[str]) -> Optional[str]:
    """检测上游 JSON/SSE error 对象并返回受控类型/错误码（不落盘任意上游错误正文）。"""
    if isinstance(data, dict) and data.get("error"):
        err = data["error"]
        if isinstance(err, dict):
            raw_code = str(err.get("code") or err.get("type") or "upstream_error")
            safe_code = "".join(c for c in raw_code if c.isalnum() or c in ("_", "-", "."))[:48] or "upstream_error"
            return safe_code
        return "upstream_error"
    return None


def _safe_int(val: Any) -> Optional[int]:
    if type(val) is int and val >= 0:
        return val
    return None


def _parse_json_response(protocol: str, data: Any, elapsed: float, secrets: List[str]) -> CallOutcome:
    err_msg = _extract_error_obj(data, secrets)
    if err_msg:
        return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error=f"上游错误对象：{err_msg}")
    if not isinstance(data, dict):
        return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="上游响应不是 JSON 对象")

    if protocol == "openai_chat":
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="响应缺少有效 choices")
        c0 = choices[0]
        msg = c0.get("message") if isinstance(c0.get("message"), dict) else None
        if msg is None:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="choices[0] 缺少有效 message 对象")
        text = str(msg.get("content") or "")
        reasoning_text = str(msg.get("reasoning_content") or "")
        tool_calls: List[Dict[str, Any]] = []
        raw_tcs = msg.get("tool_calls")
        if isinstance(raw_tcs, list):
            for tc in raw_tcs:
                if isinstance(tc, dict) and isinstance(tc.get("function"), dict):
                    fn = tc["function"]
                    raw_args = fn.get("arguments")
                    parsed_args: Any = raw_args
                    if isinstance(raw_args, str):
                        try:
                            parsed_args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            parsed_args = raw_args
                    tool_calls.append({"name": str(fn.get("name") or ""), "arguments": parsed_args})
        if not text and not tool_calls and not reasoning_text:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Chat 响应正文与工具调用均为空")
        finish = str(c0["finish_reason"]) if c0.get("finish_reason") is not None else None
        if not finish:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Chat 响应缺少 finish_reason 终态字段")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        comp_details = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
        prompt_details = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
        return CallOutcome(
            ok=True,
            http_status=200,
            text=text,
            reasoning_text=reasoning_text,
            tool_calls=tool_calls,
            reported_model=str(data["model"]) if isinstance(data.get("model"), str) else None,
            system_fingerprint=str(data["system_fingerprint"]) if isinstance(data.get("system_fingerprint"), str) else None,
            input_tokens=_safe_int(usage.get("prompt_tokens")),
            output_tokens=_safe_int(usage.get("completion_tokens")),
            reasoning_tokens=_safe_int(comp_details.get("reasoning_tokens")),
            cache_read_tokens=_safe_int(prompt_details.get("cached_tokens")),
            elapsed_s=elapsed,
            finish_reason=finish,
        )

    if protocol == "openai_responses":
        status = data.get("status")
        texts: List[str] = []
        reasoning_parts: List[str] = []
        tool_calls = []
        if isinstance(data.get("output_text"), str) and data["output_text"]:
            texts.append(data["output_text"])
        for item in data.get("output") or []:
            if not isinstance(item, dict):
                continue
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") in ("output_text", "text") and part.get("text"):
                        texts.append(str(part["text"]))
            elif itype == "reasoning":
                for s in item.get("summary") or []:
                    if isinstance(s, dict) and s.get("text"):
                        reasoning_parts.append(str(s["text"]))
            elif itype == "function_call":
                raw_args = item.get("arguments")
                parsed_args = raw_args
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = raw_args
                tool_calls.append({"name": str(item.get("name") or ""), "arguments": parsed_args})
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        out_details = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
        in_details = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
        joined_text = "\n".join(texts).strip()
        if status != "completed":
            return CallOutcome(
                ok=False,
                http_status=200,
                text=joined_text,
                reasoning_text="\n".join(reasoning_parts).strip(),
                tool_calls=tool_calls,
                reported_model=str(data["model"]) if isinstance(data.get("model"), str) else None,
                input_tokens=_safe_int(usage.get("input_tokens")),
                output_tokens=_safe_int(usage.get("output_tokens")),
                reasoning_tokens=_safe_int(out_details.get("reasoning_tokens")),
                cache_read_tokens=_safe_int(in_details.get("cached_tokens")),
                elapsed_s=elapsed,
                finish_reason=str(status) if status is not None else None,
                error=f"Responses 终态缺失或非 completed：{status}",
            )
        if not joined_text and not tool_calls:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Responses 响应无可见输出或工具调用")
        return CallOutcome(
            ok=True,
            http_status=200,
            text=joined_text,
            reasoning_text="\n".join(reasoning_parts).strip(),
            tool_calls=tool_calls,
            reported_model=str(data["model"]) if isinstance(data.get("model"), str) else None,
            input_tokens=_safe_int(usage.get("input_tokens")),
            output_tokens=_safe_int(usage.get("output_tokens")),
            reasoning_tokens=_safe_int(out_details.get("reasoning_tokens")),
            cache_read_tokens=_safe_int(in_details.get("cached_tokens")),
            elapsed_s=elapsed,
            finish_reason=str(status) if status is not None else None,
        )

    if protocol == "anthropic_messages":
        content_blocks = data.get("content")
        if not isinstance(content_blocks, list):
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Anthropic 响应缺少 content 数组")
        texts = []
        reasoning_parts = []
        tool_calls = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                texts.append(str(block["text"]))
            elif btype == "thinking" and block.get("thinking"):
                reasoning_parts.append(str(block["thinking"]))
            elif btype == "tool_use":
                tool_calls.append({"name": str(block.get("name") or ""), "arguments": block.get("input")})
        if not texts and not tool_calls:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Anthropic 响应正文与 tool_use 均为空")
        stop_reason = str(data["stop_reason"]) if data.get("stop_reason") is not None else None
        if not stop_reason:
            return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Anthropic 响应缺少 stop_reason 终态字段")
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        base_in = _safe_int(usage.get("input_tokens"))
        c_read = _safe_int(usage.get("cache_read_input_tokens"))
        c_create = _safe_int(usage.get("cache_creation_input_tokens"))
        total_in = (
            (base_in or 0) + (c_read or 0) + (c_create or 0)
            if any(x is not None for x in (base_in, c_read, c_create))
            else None
        )
        return CallOutcome(
            ok=True,
            http_status=200,
            text="".join(texts),
            reasoning_text="".join(reasoning_parts),
            tool_calls=tool_calls,
            reported_model=str(data["model"]) if isinstance(data.get("model"), str) else None,
            input_tokens=total_in,
            output_tokens=_safe_int(usage.get("output_tokens")),
            cache_read_tokens=c_read,
            cache_creation_tokens=c_create,
            elapsed_s=elapsed,
            finish_reason=stop_reason,
        )

    # gemini_generate
    candidates = data.get("candidates")
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Gemini 响应缺少有效 candidates")
    c0 = candidates[0]
    parts = (c0.get("content") or {}).get("parts") if isinstance(c0.get("content"), dict) else []
    texts = []
    reasoning_parts = []
    tool_calls = []
    for p in parts or []:
        if not isinstance(p, dict):
            continue
        if p.get("text"):
            # 隔离 Gemini thought=True 思考片段，避免污染可见正文与 TTFT
            if p.get("thought") is True:
                reasoning_parts.append(str(p["text"]))
            else:
                texts.append(str(p["text"]))
        if isinstance(p.get("functionCall"), dict):
            fc = p["functionCall"]
            tool_calls.append({"name": str(fc.get("name") or ""), "arguments": fc.get("args")})
    finish = str(c0["finishReason"]) if c0.get("finishReason") is not None else None
    usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    if finish != "STOP":
        return CallOutcome(
            ok=False,
            http_status=200,
            text="".join(texts),
            reasoning_text="".join(reasoning_parts),
            tool_calls=tool_calls,
            reported_model=str(data["modelVersion"]) if isinstance(data.get("modelVersion"), str) else None,
            input_tokens=_safe_int(usage.get("promptTokenCount")),
            output_tokens=_safe_int(usage.get("candidatesTokenCount")),
            reasoning_tokens=_safe_int(usage.get("thoughtsTokenCount")),
            cache_read_tokens=_safe_int(usage.get("cachedContentTokenCount")),
            elapsed_s=elapsed,
            finish_reason=finish,
            error=f"Gemini finishReason 缺失或非 STOP：{finish}",
        )
    if not texts and not tool_calls:
        return CallOutcome(ok=False, http_status=200, elapsed_s=elapsed, error="Gemini 响应正文与 functionCall 均为空")
    return CallOutcome(
        ok=True,
        http_status=200,
        text="".join(texts),
        reasoning_text="".join(reasoning_parts),
        tool_calls=tool_calls,
        reported_model=str(data["modelVersion"]) if isinstance(data.get("modelVersion"), str) else None,
        input_tokens=_safe_int(usage.get("promptTokenCount")),
        output_tokens=_safe_int(usage.get("candidatesTokenCount")),
        reasoning_tokens=_safe_int(usage.get("thoughtsTokenCount")),
        cache_read_tokens=_safe_int(usage.get("cachedContentTokenCount")),
        elapsed_s=elapsed,
        finish_reason=finish,
    )


def _parse_sse_stream(
    protocol: str,
    resp: Any,
    start_ts: float,
    deadline: float,
    secrets: List[str],
) -> CallOutcome:
    """严格按四协议规范解析流式 SSE，保留已收到的 Usage 与细项，拒绝伪完成。"""
    text_chunks: List[str] = []
    reasoning_chunks: List[str] = []
    ttft_s: Optional[float] = None
    first_event_s: Optional[float] = None
    reported_model: Optional[str] = None
    fingerprint: Optional[str] = None
    base_in_tok: Optional[int] = None
    in_tok: Optional[int] = None
    out_tok: Optional[int] = None
    reason_tok: Optional[int] = None
    cache_read_tok: Optional[int] = None
    cache_create_tok: Optional[int] = None
    finish_reason: Optional[str] = None
    saw_protocol_terminal = False
    saw_chat_choice = False
    protocol_error: Optional[str] = None

    event_name: Optional[str] = None
    data_lines: List[str] = []
    total_bytes = 0
    first_line = True

    def handle_event(ev_name: Optional[str], payload_str: str) -> bool:
        nonlocal ttft_s, first_event_s, reported_model, fingerprint
        nonlocal base_in_tok, in_tok, out_tok, reason_tok, cache_read_tok, cache_create_tok
        nonlocal finish_reason, saw_protocol_terminal, saw_chat_choice, protocol_error

        stripped = payload_str.strip()
        if not stripped:
            return False

        now_elapsed = round(time.perf_counter() - start_ts, 3)

        # 仅 openai_chat 协议将 [DONE] 作为流结束标志，且必须此前收到过有效 choice 事件
        if stripped == "[DONE]":
            if protocol == "openai_chat":
                if not saw_chat_choice or (not text_chunks and not reasoning_chunks):
                    protocol_error = "Chat 流仅收到 [DONE] 而缺少有效内容事件"
                    return True
                saw_protocol_terminal = True
                return True
            protocol_error = f"协议 {protocol} 收到非法的 [DONE] 帧"
            return True

        try:
            ev = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"SSE 事件 JSON 非法：{exc}") from exc

        err_msg = _extract_error_obj(ev, secrets)
        if err_msg:
            protocol_error = f"上游流式错误：{err_msg}"
            return True
        if not isinstance(ev, dict):
            return False

        if first_event_s is None:
            first_event_s = now_elapsed

        if protocol == "openai_chat":
            if isinstance(ev.get("model"), str):
                reported_model = ev["model"]
            if isinstance(ev.get("system_fingerprint"), str):
                fingerprint = ev["system_fingerprint"]
            usage = ev.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens") is not None:
                    in_tok = _safe_int(usage.get("prompt_tokens"))
                if usage.get("completion_tokens") is not None:
                    out_tok = _safe_int(usage.get("completion_tokens"))
                cd = usage.get("completion_tokens_details") if isinstance(usage.get("completion_tokens_details"), dict) else {}
                pd = usage.get("prompt_tokens_details") if isinstance(usage.get("prompt_tokens_details"), dict) else {}
                if cd.get("reasoning_tokens") is not None:
                    reason_tok = _safe_int(cd.get("reasoning_tokens"))
                if pd.get("cached_tokens") is not None:
                    cache_read_tok = _safe_int(pd.get("cached_tokens"))
            choices = ev.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                saw_chat_choice = True
                c0 = choices[0]
                if c0.get("finish_reason") is not None:
                    finish_reason = str(c0["finish_reason"])
                delta = c0.get("delta") if isinstance(c0.get("delta"), dict) else {}
                c_piece = delta.get("content")
                r_piece = delta.get("reasoning_content")
                if r_piece:
                    reasoning_chunks.append(str(r_piece))
                if c_piece:
                    if ttft_s is None:
                        ttft_s = now_elapsed
                    text_chunks.append(str(c_piece))
            return False

        if protocol == "openai_responses":
            etype = ev.get("type") or ev_name
            if etype == "error":
                protocol_error = "Responses 流返回 error 事件"
                return True
            if etype == "response.output_text.delta" and ev.get("delta"):
                if ttft_s is None:
                    ttft_s = now_elapsed
                text_chunks.append(str(ev["delta"]))
            elif etype == "response.reasoning_summary_text.delta" and ev.get("delta"):
                reasoning_chunks.append(str(ev["delta"]))
            elif etype in ("response.completed", "response.incomplete", "response.failed"):
                r_obj = ev.get("response") if isinstance(ev.get("response"), dict) else {}
                if isinstance(r_obj.get("model"), str):
                    reported_model = r_obj["model"]
                usage = r_obj.get("usage") if isinstance(r_obj.get("usage"), dict) else {}
                if usage.get("input_tokens") is not None:
                    in_tok = _safe_int(usage.get("input_tokens"))
                if usage.get("output_tokens") is not None:
                    out_tok = _safe_int(usage.get("output_tokens"))
                od = usage.get("output_tokens_details") if isinstance(usage.get("output_tokens_details"), dict) else {}
                id_ = usage.get("input_tokens_details") if isinstance(usage.get("input_tokens_details"), dict) else {}
                if od.get("reasoning_tokens") is not None:
                    reason_tok = _safe_int(od.get("reasoning_tokens"))
                if id_.get("cached_tokens") is not None:
                    cache_read_tok = _safe_int(id_.get("cached_tokens"))
                if etype == "response.completed":
                    inner_status = r_obj.get("status")
                    if inner_status != "completed":
                        finish_reason = str(inner_status) if inner_status is not None else None
                        protocol_error = f"response.completed 内嵌状态缺失或非 completed：{inner_status}"
                    else:
                        saw_protocol_terminal = True
                        finish_reason = "completed"
                else:
                    finish_reason = etype.split(".", 1)[-1]
                    protocol_error = f"Responses 流终止于非完成态：{etype}"
                return True
            return False

        if protocol == "anthropic_messages":
            etype = ev.get("type") or ev_name
            if etype == "error":
                protocol_error = "Anthropic 流返回 error 事件"
                return True
            if etype == "message_start" and isinstance(ev.get("message"), dict):
                msg = ev["message"]
                if isinstance(msg.get("model"), str):
                    reported_model = msg["model"]
                u = msg.get("usage") if isinstance(msg.get("usage"), dict) else {}
                if u.get("input_tokens") is not None:
                    base_in_tok = _safe_int(u.get("input_tokens"))
                if u.get("cache_read_input_tokens") is not None:
                    cache_read_tok = _safe_int(u.get("cache_read_input_tokens"))
                if u.get("cache_creation_input_tokens") is not None:
                    cache_create_tok = _safe_int(u.get("cache_creation_input_tokens"))
                if any(x is not None for x in (base_in_tok, cache_read_tok, cache_create_tok)):
                    in_tok = (base_in_tok or 0) + (cache_read_tok or 0) + (cache_create_tok or 0)
            elif etype == "content_block_delta" and isinstance(ev.get("delta"), dict):
                d = ev["delta"]
                if d.get("type") == "text_delta" and d.get("text"):
                    if ttft_s is None:
                        ttft_s = now_elapsed
                    text_chunks.append(str(d["text"]))
                elif d.get("type") == "thinking_delta" and d.get("thinking"):
                    reasoning_chunks.append(str(d["thinking"]))
            elif etype == "message_delta":
                d = ev.get("delta") if isinstance(ev.get("delta"), dict) else {}
                if d.get("stop_reason") is not None:
                    finish_reason = str(d["stop_reason"])
                u = ev.get("usage") if isinstance(ev.get("usage"), dict) else {}
                if u.get("output_tokens") is not None:
                    out_tok = _safe_int(u.get("output_tokens"))
                if u.get("input_tokens") is not None:
                    base_in_tok = _safe_int(u.get("input_tokens"))
                if u.get("cache_read_input_tokens") is not None:
                    cache_read_tok = _safe_int(u.get("cache_read_input_tokens"))
                if u.get("cache_creation_input_tokens") is not None:
                    cache_create_tok = _safe_int(u.get("cache_creation_input_tokens"))
                if any(x is not None for x in (base_in_tok, cache_read_tok, cache_create_tok)):
                    in_tok = (base_in_tok or 0) + (cache_read_tok or 0) + (cache_create_tok or 0)
            elif etype == "message_stop":
                saw_protocol_terminal = True
                return True
            return False

        # gemini_generate SSE
        cands = ev.get("candidates")
        if isinstance(cands, list) and cands and isinstance(cands[0], dict):
            c0 = cands[0]
            if c0.get("finishReason"):
                finish_reason = str(c0["finishReason"])
                if finish_reason == "STOP":
                    saw_protocol_terminal = True
                else:
                    protocol_error = f"Gemini 流 finishReason 非 STOP：{finish_reason}"
            parts = (c0.get("content") or {}).get("parts") if isinstance(c0.get("content"), dict) else []
            for p in parts or []:
                if isinstance(p, dict) and p.get("text"):
                    if p.get("thought") is True:
                        reasoning_chunks.append(str(p["text"]))
                    else:
                        if ttft_s is None:
                            ttft_s = now_elapsed
                        text_chunks.append(str(p["text"]))
        if isinstance(ev.get("modelVersion"), str):
            reported_model = ev["modelVersion"]
        u = ev.get("usageMetadata")
        if isinstance(u, dict):
            if u.get("promptTokenCount") is not None:
                in_tok = _safe_int(u.get("promptTokenCount"))
            if u.get("candidatesTokenCount") is not None:
                out_tok = _safe_int(u.get("candidatesTokenCount"))
            if u.get("thoughtsTokenCount") is not None:
                reason_tok = _safe_int(u.get("thoughtsTokenCount"))
            if u.get("cachedContentTokenCount") is not None:
                cache_read_tok = _safe_int(u.get("cachedContentTokenCount"))
        return protocol_error is not None

    while True:
        if time.perf_counter() > deadline:
            raise TimeoutError("流式读取超过请求截止时间")

        raw_line = resp.readline(MAX_SSE_LINE_BYTES + 1)
        if not raw_line:
            if data_lines:
                protocol_error = "流式响应末尾事件未以空行结束（疑似截断）"
            break

        if len(raw_line) > MAX_SSE_LINE_BYTES and not raw_line.endswith(b"\n"):
            raise ValueError("单行 SSE 数据超过 256KB 安全上限")

        total_bytes += len(raw_line)
        if total_bytes > MAX_RESPONSE_BYTES:
            raise ValueError("流式响应超过 4MB 安全上限")

        line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
        if first_line:
            line = line.lstrip("\ufeff")
            first_line = False

        if line == "":
            if data_lines:
                payload = "\n".join(data_lines)
                data_lines.clear()
                stop = handle_event(event_name, payload)
                event_name = None
                if stop:
                    break
            event_name = None
            continue
        if line.startswith(":"):
            continue
        if line.startswith("event:"):
            event_name = line[6:].strip()
        elif line == "data":
            data_lines.append("")
        elif line.startswith("data:"):
            val = line[5:]
            if val.startswith(" "):
                val = val[1:]
            data_lines.append(val)

    elapsed = round(time.perf_counter() - start_ts, 3)
    if protocol_error or not saw_protocol_terminal:
        return CallOutcome(
            ok=False,
            http_status=200,
            text="".join(text_chunks),
            reasoning_text="".join(reasoning_chunks),
            reported_model=reported_model,
            system_fingerprint=fingerprint,
            input_tokens=in_tok,
            output_tokens=out_tok,
            reasoning_tokens=reason_tok,
            cache_read_tokens=cache_read_tok,
            cache_creation_tokens=cache_create_tok,
            ttft_s=ttft_s,
            first_event_s=first_event_s,
            elapsed_s=elapsed,
            finish_reason=finish_reason,
            stream_complete=False,
            error=protocol_error or f"流式响应未收到协议终态（{protocol}）",
        )

    return CallOutcome(
        ok=True,
        http_status=200,
        text="".join(text_chunks),
        reasoning_text="".join(reasoning_chunks),
        reported_model=reported_model,
        system_fingerprint=fingerprint,
        input_tokens=in_tok,
        output_tokens=out_tok,
        reasoning_tokens=reason_tok,
        cache_read_tokens=cache_read_tok,
        cache_creation_tokens=cache_create_tok,
        ttft_s=ttft_s,
        first_event_s=first_event_s,
        elapsed_s=elapsed,
        finish_reason=finish_reason,
        stream_complete=True,
    )


def execute_probe_call(
    target: TargetSpec,
    probe: ProbeRequest,
    *,
    timeout: float = 45.0,
    allow_insecure_http: bool = False,
) -> CallOutcome:
    """对目标端点执行一次协议探测调用（禁止重定向、精确脱敏、统一异常捕获）。"""
    validate_timeout(timeout)
    if not target.api_key:
        raise ValueError(f"目标 '{target.label}' 缺少 API Key")

    secrets = [target.api_key]
    start = time.perf_counter()
    deadline = start + timeout

    try:
        url = build_endpoint_url(
            target.protocol,
            target.base_url,
            target.model,
            stream=probe.stream,
            allow_insecure_http=allow_insecure_http,
        )
        body, headers = _build_payload_and_headers(target, probe)
        payload_bytes = json.dumps(body, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=payload_bytes, headers=headers, method="POST")

        with open_no_redirect(req, timeout=timeout) as resp:
            ctype_raw = (resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if probe.stream and ctype_raw == "text/event-stream":
                return _parse_sse_stream(target.protocol, resp, start, deadline, secrets)

            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError("响应体超过 4MB 安全上限")
            elapsed = round(time.perf_counter() - start, 3)
            data = json.loads(raw.decode("utf-8"))
            outcome = _parse_json_response(target.protocol, data, elapsed, secrets)
            if probe.stream:
                outcome.stream_complete = False
                if outcome.ok:
                    outcome.ok = False
                    outcome.error = f"请求了流式 SSE，但上游返回非 text/event-stream Content-Type ({ctype_raw or 'empty'})"
            return outcome
    except urllib.error.HTTPError as exc:
        # 消费并关闭底层错误响应体但不将不可信上游错误原文落盘到默认报告中，仅记录受控状态码
        safe_read_http_error(exc, secrets=secrets)
        return CallOutcome(
            ok=False,
            http_status=exc.code,
            elapsed_s=round(time.perf_counter() - start, 3),
            error=f"HTTP {exc.code}",
        )
    except Exception as exc:
        return CallOutcome(
            ok=False,
            http_status=None,
            elapsed_s=round(time.perf_counter() - start, 3),
            error=redact_text(str(exc), secrets=secrets),
        )
