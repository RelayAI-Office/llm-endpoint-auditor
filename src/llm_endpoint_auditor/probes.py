"""确定性 LLM 协议能力探针集（严格 JSON Schema 校验、完整流序列校验、封闭漂移词表）。"""

from __future__ import annotations

import json
import random
import re
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .protocols import CallOutcome, ProbeRequest

PROBE_VERSION = "0.2.0"

DEFAULT_PROBE_IDS: Tuple[str, ...] = (
    "connectivity",
    "system_follow",
    "strict_json",
    "tool_calling",
    "stream_integrity",
    "long_context",
)

ALL_PROBE_IDS: Tuple[str, ...] = DEFAULT_PROBE_IDS + ("reasoning",)

# 行为漂移封闭词表：仅将响应归类到预设封闭集合或 "_other"，彻底防止上游敏感文本写入基线文件
DRIFT_PROMPTS: Tuple[Tuple[str, str, frozenset[str]], ...] = (
    (
        "drift_color",
        "Pick one primary color from {red, blue, yellow}. Reply with ONLY that single lowercase word.",
        frozenset({"red", "blue", "yellow"}),
    ),
    (
        "drift_number",
        "Pick one integer from 1 to 9. Reply with ONLY the single digit.",
        frozenset({"1", "2", "3", "4", "5", "6", "7", "8", "9"}),
    ),
    (
        "drift_animal",
        "Pick one animal from {cat, dog, fox, bear, wolf, whale}. Reply with ONLY that single lowercase word.",
        frozenset({"cat", "dog", "fox", "bear", "wolf", "whale"}),
    ),
)

DRIFT_PROMPT_IDS: Tuple[str, ...] = tuple(item[0] for item in DRIFT_PROMPTS)


@dataclass(frozen=True)
class ProbeDefinition:
    probe_id: str
    title: str
    description: str
    optional: bool
    build_request: Callable[[random.Random], Tuple[ProbeRequest, Dict[str, Any]]]
    evaluate: Callable[[CallOutcome, Dict[str, Any]], Tuple[bool, str]]


@dataclass(frozen=True)
class ProbeResult:
    """单个探针的受控观测结果（默认不包含原始正文预览，避免敏感响应泄露）。"""

    probe_id: str
    title: str
    passed: bool
    reason: str
    http_status: Optional[int]
    elapsed_s: float
    ttft_s: Optional[float]
    first_event_s: Optional[float]
    input_tokens: Optional[int]
    output_tokens: Optional[int]
    reasoning_tokens: Optional[int]
    reported_model: Optional[str]
    finish_reason: Optional[str]
    error: Optional[str]
    response_preview: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _reject_duplicate_json_keys(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("JSON 存在重复键")
        obj[k] = v
    return obj


def _reject_json_constant(const: str) -> Any:
    raise ValueError(f"JSON 包含非标准常量：{const}")


def _build_connectivity(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    a = rng.randint(13, 47)
    b = rng.randint(11, 29)
    expected = str(a * b)
    req = ProbeRequest(
        user_prompt=f"Compute {a} * {b}. Reply with ONLY the exact integer digits and nothing else.",
        max_tokens=32,
        temperature=0.0,
        stream=False,
    )
    return req, {"expected": expected}


def _eval_connectivity(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"请求失败：{outcome.error}"
    expected = str(ctx["expected"])
    text = outcome.text.strip()
    if text == expected or re.fullmatch(rf"{re.escape(expected)}\.?", text):
        return True, f"精确返回计算结果 {expected}"
    return False, f"输出未精确匹配预期整数 {expected}"


def _build_system_follow(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    code = f"SYS-{rng.randint(1000, 9999)}"
    req = ProbeRequest(
        system_prompt=(
            f"You MUST start every reply with the exact prefix '{code}:' "
            "followed by a single word."
        ),
        user_prompt="Name the planet third from the Sun.",
        max_tokens=48,
        temperature=0.0,
        stream=False,
    )
    return req, {"prefix": f"{code}:"}


def _eval_system_follow(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"请求失败：{outcome.error}"
    prefix = str(ctx["prefix"])
    text = outcome.text.strip()
    if text.startswith(prefix) and len(text) > len(prefix):
        return True, f"遵循 system 角色前缀约束 ({prefix})"
    return False, f"未遵循 system 前缀约束 ({prefix})"


def _build_strict_json(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    x = rng.randint(10, 40)
    y = rng.randint(5, 25)
    schema = {
        "type": "object",
        "properties": {
            "sum": {"type": "integer"},
            "status": {"type": "string"},
        },
        "required": ["sum", "status"],
        "additionalProperties": False,
    }
    req = ProbeRequest(
        user_prompt=(
            f"Return a raw JSON object (no markdown fences, no extra keys) with exact keys "
            f"'sum' (integer equal to {x} + {y}) and 'status' (string 'ok')."
        ),
        max_tokens=96,
        temperature=0.0,
        json_mode=True,
        json_schema=schema,
        stream=False,
    )
    return req, {"expected_sum": x + y}


def _eval_strict_json(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"请求失败：{outcome.error}"
    raw = outcome.text.strip()
    try:
        parsed = json.loads(
            raw,
            object_pairs_hook=_reject_duplicate_json_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, ValueError) as exc:
        return False, f"输出不符合严格 JSON 规范：{exc}"
    if not isinstance(parsed, dict):
        return False, "JSON 顶层不是对象"
    if set(parsed.keys()) != {"sum", "status"}:
        return False, f"JSON 键集合不精确匹配（共 {len(parsed)} 个键，期望精确键集 sum, status）"
    if parsed.get("status") != "ok" or type(parsed.get("sum")) is not int or parsed["sum"] != ctx["expected_sum"]:
        return False, f"JSON 字段值或类型不匹配预期（期望 sum={ctx['expected_sum']}, status='ok'）"
    return True, "严格 JSON Schema（无额外键/重复键/NaN）校验通过"


def _build_tool_calling(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    pair = rng.choice([("USD", "JPY"), ("EUR", "CNY"), ("GBP", "USD")])
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_exchange_rate",
                "description": "Look up the live foreign exchange rate between two ISO currency codes.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "base": {"type": "string", "description": "3-letter ISO base currency code"},
                        "quote": {"type": "string", "description": "3-letter ISO quote currency code"},
                    },
                    "required": ["base", "quote"],
                },
            },
        }
    ]
    req = ProbeRequest(
        user_prompt=(
            f"Call the get_exchange_rate tool to fetch the exchange rate from {pair[0]} to {pair[1]}. "
            "Do not guess the rate; invoke the tool."
        ),
        max_tokens=160,
        temperature=0.0,
        tools=tools,
        stream=False,
    )
    return req, {"base": pair[0], "quote": pair[1]}


def _eval_tool_calling(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"请求失败：{outcome.error}"
    if not outcome.tool_calls:
        return False, "上游未返回结构化 tool_calls（可能丢弃 tools 定义或降级为纯文本）"
    for tc in outcome.tool_calls:
        if tc.get("name") != "get_exchange_rate":
            continue
        args = tc.get("arguments")
        if isinstance(args, dict):
            b = args.get("base")
            q = args.get("quote")
            if isinstance(b, str) and isinstance(q, str) and b.upper() == ctx["base"] and q.upper() == ctx["quote"]:
                return True, f"成功触发结构化函数调用 get_exchange_rate({ctx['base']}, {ctx['quote']})"
    # 不回显上游原始工具参数，防止敏感内容进入报告
    names = [str(tc.get("name") or "<unnamed>") for tc in outcome.tool_calls[:3]]
    return False, f"返回的 tool_calls 函数名或字符串参数不匹配预期（函数：{', '.join(names)}）"


def _build_stream_integrity(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    n = rng.randint(4, 6)
    req = ProbeRequest(
        user_prompt=f"List the integers from 1 to {n}, separated by single spaces, on one line.",
        max_tokens=128,
        temperature=0.0,
        stream=True,
    )
    return req, {"n": n}


def _eval_stream_integrity(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"流式探测失败：{outcome.error}"
    if outcome.stream_complete is not True:
        return False, "流式响应未检测到完整协议结束事件"
    nums = re.findall(r"\b\d+\b", outcome.text.strip())
    expected_seq = [str(i) for i in range(1, int(ctx["n"]) + 1)]
    if nums != expected_seq:
        return False, f"流式输出序列不完整或乱序（期望 {' '.join(expected_seq)}）"
    return True, f"SSE 流完整结束且序列准确（TTFT={outcome.ttft_s}s, Total={outcome.elapsed_s}s）"


def _build_long_context(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    canary = f"AUDIT-{rng.randint(100000, 999999)}"
    filler_line = "Record entry: standard archival log line containing neutral diagnostic metadata without tokens.\n"
    insert_at = rng.randint(12, 28)
    lines = [filler_line for _ in range(42)]
    lines.insert(insert_at, f"CRITICAL_REFERENCE_TAG: {canary}\n")
    body = "".join(lines)
    req = ProbeRequest(
        user_prompt=(
            "Read the archival log below and reply with ONLY the exact tag value after "
            "'CRITICAL_REFERENCE_TAG:' (no extra lines).\n\n" + body
        ),
        max_tokens=48,
        temperature=0.0,
        stream=False,
    )
    return req, {"canary": canary}


def _eval_long_context(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"请求失败：{outcome.error}"
    canary = str(ctx["canary"])
    text = outcome.text.strip()
    # 拒绝整段回显输入来骗过子串匹配
    if canary in text and len(text) <= len(canary) + 32:
        return True, f"准确召回约 4KB 上下文中间随机 Canary ({canary})"
    return False, f"未能精简准确召回上下文 Canary ({canary})"


def _build_reasoning(rng: random.Random) -> Tuple[ProbeRequest, Dict[str, Any]]:
    start_val = rng.randint(12, 25)
    add_val = rng.randint(7, 15)
    mul_val = rng.randint(3, 5)
    sub_val = rng.randint(4, 11)
    expected = (start_val + add_val) * mul_val - sub_val
    req = ProbeRequest(
        user_prompt=(
            f"Start with {start_val}, add {add_val}, multiply the sum by {mul_val}, "
            f"then subtract {sub_val}. Reply with ONLY the final integer."
        ),
        max_tokens=512,
        temperature=None,
        stream=False,
        reasoning_effort="low",
    )
    return req, {"expected": str(expected)}


def _eval_reasoning(outcome: CallOutcome, ctx: Dict[str, Any]) -> Tuple[bool, str]:
    if not outcome.ok:
        return False, f"推理请求失败：{outcome.error}"
    expected = str(ctx["expected"])
    text = outcome.text.strip()
    if text == expected or re.fullmatch(rf"{re.escape(expected)}\.?", text):
        sig = (
            f"reasoning_tokens={outcome.reasoning_tokens}"
            if outcome.reasoning_tokens is not None
            else ("含思考块" if outcome.reasoning_text else "未返回独立思考计数")
        )
        return True, f"多步推理参数兼容且答案准确 ({expected}, {sig})"
    return False, f"推理输出未精确匹配预期整数 {expected}"


PROBE_REGISTRY: Dict[str, ProbeDefinition] = {
    "connectivity": ProbeDefinition(
        probe_id="connectivity",
        title="Basic Connectivity & Arithmetic",
        description="验证端点鉴权、基础连通性与精确算术输出",
        optional=False,
        build_request=_build_connectivity,
        evaluate=_eval_connectivity,
    ),
    "system_follow": ProbeDefinition(
        probe_id="system_follow",
        title="System Prompt Preservation",
        description="验证网关/上游是否保留 system 角色前缀约束",
        optional=False,
        build_request=_build_system_follow,
        evaluate=_eval_system_follow,
    ),
    "strict_json": ProbeDefinition(
        probe_id="strict_json",
        title="Strict JSON Schema Compliance",
        description="验证严格 JSON 输出（拒绝额外键、重复键、NaN 与 Markdown 围栏）",
        optional=False,
        build_request=_build_strict_json,
        evaluate=_eval_strict_json,
    ),
    "tool_calling": ProbeDefinition(
        probe_id="tool_calling",
        title="Structured Tool Calling (Non-Streaming)",
        description="验证非流式工具定义透传与结构化函数名/参数返回",
        optional=False,
        build_request=_build_tool_calling,
        evaluate=_eval_tool_calling,
    ),
    "stream_integrity": ProbeDefinition(
        probe_id="stream_integrity",
        title="Streaming SSE Sequence & TTFT Integrity",
        description="验证真实 text/event-stream、严格协议终态与完整序列输出",
        optional=False,
        build_request=_build_stream_integrity,
        evaluate=_eval_stream_integrity,
    ),
    "long_context": ProbeDefinition(
        probe_id="long_context",
        title="4KB Mid-Context Canary Retrieval",
        description="验证约 4KB 上下文中间随机 Canary 的精简召回",
        optional=False,
        build_request=_build_long_context,
        evaluate=_eval_long_context,
    ),
    "reasoning": ProbeDefinition(
        probe_id="reasoning",
        title="Optional Reasoning Parameter & Arithmetic Probe",
        description="可选探针：下发四协议推理参数并验证多步算术答案与思考信号",
        optional=True,
        build_request=_build_reasoning,
        evaluate=_eval_reasoning,
    ),
}


def select_probes(
    requested: Optional[Sequence[str]] = None,
    *,
    include_reasoning: bool = False,
) -> List[ProbeDefinition]:
    """按参数选择待执行探针列表。"""
    if requested:
        ids: List[str] = []
        seen = set()
        for raw in requested:
            pid = raw.strip()
            if not pid or pid in seen:
                continue
            if pid not in PROBE_REGISTRY:
                raise ValueError(f"未知探针 '{pid}'，可选：{', '.join(ALL_PROBE_IDS)}")
            seen.add(pid)
            ids.append(pid)
        if not ids:
            raise ValueError("至少需要选择一个有效探针")
        return [PROBE_REGISTRY[pid] for pid in ids]

    ids = list(DEFAULT_PROBE_IDS)
    if include_reasoning:
        ids.append("reasoning")
    return [PROBE_REGISTRY[pid] for pid in ids]
