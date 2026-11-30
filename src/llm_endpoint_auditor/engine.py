"""审计执行引擎：可信凭证-主机绑定校验、单端点/多端点 Benchmark、分工作负载统计与封闭词表基线。"""

from __future__ import annotations

import json
import os
import random
import re
import stat
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlparse

from .http_client import redact_text, redact_url, validate_base_url, validate_timeout
from .probes import (
    DRIFT_PROMPTS,
    DRIFT_PROMPT_IDS,
    PROBE_VERSION,
    ProbeResult,
    select_probes,
)
from .protocols import (
    SUPPORTED_PROTOCOLS,
    CallOutcome,
    ProbeRequest,
    TargetSpec,
    execute_probe_call,
)
from .stats import (
    DriftComparison,
    LatencyStats,
    compare_behavior_profiles,
    summarize_latencies,
)

_ENV_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*\Z")
_HEADER_NAME_RE = re.compile(r"^[A-Za-z0-9-]+\Z")
_ALLOWED_TARGET_KEYS = frozenset(
    {
        "label",
        "protocol",
        "base_url",
        "model",
        "api_key_env",
        "max_tokens_param",
        "temperature_supported",
        "extra_headers",
    }
)
# 严格请求头白名单：绝不允许 Content-Length / Transfer-Encoding / Host / Cookie / 任意认证头
_ALLOWED_EXTRA_HEADERS = frozenset(
    {
        "x-title",
        "http-referer",
        "openai-organization",
        "openai-project",
        "anthropic-beta",
        "x-request-id",
        "x-trace-id",
    }
)
def _is_reparse_or_junction(path: Path) -> bool:
    """跨 Python 3.10–3.14 检测符号链接与 Windows NTFS 联接点（Junction / Reparse Point）。"""
    if path.is_symlink():
        return True
    isj = getattr(os.path, "isjunction", None)
    if callable(isj):
        try:
            if isj(path):
                return True
        except OSError:
            pass
    if os.name == "nt":
        try:
            st = os.lstat(path)
            reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
            return bool(getattr(st, "st_file_attributes", 0) & reparse_flag)
        except OSError:
            return False
    return False


@dataclass(frozen=True)
class AuditReport:
    """单个端点的完整分项审计报告（按工作负载隔离延迟，评级使用精确计数）。"""

    label: str
    protocol: str
    base_url: str
    model: str
    probe_version: str
    audited_at: str
    total_calls: int
    successful_calls: int
    availability_rate: float
    probes_total: int
    probes_passed: int
    capability_pass_rate: float
    status: str  # "PASS" | "DEGRADED" | "FAIL"
    reported_models: List[str]
    total_input_tokens: int
    total_output_tokens: int
    total_reasoning_tokens: int
    total_cache_read_tokens: int
    missing_usage_calls: int
    usage_reporting_rate: float
    perf_ttft_stats: LatencyStats
    perf_elapsed_stats: LatencyStats
    probe_elapsed_stats: LatencyStats
    probes: List[ProbeResult]
    behavior_profile: Optional[Dict[str, Dict[str, int]]] = None
    drift_comparison: Optional[DriftComparison] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _no_duplicate_keys_hook(pairs: List[Tuple[str, Any]]) -> Dict[str, Any]:
    obj: Dict[str, Any] = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"JSON 存在重复键：{k!r}")
        obj[k] = v
    return obj


_MACOS_SYSTEM_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


def safe_atomic_write_text(path: Path, content: str, *, mode: int = 0o600) -> None:
    """安全原子写入文件：拒绝末级及非系统标准父目录的符号链接（含悬空链接）与 Windows Junction。"""
    if os.path.lexists(path) and _is_reparse_or_junction(path):
        raise ValueError(f"安全拦截：拒绝写入符号链接或目录联接点 {path}")
    for parent in path.parents:
        if os.name == "posix" and str(parent) in _MACOS_SYSTEM_SYMLINKS:
            continue
        if os.path.lexists(parent) and _is_reparse_or_junction(parent):
            raise ValueError(f"安全拦截：路径包含符号链接或目录联接点 {parent}")

    path.parent.mkdir(parents=True, exist_ok=True)
    resolved_parent = path.parent.resolve()
    target_path = resolved_parent / path.name
    if os.path.lexists(target_path) and _is_reparse_or_junction(target_path):
        raise ValueError(f"安全拦截：拒绝写入符号链接或目录联接点 {target_path}")

    raw = content.encode("utf-8")
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(resolved_parent))
    tmp_path = Path(tmp_name)
    try:
        if os.name != "nt":
            os.fchmod(fd, mode)
        with os.fdopen(fd, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target_path)
        if os.name != "nt":
            os.chmod(target_path, mode)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def parse_credential_bindings(raw_entries: Sequence[str]) -> Dict[str, Set[str]]:
    """解析可信运行时的 `ENV_NAME=hostname` 凭证-主机授权绑定表。"""
    bindings: Dict[str, Set[str]] = {}
    for entry in raw_entries:
        for part in str(entry).split(","):
            item = part.strip()
            if not item:
                continue
            if "=" not in item:
                raise ValueError(f"非法凭证绑定格式 {item!r}：期望 ENV_NAME=hostname")
            env_name, host = item.split("=", 1)
            env_name = env_name.strip()
            host = host.strip().lower().rstrip(".")
            if not _ENV_NAME_RE.match(env_name):
                raise ValueError(f"凭证绑定包含非法环境变量名：{env_name!r}")
            if not host or any(ch.isspace() or "/" in host for ch in host):
                raise ValueError(f"凭证绑定包含非法主机名：{host!r}")
            bindings.setdefault(env_name, set()).add(host)
    return bindings


def load_targets_file(
    path: Path,
    *,
    credential_bindings: Optional[Dict[str, Set[str]]] = None,
    allow_insecure_http: bool = False,
) -> List[TargetSpec]:
    """安全加载多端点对比配置 JSON。

    P0-1 安全红线：
    - 拒绝符号链接配置文件、拒绝未知字段与重复键、拒绝一切认证/敏感自定义请求头；
    - 强制要求由可信运行时通过 `credential_bindings`（CLI `--bind-env` 或 `LEA_CREDENTIAL_BINDINGS`）
      显式授权 `api_key_env -> target_hostname` 绑定，防止不可信配置文件将进程中的任意环境变量外发给未授权主机。
    """
    if os.path.lexists(path) and path.is_symlink():
        raise ValueError(f"安全拦截：拒绝读取符号链接配置文件 {path}")
    if not path.exists():
        raise FileNotFoundError(f"未找到目标配置文件：{path}")

    if not credential_bindings:
        raise ValueError(
            "安全拦截：批量审计必须由可信运行时显式授权凭证与目标主机绑定，"
            "请通过 --bind-env ENV_NAME=hostname 或环境变量 LEA_CREDENTIAL_BINDINGS 指定授权绑定"
        )

    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(data, dict) or set(data.keys()) != {"targets"}:
        raise ValueError("配置文件顶层只允许包含唯一字段 'targets'")
    if not isinstance(data.get("targets"), list) or not data["targets"]:
        raise ValueError("配置文件必须包含非空的 'targets' 数组")

    specs: List[TargetSpec] = []
    for idx, item in enumerate(data["targets"], start=1):
        if not isinstance(item, dict):
            raise ValueError(f"targets[{idx}] 必须是 JSON 对象")

        unknown = sorted(set(item.keys()) - _ALLOWED_TARGET_KEYS)
        if unknown:
            raise ValueError(
                f"安全拦截：targets[{idx}] 包含未允许字段 {unknown}（配置文件禁止存放明文凭证或未知字段）"
            )

        label_raw = item.get("label")
        if label_raw is not None and not isinstance(label_raw, str):
            raise ValueError(f"targets[{idx}].label 必须是字符串")
        label = (label_raw or f"target-{idx}").strip()

        proto_raw = item.get("protocol", "openai_chat")
        if not isinstance(proto_raw, str) or proto_raw not in SUPPORTED_PROTOCOLS:
            raise ValueError(f"targets[{idx}] 不支持的协议 {proto_raw!r}")

        base_raw = item.get("base_url")
        if not isinstance(base_raw, str):
            raise ValueError(f"targets[{idx}].base_url 必须是字符串")
        base_url = validate_base_url(base_raw, allow_insecure_http=allow_insecure_http)
        target_host = (urlparse(base_url).hostname or "").lower()

        model_raw = item.get("model")
        if not isinstance(model_raw, str) or not model_raw.strip():
            raise ValueError(f"targets[{idx}] 缺少有效的字符串字段 'model'")
        model = model_raw.strip()

        env_raw = item.get("api_key_env")
        if not isinstance(env_raw, str) or not _ENV_NAME_RE.match(env_raw):
            raise ValueError(f"targets[{idx}] 必须提供合法环境变量名 'api_key_env'")

        # P0-1 核心授权校验：该环境变量必须被可信运行时明确授权发往 target_host
        allowed_hosts_for_env = credential_bindings.get(env_raw, set())
        if target_host not in allowed_hosts_for_env:
            raise ValueError(
                f"安全拦截：targets[{idx}] 试图将环境变量 {env_raw} 发往未授权主机 {target_host!r}；"
                f"请在可信命令行中显式授权 --bind-env {env_raw}={target_host}"
            )

        max_tok_param = item.get("max_tokens_param", "max_tokens")
        if max_tok_param not in ("max_tokens", "max_completion_tokens"):
            raise ValueError(f"targets[{idx}].max_tokens_param 仅支持 max_tokens 或 max_completion_tokens")

        temp_supported = item.get("temperature_supported", True)
        if type(temp_supported) is not bool:
            raise ValueError(f"targets[{idx}].temperature_supported 必须是布尔值")

        raw_headers = item.get("extra_headers", {})
        if not isinstance(raw_headers, dict):
            raise ValueError(f"targets[{idx}].extra_headers 必须是 JSON 对象")
        clean_headers: Dict[str, str] = {}
        seen_lower_headers: Set[str] = set()
        for hk, hv in raw_headers.items():
            if not isinstance(hk, str) or not isinstance(hv, str):
                raise ValueError(f"targets[{idx}].extra_headers 的键与值均须为字符串")
            if not _HEADER_NAME_RE.fullmatch(hk):
                raise ValueError(f"targets[{idx}].extra_headers 含非法头名 {hk!r}")
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in hv):
                raise ValueError(f"targets[{idx}].extra_headers[{hk!r}] 含非法控制字符或换行")
            hk_lower = hk.lower()
            if hk_lower in seen_lower_headers:
                raise ValueError(f"targets[{idx}].extra_headers 存在大小写冲突重复头 {hk!r}")
            if hk_lower not in _ALLOWED_EXTRA_HEADERS:
                raise ValueError(
                    f"安全拦截：targets[{idx}].extra_headers 头名 {hk!r} 不在允许白名单中 "
                    f"（允许：{', '.join(sorted(_ALLOWED_EXTRA_HEADERS))}）"
                )
            seen_lower_headers.add(hk_lower)
            clean_headers[hk] = hv

        api_key = os.environ.get(env_raw, "").strip()
        if not api_key:
            raise ValueError(f"targets[{idx}] ('{label}') 所需的环境变量 {env_raw} 未设置或为空")

        specs.append(
            TargetSpec(
                label=label,
                protocol=proto_raw,
                base_url=base_url,
                model=model,
                api_key=api_key,
                api_key_env=env_raw,
                max_tokens_param=max_tok_param,
                temperature_supported=temp_supported,
                extra_headers=clean_headers,
            )
        )
    return specs


def _classify_closed_token(text: str, allowed_vocab: frozenset[str]) -> Optional[str]:
    """将上游响应严格归类到封闭允许词表或 '_other'，彻底防止任意上游文本进入基线文件。"""
    cleaned = text.strip().lower()
    if not cleaned:
        return None
    m = re.search(r"[a-z0-9]+", cleaned)
    if not m:
        return "_other"
    tok = m.group(0)
    return tok if tok in allowed_vocab else "_other"


def collect_behavior_profile(
    target: TargetSpec,
    *,
    samples_per_prompt: int = 5,
    timeout: float = 30.0,
    allow_insecure_http: bool = False,
) -> Tuple[Dict[str, Dict[str, int]], List[CallOutcome]]:
    """对固定封闭词表题集进行重复采样，记录归类频次分布。"""
    if type(samples_per_prompt) is not int or samples_per_prompt <= 0 or samples_per_prompt > 30:
        raise ValueError("samples_per_prompt 必须为 1 到 30 之间的整数")
    profile: Dict[str, Dict[str, int]] = {}
    outcomes: List[CallOutcome] = []

    for pid, prompt_text, allowed_vocab in DRIFT_PROMPTS:
        counts: Dict[str, int] = {}
        for _ in range(samples_per_prompt):
            outcome = execute_probe_call(
                target,
                ProbeRequest(
                    user_prompt=prompt_text,
                    max_tokens=16,
                    temperature=0.7,
                    stream=False,
                ),
                timeout=timeout,
                allow_insecure_http=allow_insecure_http,
            )
            outcomes.append(outcome)
            if outcome.ok:
                bucket = _classify_closed_token(outcome.text, allowed_vocab)
                if bucket is not None:
                    counts[bucket] = counts.get(bucket, 0) + 1
        profile[pid] = counts
    return profile, outcomes


def audit_target(
    target: TargetSpec,
    *,
    probe_ids: Optional[Sequence[str]] = None,
    include_reasoning: bool = False,
    perf_runs: int = 2,
    drift_samples: int = 0,
    baseline_profile: Optional[Dict[str, Dict[str, int]]] = None,
    drift_threshold: float = 0.25,
    min_drift_samples: int = 3,
    include_raw_preview: bool = False,
    seed: int = 20261130,
    timeout: float = 45.0,
    allow_insecure_http: bool = False,
) -> AuditReport:
    """对单个端点执行分项审计（按工作负载隔离延迟，默认不持久化原始正文，精确凭证脱敏）。"""
    validate_timeout(timeout)
    if type(perf_runs) is not int or perf_runs < 0 or perf_runs > 20:
        raise ValueError("perf_runs 必须为 0 到 20 之间的整数")
    if type(drift_samples) is not int or drift_samples < 0 or drift_samples > 30:
        raise ValueError("drift_samples 必须为 0 到 30 之间的整数")

    secrets = [target.api_key] if target.api_key else []
    rng = random.Random(seed)
    probes = select_probes(probe_ids, include_reasoning=include_reasoning)
    probe_results: List[ProbeResult] = []
    probe_outcomes: List[CallOutcome] = []
    perf_outcomes: List[CallOutcome] = []
    drift_outcomes: List[CallOutcome] = []

    for pdef in probes:
        req, ctx = pdef.build_request(rng)
        outcome = execute_probe_call(
            target,
            req,
            timeout=timeout,
            allow_insecure_http=allow_insecure_http,
        )
        probe_outcomes.append(outcome)
        passed, reason = pdef.evaluate(outcome, ctx)
        safe_reason = redact_text(reason, secrets=secrets)
        safe_error = redact_text(outcome.error, secrets=secrets) if outcome.error else None
        safe_model = redact_text(outcome.reported_model, secrets=secrets) if outcome.reported_model else None
        safe_finish = redact_text(outcome.finish_reason, secrets=secrets)[:64] if outcome.finish_reason else None
        preview = (
            redact_text(outcome.text.strip(), secrets=secrets)[:160]
            if include_raw_preview
            else None
        )
        probe_results.append(
            ProbeResult(
                probe_id=pdef.probe_id,
                title=pdef.title,
                passed=passed,
                reason=safe_reason,
                http_status=outcome.http_status,
                elapsed_s=outcome.elapsed_s,
                ttft_s=outcome.ttft_s,
                first_event_s=outcome.first_event_s,
                input_tokens=outcome.input_tokens,
                output_tokens=outcome.output_tokens,
                reasoning_tokens=outcome.reasoning_tokens,
                reported_model=safe_model,
                finish_reason=safe_finish,
                error=safe_error,
                response_preview=preview,
            )
        )

    for idx in range(perf_runs):
        perf_outcome = execute_probe_call(
            target,
            ProbeRequest(
                user_prompt=f"Reply with exactly three words about reliability (sample {idx + 1}).",
                max_tokens=32,
                temperature=0.0,
                stream=True,
            ),
            timeout=timeout,
            allow_insecure_http=allow_insecure_http,
        )
        perf_outcomes.append(perf_outcome)

    behavior_profile: Optional[Dict[str, Dict[str, int]]] = None
    drift_comparison: Optional[DriftComparison] = None
    if drift_samples > 0:
        behavior_profile, drift_outcomes = collect_behavior_profile(
            target,
            samples_per_prompt=drift_samples,
            timeout=timeout,
            allow_insecure_http=allow_insecure_http,
        )
        if baseline_profile is not None:
            drift_comparison = compare_behavior_profiles(
                baseline_profile,
                behavior_profile,
                required_prompt_ids=DRIFT_PROMPT_IDS,
                min_valid_samples_per_prompt=min_drift_samples,
                drift_jsd_threshold=drift_threshold,
            )

    all_outcomes = probe_outcomes + perf_outcomes + drift_outcomes
    total_calls = len(all_outcomes)
    successful_outcomes = [o for o in all_outcomes if o.ok]
    successful_calls = len(successful_outcomes)
    availability_rate = round(successful_calls / total_calls, 4) if total_calls else 0.0

    probes_total = len(probe_results)
    probes_passed = sum(1 for r in probe_results if r.passed)
    capability_pass_rate = round(probes_passed / probes_total, 4) if probes_total else 0.0

    reported_models = sorted(
        {redact_text(o.reported_model, secrets=secrets) for o in successful_outcomes if o.reported_model}
    )
    total_in = sum(o.input_tokens for o in all_outcomes if o.input_tokens is not None)
    total_out = sum(o.output_tokens for o in all_outcomes if o.output_tokens is not None)
    total_reason = sum(o.reasoning_tokens for o in all_outcomes if o.reasoning_tokens is not None)
    total_cache = sum(o.cache_read_tokens for o in all_outcomes if o.cache_read_tokens is not None)
    missing_usage = sum(
        1 for o in successful_outcomes if (o.input_tokens is None or o.output_tokens is None)
    )
    usage_rate = (
        round((successful_calls - missing_usage) / successful_calls, 4)
        if successful_calls > 0
        else 0.0
    )

    # 分工作负载汇报延迟：perf_ttft_stats / perf_elapsed_stats 严格只统计 perf_outcomes
    perf_ok = [o for o in perf_outcomes if o.ok]
    perf_ttft_stats = summarize_latencies([o.ttft_s for o in perf_ok if o.ttft_s is not None])
    perf_elapsed_stats = summarize_latencies([o.elapsed_s for o in perf_ok])
    probe_elapsed_stats = summarize_latencies([o.elapsed_s for o in probe_outcomes if o.ok])

    # 精确整数比较确定评级（不使用四舍五入浮点率）
    if successful_calls == 0 or (probes_total > 0 and probes_passed * 2 < probes_total):
        status = "FAIL"
    elif probes_passed == probes_total and successful_calls == total_calls:
        status = "PASS"
    else:
        status = "DEGRADED"

    return AuditReport(
        label=target.label,
        protocol=target.protocol,
        base_url=redact_url(target.base_url),
        model=target.model,
        probe_version=PROBE_VERSION,
        audited_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_calls=total_calls,
        successful_calls=successful_calls,
        availability_rate=availability_rate,
        probes_total=probes_total,
        probes_passed=probes_passed,
        capability_pass_rate=capability_pass_rate,
        status=status,
        reported_models=reported_models,
        total_input_tokens=total_in,
        total_output_tokens=total_out,
        total_reasoning_tokens=total_reason,
        total_cache_read_tokens=total_cache,
        missing_usage_calls=missing_usage,
        usage_reporting_rate=usage_rate,
        perf_ttft_stats=perf_ttft_stats,
        perf_elapsed_stats=perf_elapsed_stats,
        probe_elapsed_stats=probe_elapsed_stats,
        probes=probe_results,
        behavior_profile=behavior_profile,
        drift_comparison=drift_comparison,
        error=None,
    )


def _make_error_report(target: TargetSpec, error_msg: str) -> AuditReport:
    empty_lat = summarize_latencies([])
    return AuditReport(
        label=target.label,
        protocol=target.protocol,
        base_url=redact_url(target.base_url),
        model=target.model,
        probe_version=PROBE_VERSION,
        audited_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_calls=0,
        successful_calls=0,
        availability_rate=0.0,
        probes_total=0,
        probes_passed=0,
        capability_pass_rate=0.0,
        status="FAIL",
        reported_models=[],
        total_input_tokens=0,
        total_output_tokens=0,
        total_reasoning_tokens=0,
        total_cache_read_tokens=0,
        missing_usage_calls=0,
        usage_reporting_rate=0.0,
        perf_ttft_stats=empty_lat,
        perf_elapsed_stats=empty_lat,
        probe_elapsed_stats=empty_lat,
        probes=[],
        error=redact_text(error_msg, secrets=[target.api_key] if target.api_key else []),
    )


def benchmark_targets(
    targets: Sequence[TargetSpec],
    *,
    probe_ids: Optional[Sequence[str]] = None,
    include_reasoning: bool = False,
    perf_runs: int = 2,
    drift_samples: int = 0,
    include_raw_preview: bool = False,
    seed: int = 20261130,
    timeout: float = 45.0,
    max_workers: int = 4,
    allow_insecure_http: bool = False,
) -> List[AuditReport]:
    """并行对多个端点执行横向 Benchmark，单目标异常隔离为 FAIL 报告行而不中断整批。"""
    if not targets:
        raise ValueError("至少需要 1 个审计目标")
    workers = max(1, min(int(max_workers), len(targets), 8))
    indexed_reports: Dict[int, AuditReport] = {}

    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map = {
            pool.submit(
                audit_target,
                target,
                probe_ids=probe_ids,
                include_reasoning=include_reasoning,
                perf_runs=perf_runs,
                drift_samples=drift_samples,
                include_raw_preview=include_raw_preview,
                seed=seed,
                timeout=timeout,
                allow_insecure_http=allow_insecure_http,
            ): (idx, target)
            for idx, target in enumerate(targets)
        }
        for future in as_completed(future_map):
            idx, target = future_map[future]
            try:
                indexed_reports[idx] = future.result()
            except Exception as exc:
                indexed_reports[idx] = _make_error_report(target, str(exc))

    return [indexed_reports[i] for i in range(len(targets))]


def save_baseline_file(path: Path, target: TargetSpec, profile: Dict[str, Dict[str, int]]) -> None:
    """原子保存封闭词表行为漂移基线 JSON（不含 API Key、不含 URL 路径、不含任意上游正文）。"""
    vocab_by_id = {pid: vocab | {"_other"} for pid, _, vocab in DRIFT_PROMPTS}
    sanitized_prompts: Dict[str, Dict[str, int]] = {}
    for pid in DRIFT_PROMPT_IDS:
        dist = profile.get(pid) or {}
        allowed = vocab_by_id[pid]
        sanitized_prompts[pid] = {
            k: v for k, v in dist.items() if k in allowed and type(v) is int and v > 0
        }

    secrets = [target.api_key] if target.api_key else []
    payload = {
        "schema_version": "2.0",
        "probe_version": PROBE_VERSION,
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "label": redact_text(target.label, secrets=secrets),
        "protocol": target.protocol,
        "endpoint_origin": redact_url(target.base_url, include_path=False),
        "model": redact_text(target.model, secrets=secrets),
        "prompts": sanitized_prompts,
    }
    safe_atomic_write_text(path, json.dumps(payload, ensure_ascii=False, indent=2) + "\n", mode=0o600)


def load_baseline_file(path: Path) -> Dict[str, Dict[str, int]]:
    """严格读取并校验历史行为漂移基线文件（验证版本、完整题集、封闭词表与正整数计数）。"""
    if os.path.lexists(path) and path.is_symlink():
        raise ValueError(f"安全拦截：拒绝读取符号链接基线文件 {path}")
    if not path.exists():
        raise FileNotFoundError(f"未找到基线文件：{path}")
    data = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_no_duplicate_keys_hook)
    if not isinstance(data, dict) or data.get("schema_version") != "2.0":
        raise ValueError(f"基线文件 schema_version 不兼容（需要 '2.0'）：{path}")
    if not isinstance(data.get("prompts"), dict):
        raise ValueError(f"基线文件缺少有效的 'prompts' 对象：{path}")

    vocab_by_id = {pid: vocab | {"_other"} for pid, _, vocab in DRIFT_PROMPTS}
    prompts: Dict[str, Dict[str, int]] = {}
    for pid in DRIFT_PROMPT_IDS:
        if pid not in data["prompts"] or not isinstance(data["prompts"][pid], dict):
            raise ValueError(f"基线文件缺少必需题集 'prompts.{pid}'")
        dist = data["prompts"][pid]
        allowed = vocab_by_id[pid]
        parsed_dist: Dict[str, int] = {}
        for k, v in dist.items():
            if not isinstance(k, str) or k not in allowed:
                raise ValueError(f"基线文件 prompts.{pid} 包含不在封闭词表内的类别：{k!r}")
            if type(v) is not int or v <= 0:
                raise ValueError(f"基线文件 prompts.{pid}[{k!r}] 计数必须为正整数")
            parsed_dist[k] = v
        prompts[pid] = parsed_dist
    return prompts
