"""严格统计口径：R-7 线性插值分位数与完整题集对齐的 JSD 行为漂移分析。"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence


@dataclass(frozen=True)
class LatencyStats:
    """延迟分布统计结果。"""

    sample_count: int
    min_s: Optional[float]
    p50_s: Optional[float]
    p95_s: Optional[float]
    max_s: Optional[float]
    mean_s: Optional[float]
    low_sample_warning: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def percentile_linear(values: Sequence[float], q: float) -> Optional[float]:
    """按标准 R-7 线性插值计算分位数（0 <= q <= 100）。"""
    if not values:
        return None
    if not (0.0 <= q <= 100.0):
        raise ValueError(f"分位点 q 必须在 [0, 100] 区间内，收到：{q}")
    clean = sorted(float(v) for v in values if math.isfinite(float(v)))
    if not clean:
        return None
    if len(clean) == 1:
        return round(clean[0], 4)

    pos = (len(clean) - 1) * (q / 100.0)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(clean[lo], 4)
    frac = pos - lo
    return round(clean[lo] + (clean[hi] - clean[lo]) * frac, 4)


def summarize_latencies(values: Sequence[float], *, min_recommended_samples: int = 5) -> LatencyStats:
    """汇总延迟样本的 min / P50 / P95 / max / mean，并显式标注低样本警告。"""
    clean = [float(v) for v in values if math.isfinite(float(v)) and float(v) >= 0.0]
    n = len(clean)
    if n == 0:
        return LatencyStats(
            sample_count=0,
            min_s=None,
            p50_s=None,
            p95_s=None,
            max_s=None,
            mean_s=None,
            low_sample_warning=True,
        )
    return LatencyStats(
        sample_count=n,
        min_s=round(min(clean), 4),
        p50_s=percentile_linear(clean, 50.0),
        p95_s=percentile_linear(clean, 95.0),
        max_s=round(max(clean), 4),
        mean_s=round(sum(clean) / n, 4),
        low_sample_warning=(n < min_recommended_samples),
    )


def _normalize_counts(counts: Dict[str, int]) -> Dict[str, float]:
    total = sum(v for v in counts.values() if type(v) is int and v > 0)
    if total <= 0:
        return {}
    return {k: v / total for k, v in counts.items() if type(v) is int and v > 0}


def jensen_shannon_divergence(dist_a: Dict[str, int], dist_b: Dict[str, int]) -> Optional[float]:
    """计算两组离散频次分布的归一化 Jensen-Shannon Divergence（以 2 为底，值域 [0, 1]）。"""
    p = _normalize_counts(dist_a)
    q = _normalize_counts(dist_b)
    if not p or not q:
        return None
    keys = set(p.keys()) | set(q.keys())
    jsd = 0.0
    for k in keys:
        pk = p.get(k, 0.0)
        qk = q.get(k, 0.0)
        mk = 0.5 * (pk + qk)
        if pk > 0.0:
            jsd += 0.5 * pk * math.log2(pk / mk)
        if qk > 0.0:
            jsd += 0.5 * qk * math.log2(qk / mk)
    return round(min(1.0, max(0.0, jsd)), 6)


@dataclass(frozen=True)
class DriftComparison:
    """两组行为采样基线的完整题集对比结果（缺失必需题绝不误报 CONSISTENT）。"""

    status: str  # "CONSISTENT" | "DRIFT_DETECTED" | "INSUFFICIENT_EVIDENCE"
    expected_prompts: int
    compared_prompts: int
    skipped_prompts: int
    mean_jsd: Optional[float]
    max_jsd: Optional[float]
    similarity_index: Optional[float]
    per_prompt: Dict[str, Dict[str, object]]
    disclaimer: str = "行为分布相似度指标 (1 - JSD) 仅为经验统计漂移线索，不构成闭源模型的密码学身份证明。"

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def compare_behavior_profiles(
    baseline_prompts: Dict[str, Dict[str, int]],
    current_prompts: Dict[str, Dict[str, int]],
    *,
    required_prompt_ids: Optional[Sequence[str]] = None,
    min_valid_samples_per_prompt: int = 3,
    drift_jsd_threshold: float = 0.25,
) -> DriftComparison:
    """严格按完整必测题集对齐比较两组行为频次分布。

    边界保证：
    - 校验 threshold 为 [0.0, 1.0] 有限浮点数、min_valid_samples_per_prompt >= 1；
    - 任一必需题缺失或样本不足均计入 `skipped_prompts`，仅当全部必需题均满足有效样本阈值时，
      才允许给出 `CONSISTENT` 结论；若存在已比较题超过阈值则立即返回 `DRIFT_DETECTED`。
    """
    if type(min_valid_samples_per_prompt) is not int or min_valid_samples_per_prompt < 1:
        raise ValueError("min_valid_samples_per_prompt 必须为 >= 1 的整数")
    if not isinstance(drift_jsd_threshold, (int, float)) or isinstance(drift_jsd_threshold, bool):
        raise ValueError("drift_jsd_threshold 必须为数值")
    if not math.isfinite(float(drift_jsd_threshold)) or not (0.0 <= float(drift_jsd_threshold) <= 1.0):
        raise ValueError("drift_jsd_threshold 必须在 [0.0, 1.0] 区间内的有限浮点数")

    all_ids = (
        list(required_prompt_ids)
        if required_prompt_ids is not None
        else sorted(set(baseline_prompts.keys()) | set(current_prompts.keys()))
    )
    per_prompt: Dict[str, Dict[str, object]] = {}
    jsds: List[float] = []
    skipped = 0

    for pid in all_ids:
        b_counts = baseline_prompts.get(pid) or {}
        c_counts = current_prompts.get(pid) or {}
        b_n = sum(v for v in b_counts.values() if type(v) is int and v > 0)
        c_n = sum(v for v in c_counts.values() if type(v) is int and v > 0)
        if b_n < min_valid_samples_per_prompt or c_n < min_valid_samples_per_prompt:
            skipped += 1
            per_prompt[pid] = {
                "status": "INSUFFICIENT_EVIDENCE",
                "baseline_samples": b_n,
                "current_samples": c_n,
                "jsd": None,
                "similarity_index": None,
            }
            continue
        jsd = jensen_shannon_divergence(b_counts, c_counts)
        if jsd is None:
            skipped += 1
            continue
        jsds.append(jsd)
        per_prompt[pid] = {
            "status": "DRIFT" if jsd >= drift_jsd_threshold else "OK",
            "baseline_samples": b_n,
            "current_samples": c_n,
            "jsd": jsd,
            "similarity_index": round(1.0 - jsd, 6),
        }

    expected_count = len(all_ids)
    if not jsds:
        return DriftComparison(
            status="INSUFFICIENT_EVIDENCE",
            expected_prompts=expected_count,
            compared_prompts=0,
            skipped_prompts=skipped,
            mean_jsd=None,
            max_jsd=None,
            similarity_index=None,
            per_prompt=per_prompt,
        )

    mean_jsd = round(sum(jsds) / len(jsds), 6)
    max_jsd = round(max(jsds), 6)
    similarity = round(1.0 - mean_jsd, 6)

    if mean_jsd >= drift_jsd_threshold or max_jsd >= drift_jsd_threshold:
        status = "DRIFT_DETECTED"
    elif skipped > 0 or len(jsds) < expected_count:
        status = "INSUFFICIENT_EVIDENCE"
    else:
        status = "CONSISTENT"

    return DriftComparison(
        status=status,
        expected_prompts=expected_count,
        compared_prompts=len(jsds),
        skipped_prompts=skipped,
        mean_jsd=mean_jsd,
        max_jsd=max_jsd,
        similarity_index=similarity,
        per_prompt=per_prompt,
    )
