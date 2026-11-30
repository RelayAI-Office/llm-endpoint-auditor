"""测试分位数 R-7、strict_json 严控额外键/重复键/NaN 与漂移完整题集边界。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from llm_endpoint_auditor.probes import PROBE_REGISTRY
from llm_endpoint_auditor.protocols import CallOutcome
from llm_endpoint_auditor.stats import (
    compare_behavior_profiles,
    jensen_shannon_divergence,
    percentile_linear,
    summarize_latencies,
)


class ProbesAndStatsTestCase(unittest.TestCase):
    def test_percentile_linear_never_reports_p95_below_p50(self) -> None:
        stats = summarize_latencies([0.1, 1.0])
        self.assertEqual(stats.sample_count, 2)
        self.assertEqual(stats.p50_s, 0.55)
        self.assertEqual(stats.p95_s, 0.955)
        self.assertTrue(stats.low_sample_warning)
        self.assertIsNone(percentile_linear([], 95.0))

    def test_strict_json_probe_rejects_extra_keys_dup_keys_and_nan(self) -> None:
        evaluator = PROBE_REGISTRY["strict_json"].evaluate
        ctx = {"expected_sum": 30}
        for bad_json in (
            '{"sum": 30, "status": "ok", "extra": 1}',
            '{"sum": 30, "sum": 30, "status": "ok"}',
            '{"sum": 30, "status": "ok", "x": NaN}',
        ):
            ok, _ = evaluator(CallOutcome(ok=True, http_status=200, text=bad_json), ctx)
            self.assertFalse(ok, f"应拒绝不合规 JSON: {bad_json}")

        ok_good, _ = evaluator(CallOutcome(ok=True, http_status=200, text='{"sum": 30, "status": "ok"}'), ctx)
        self.assertTrue(ok_good)

    def test_behavior_drift_requires_all_required_prompts_and_valid_threshold(self) -> None:
        # 仅覆盖 1/3 必需题绝不能判 CONSISTENT
        partial = compare_behavior_profiles(
            {"drift_color": {"blue": 5}},
            {"drift_color": {"blue": 5}},
            required_prompt_ids=("drift_color", "drift_number", "drift_animal"),
            min_valid_samples_per_prompt=3,
        )
        self.assertEqual(partial.status, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(partial.skipped_prompts, 2)

        # 全部必测题一致才可判 CONSISTENT
        full_same = compare_behavior_profiles(
            {"drift_color": {"blue": 5}, "drift_number": {"7": 5}, "drift_animal": {"fox": 5}},
            {"drift_color": {"blue": 5}, "drift_number": {"7": 5}, "drift_animal": {"fox": 5}},
            required_prompt_ids=("drift_color", "drift_number", "drift_animal"),
            min_valid_samples_per_prompt=3,
        )
        self.assertEqual(full_same.status, "CONSISTENT")
        self.assertEqual(full_same.similarity_index, 1.0)

        # 任一单题明显漂移即可触发 DRIFT_DETECTED（不被平均掩盖）
        single_drift = compare_behavior_profiles(
            {"drift_color": {"blue": 5}, "drift_number": {"7": 5}, "drift_animal": {"fox": 5}},
            {"drift_color": {"red": 5}, "drift_number": {"7": 5}, "drift_animal": {"fox": 5}},
            required_prompt_ids=("drift_color", "drift_number", "drift_animal"),
            min_valid_samples_per_prompt=3,
            drift_jsd_threshold=0.5,
        )
        self.assertEqual(single_drift.status, "DRIFT_DETECTED")
        self.assertEqual(single_drift.max_jsd, 1.0)

        # 拒绝 NaN 或越界 threshold
        for bad_th in (float("nan"), -0.1, 1.5):
            with self.assertRaises(ValueError):
                compare_behavior_profiles({}, {}, drift_jsd_threshold=bad_th)

        self.assertEqual(jensen_shannon_divergence({"a": 3}, {"b": 3}), 1.0)


if __name__ == "__main__":
    unittest.main()
