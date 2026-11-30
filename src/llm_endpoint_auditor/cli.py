"""llm-endpoint-auditor 命令行入口。"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from . import __version__
from .engine import (
    audit_target,
    benchmark_targets,
    collect_behavior_profile,
    load_baseline_file,
    load_targets_file,
    parse_credential_bindings,
    safe_atomic_write_text,
    save_baseline_file,
)
from .http_client import validate_base_url, validate_timeout
from .probes import ALL_PROBE_IDS, DRIFT_PROMPT_IDS, PROBE_REGISTRY
from .protocols import SUPPORTED_PROTOCOLS, TargetSpec
from .report import render_html_reports, render_markdown_reports
from .stats import compare_behavior_profiles


def _resolve_single_target(args: argparse.Namespace) -> TargetSpec:
    base_url = validate_base_url(args.base_url, allow_insecure_http=args.allow_insecure_http)
    env_name = (args.api_key_env or "OPENAI_API_KEY").strip()
    api_key = (args.api_key or os.environ.get(env_name, "")).strip()
    if not api_key:
        raise ValueError(f"未检测到 API Key：请设置环境变量 {env_name} 或传入 --api-key")
    label = (args.label or args.model).strip()
    return TargetSpec(
        label=label,
        protocol=args.protocol,
        base_url=base_url,
        model=args.model.strip(),
        api_key=api_key,
        api_key_env=env_name,
        max_tokens_param=getattr(args, "max_tokens_param", "max_tokens"),
        temperature_supported=not getattr(args, "no_temperature", False),
    )


def _write_output_file(path_str: Optional[str], content: str) -> None:
    if not path_str:
        return
    safe_atomic_write_text(Path(path_str), content, mode=0o600)


def _validate_threshold(threshold: float) -> float:
    if not math.isfinite(threshold) or not (0.0 <= threshold <= 1.0):
        raise ValueError("--threshold 必须为 [0.0, 1.0] 之间的有限数值")
    return float(threshold)


def _cmd_probes(args: argparse.Namespace) -> int:
    items = [
        {
            "id": p.probe_id,
            "title": p.title,
            "optional": p.optional,
            "description": p.description,
        }
        for p in PROBE_REGISTRY.values()
    ]
    if args.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0
    for item in items:
        tag = "[optional]" if item["optional"] else "[default] "
        print(f"- {item['id']:<18} {tag} {item['title']} — {item['description']}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    validate_timeout(args.timeout)
    _validate_threshold(args.threshold)
    target = _resolve_single_target(args)
    probe_list = [p.strip() for p in args.probes.split(",") if p.strip()] if args.probes else None
    baseline = load_baseline_file(Path(args.baseline)) if args.baseline else None
    drift_samples = args.drift_samples
    if baseline is not None and drift_samples == 0:
        drift_samples = 5

    report = audit_target(
        target,
        probe_ids=probe_list,
        include_reasoning=args.include_reasoning,
        perf_runs=args.perf_runs,
        drift_samples=drift_samples,
        baseline_profile=baseline,
        drift_threshold=args.threshold,
        min_drift_samples=args.min_samples,
        include_raw_preview=args.include_preview,
        seed=args.seed,
        timeout=args.timeout,
        allow_insecure_http=args.allow_insecure_http,
    )

    _write_output_file(args.html, render_html_reports([report]))
    _write_output_file(args.markdown, render_markdown_reports([report]))

    failed = (report.status == "FAIL") or (args.strict and report.status != "PASS")
    if args.strict and report.drift_comparison and report.drift_comparison.status in (
        "DRIFT_DETECTED",
        "INSUFFICIENT_EVIDENCE",
    ):
        failed = True

    if args.json:
        payload = report.to_dict()
        payload["ok"] = not failed
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1 if failed else 0

    print(render_markdown_reports([report]))
    if args.html:
        print(f"HTML 报告已保存至：{args.html}")
    if args.markdown:
        print(f"Markdown 报告已保存至：{args.markdown}")
    return 1 if failed else 0


def _cmd_bench(args: argparse.Namespace) -> int:
    validate_timeout(args.timeout)
    raw_bindings: List[str] = list(args.bind_env or [])
    env_bindings = os.environ.get("LEA_CREDENTIAL_BINDINGS", "").strip()
    if env_bindings:
        raw_bindings.append(env_bindings)
    bindings = parse_credential_bindings(raw_bindings)

    targets = load_targets_file(
        Path(args.targets),
        credential_bindings=bindings,
        allow_insecure_http=args.allow_insecure_http,
    )
    probe_list = [p.strip() for p in args.probes.split(",") if p.strip()] if args.probes else None

    reports = benchmark_targets(
        targets,
        probe_ids=probe_list,
        include_reasoning=args.include_reasoning,
        perf_runs=args.perf_runs,
        drift_samples=args.drift_samples,
        include_raw_preview=args.include_preview,
        seed=args.seed,
        timeout=args.timeout,
        max_workers=args.workers,
        allow_insecure_http=args.allow_insecure_http,
    )

    _write_output_file(args.html, render_html_reports(reports))
    _write_output_file(args.markdown, render_markdown_reports(reports))

    all_failed = all(r.status == "FAIL" for r in reports)
    any_not_pass = any(r.status != "PASS" for r in reports)
    failed = all_failed or (args.strict and any_not_pass)

    if args.json:
        print(
            json.dumps(
                {
                    "ok": not failed,
                    "count": len(reports),
                    "reports": [r.to_dict() for r in reports],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 1 if failed else 0

    print(render_markdown_reports(reports))
    if args.html:
        print(f"HTML 报告已保存至：{args.html}")
    if args.markdown:
        print(f"Markdown 报告已保存至：{args.markdown}")
    return 1 if failed else 0


def _cmd_baseline_save(args: argparse.Namespace) -> int:
    validate_timeout(args.timeout)
    if args.min_samples < 1:
        raise ValueError("--min-samples 必须 >= 1")
    target = _resolve_single_target(args)
    profile, outcomes = collect_behavior_profile(
        target,
        samples_per_prompt=args.samples,
        timeout=args.timeout,
        allow_insecure_http=args.allow_insecure_http,
    )
    for pid in DRIFT_PROMPT_IDS:
        valid_n = sum(profile.get(pid, {}).values())
        if valid_n < args.min_samples:
            raise ValueError(
                f"题目 {pid} 有效可归类样本数不足（{valid_n} < {args.min_samples}），拒绝保存残缺基线"
            )

    out_path = Path(args.output)
    save_baseline_file(out_path, target, profile)
    ok_calls = sum(1 for o in outcomes if o.ok)
    if args.json:
        print(
            json.dumps(
                {
                    "ok": True,
                    "output": str(out_path),
                    "successful_calls": ok_calls,
                    "total_calls": len(outcomes),
                    "prompts": profile,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    print(f"已保存脱敏行为基线至：{out_path}（有效采样 {ok_calls}/{len(outcomes)}）")
    return 0


def _cmd_baseline_diff(args: argparse.Namespace) -> int:
    validate_timeout(args.timeout)
    _validate_threshold(args.threshold)
    target = _resolve_single_target(args)
    baseline = load_baseline_file(Path(args.baseline))
    current, _ = collect_behavior_profile(
        target,
        samples_per_prompt=args.samples,
        timeout=args.timeout,
        allow_insecure_http=args.allow_insecure_http,
    )
    diff = compare_behavior_profiles(
        baseline,
        current,
        required_prompt_ids=DRIFT_PROMPT_IDS,
        min_valid_samples_per_prompt=args.min_samples,
        drift_jsd_threshold=args.threshold,
    )
    failed = diff.status in ("DRIFT_DETECTED", "INSUFFICIENT_EVIDENCE")
    if args.json:
        payload = diff.to_dict()
        payload["ok"] = not failed
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 1 if failed else 0
    print(
        f"[{diff.status}] compared={diff.compared_prompts}/{diff.expected_prompts}, "
        f"skipped={diff.skipped_prompts}, mean_jsd={diff.mean_jsd}, "
        f"max_jsd={diff.max_jsd}, similarity_index={diff.similarity_index}"
    )
    print(f"说明：{diff.disclaimer}")
    return 1 if failed else 0


def _add_single_target_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--protocol", choices=list(SUPPORTED_PROTOCOLS), default="openai_chat", help="目标接口协议")
    p.add_argument("--base-url", required=True, help="目标 API Base URL（默认仅允许 https:// 或本机回环）")
    p.add_argument("--model", required=True, help="待测试的模型 ID")
    p.add_argument("--label", help="报告中展示的目标名称（默认同 --model）")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", help="读取 API Key 的环境变量名")
    p.add_argument("--api-key", help="API Key（仅建议本地临时调试，可能暴露于进程参数和 Shell 历史）")
    p.add_argument(
        "--max-tokens-param",
        choices=["max_tokens", "max_completion_tokens"],
        default="max_tokens",
        help="OpenAI Chat 使用的最大输出字段名（o-series 等推理模型可选 max_completion_tokens）",
    )
    p.add_argument("--no-temperature", action="store_true", help="对不支持 temperature 的模型跳过该参数")
    p.add_argument("--timeout", type=float, default=45.0, help="单步 I/O 超时与流式读行截止秒数（默认 45）")
    p.add_argument("--allow-insecure-http", action="store_true", help="允许非本机明文 http:// 端点")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="llm-endpoint-auditor",
        description="零依赖多协议 LLM 端点协议一致性、延迟与行为漂移巡检 CLI。",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_probes = sub.add_parser("probes", help="列出全部内置协议与能力探针")
    p_probes.add_argument("--json", action="store_true")
    p_probes.set_defaults(func=_cmd_probes)

    p_audit = sub.add_parser("audit", help="对单个 LLM 端点执行协议能力、流式延迟与用量巡检")
    _add_single_target_args(p_audit)
    p_audit.add_argument("--probes", help=f"逗号分隔的探针子集（可选：{','.join(ALL_PROBE_IDS)}）")
    p_audit.add_argument("--include-reasoning", action="store_true", help="额外运行可选 reasoning 探针")
    p_audit.add_argument("--perf-runs", type=int, default=2, help="额外流式延迟采样次数（0-20，默认 2）")
    p_audit.add_argument("--drift-samples", type=int, default=0, help="行为漂移每题采样次数（0 表示跳过）")
    p_audit.add_argument("--baseline", help="用于漂移对比的历史基线 JSON 路径")
    p_audit.add_argument("--min-samples", type=int, default=3, help="单题最小有效漂移样本数（默认 3）")
    p_audit.add_argument("--threshold", type=float, default=0.25, help="JSD 漂移告警阈值 [0.0, 1.0]（默认 0.25）")
    p_audit.add_argument("--include-preview", action="store_true", help="在报告中附带经脱敏的模型正文预览（默认关闭）")
    p_audit.add_argument("--seed", type=int, default=20261130, help="探针题目随机种子")
    p_audit.add_argument("--strict", action="store_true", help="任意探针失败或漂移检出/证据不足均返回退出码 1")
    p_audit.add_argument("--html", help="导出防 XSS 独立 HTML 报告路径")
    p_audit.add_argument("--markdown", help="导出安全围栏 Markdown 报告路径")
    p_audit.add_argument("--json", action="store_true")
    p_audit.set_defaults(func=_cmd_audit)

    p_bench = sub.add_parser("bench", help="按 targets.json 并行横向对比多个端点（需显式 --bind-env 授权）")
    p_bench.add_argument("--targets", required=True, help="多端点配置 JSON 文件路径")
    p_bench.add_argument(
        "--bind-env",
        action="append",
        help="可信运行时凭证-主机绑定（格式 ENV_NAME=hostname，可重复传参或用 LEA_CREDENTIAL_BINDINGS）",
    )
    p_bench.add_argument("--probes", help="逗号分隔的探针子集")
    p_bench.add_argument("--include-reasoning", action="store_true")
    p_bench.add_argument("--perf-runs", type=int, default=2)
    p_bench.add_argument("--drift-samples", type=int, default=0)
    p_bench.add_argument("--include-preview", action="store_true", help="在报告中附带脱敏预览（默认关闭）")
    p_bench.add_argument("--seed", type=int, default=20261130)
    p_bench.add_argument("--workers", type=int, default=4)
    p_bench.add_argument("--timeout", type=float, default=45.0)
    p_bench.add_argument("--allow-insecure-http", action="store_true")
    p_bench.add_argument("--strict", action="store_true", help="任意目标非 PASS 返回退出码 1")
    p_bench.add_argument("--html", help="导出独立 HTML 对比报告路径")
    p_bench.add_argument("--markdown", help="导出 Markdown 对比报告路径")
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_bench)

    p_bsave = sub.add_parser("baseline-save", help="采集并保存封闭词表行为漂移基线（v2.0）")
    _add_single_target_args(p_bsave)
    p_bsave.add_argument("--samples", type=int, default=5, help="每题采样次数（默认 5）")
    p_bsave.add_argument("--min-samples", type=int, default=3, help="每题保存所需最小有效样本数（默认 3）")
    p_bsave.add_argument("--output", required=True, help="保存基线 JSON 路径")
    p_bsave.add_argument("--json", action="store_true")
    p_bsave.set_defaults(func=_cmd_baseline_save)

    p_bdiff = sub.add_parser("baseline-diff", help="对比目标端点当前采样与历史基线的行为漂移（JSD）")
    _add_single_target_args(p_bdiff)
    p_bdiff.add_argument("--baseline", required=True, help="历史基线 JSON 路径")
    p_bdiff.add_argument("--samples", type=int, default=5, help="每题采样次数（默认 5）")
    p_bdiff.add_argument("--min-samples", type=int, default=3, help="单题最小有效样本阈值（默认 3）")
    p_bdiff.add_argument("--threshold", type=float, default=0.25, help="JSD 漂移告警阈值 [0.0, 1.0]（默认 0.25）")
    p_bdiff.add_argument("--json", action="store_true")
    p_bdiff.set_defaults(func=_cmd_baseline_diff)

    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, FileNotFoundError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"执行失败：{exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
