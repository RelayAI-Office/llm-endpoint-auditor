"""报告导出器：支持 JSON、防注入 Markdown（表格禁用链接/HTML，详情用动态围栏）与防 XSS HTML。"""

from __future__ import annotations

import html
import re
from typing import Optional, Sequence

from .engine import AuditReport


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _fmt_sec(val: Optional[float]) -> str:
    return f"{val:.3f}s" if val is not None else "N/A"


def _safe_md_cell(text: str) -> str:
    """对进入 Markdown 表格单元格的文本做严格转义，阻断链接、图片、反引号与原始 HTML 注入。"""
    cleaned = str(text or "").replace("\r", " ").replace("\n", " ")
    for ch, repl in (
        ("\\", "\\\\"),
        ("|", "\\|"),
        ("`", "'"),
        ("<", "&lt;"),
        (">", "&gt;"),
        ("[", "\\["),
        ("]", "\\]"),
        ("(", "\\("),
        (")", "\\)"),
        ("!", "\\!"),
    ):
        cleaned = cleaned.replace(ch, repl)
    return cleaned


def _safe_fence(text: str, lang: str = "text") -> str:
    runs = re.findall(r"`+", text or "")
    length = max((len(r) for r in runs), default=2) + 1
    fence = "`" * max(3, length)
    return f"{fence}{lang}\n{text}\n{fence}"


def render_markdown_reports(reports: Sequence[AuditReport]) -> str:
    """渲染单端点或多端点横向对比 Markdown 报告。"""
    lines = [
        "# LLM Endpoint Protocol & Quality Audit Report",
        "",
        "| Target | Protocol | Model | Status | Availability | Capability | Stream TTFT P50 / P95 | Perf Elapsed P50 / P95 | Usage Reported |",
        "|---|---|---|---|---:|---:|---|---|---:|",
    ]
    for r in reports:
        ttft_str = f"{_fmt_sec(r.perf_ttft_stats.p50_s)} / {_fmt_sec(r.perf_ttft_stats.p95_s)} (n={r.perf_ttft_stats.sample_count})"
        elap_str = f"{_fmt_sec(r.perf_elapsed_stats.p50_s)} / {_fmt_sec(r.perf_elapsed_stats.p95_s)} (n={r.perf_elapsed_stats.sample_count})"
        lines.append(
            f"| `{_safe_md_cell(r.label)}` | `{_safe_md_cell(r.protocol)}` | `{_safe_md_cell(r.model)}` "
            f"| **{r.status}** | {_fmt_pct(r.availability_rate)} ({r.successful_calls}/{r.total_calls}) "
            f"| {_fmt_pct(r.capability_pass_rate)} ({r.probes_passed}/{r.probes_total}) "
            f"| {ttft_str} | {elap_str} | {_fmt_pct(r.usage_reporting_rate)} |"
        )

    lines.append("")
    for r in reports:
        lines.append(f"## `{_safe_md_cell(r.label)}` (`{_safe_md_cell(r.model)}`)")
        lines.append("")
        lines.append(
            f"- **Endpoint**: `{_safe_md_cell(r.base_url)}` | **Protocol**: `{_safe_md_cell(r.protocol)}` | "
            f"**Audited At**: `{r.audited_at}`"
        )
        lines.append(
            f"- **Tokens Observed**: input={r.total_input_tokens}, output={r.total_output_tokens}, "
            f"reasoning={r.total_reasoning_tokens}, cache_read={r.total_cache_read_tokens}, "
            f"missing_usage_calls={r.missing_usage_calls}"
        )
        if r.reported_models:
            lines.append(f"- **Upstream Reported Model(s)**: `{_safe_md_cell(', '.join(r.reported_models))}`")
        if r.perf_ttft_stats.low_sample_warning or r.perf_elapsed_stats.low_sample_warning:
            lines.append("- **Sample Note**: 流式性能样本数低于 5，P95 延迟仅作参考，建议使用 `--perf-runs 5` 或定时巡检累积窗口。")
        if r.drift_comparison is not None:
            dc = r.drift_comparison
            lines.append(
                f"- **Behavioral Drift**: `{dc.status}` (compared={dc.compared_prompts}/{dc.expected_prompts}, "
                f"skipped={dc.skipped_prompts}, mean_jsd={dc.mean_jsd}, max_jsd={dc.max_jsd}, "
                f"similarity_index={dc.similarity_index}) — {dc.disclaimer}"
            )
        if r.error:
            lines.append("")
            lines.append(_safe_fence(f"target_error={r.error}", "text"))
        lines.append("")
        lines.append("| Probe | Result | HTTP | Elapsed | Summary |")
        lines.append("|---|---|---:|---:|---|")
        for p in r.probes:
            res_txt = "PASS" if p.passed else "FAIL"
            http_txt = str(p.http_status) if p.http_status is not None else "-"
            summary = _safe_md_cell(p.reason) if p.passed else "FAIL (see diagnostics below)"
            lines.append(
                f"| `{_safe_md_cell(p.probe_id)}` | {res_txt} | {http_txt} | {p.elapsed_s:.3f}s | {summary} |"
            )
        lines.append("")
        failed_probes = [p for p in r.probes if not p.passed]
        if failed_probes:
            lines.append("### Failure Diagnostics")
            lines.append("")
            for fp in failed_probes:
                diag_lines = [
                    f"probe={fp.probe_id}",
                    f"reason={fp.reason}",
                    f"error={fp.error or 'none'}",
                ]
                if fp.response_preview is not None:
                    diag_lines.append(f"preview={fp.response_preview}")
                lines.append(_safe_fence("\n".join(diag_lines), "text"))
                lines.append("")

    return "\n".join(lines)


def render_html_reports(reports: Sequence[AuditReport]) -> str:
    """渲染独立 HTML 审计报告（所有动态字段均经 html.escape 转义并启用严格 CSP）。"""
    summary_rows: list[str] = []
    detail_sections: list[str] = []

    for r in reports:
        badge_cls = {"PASS": "ok", "DEGRADED": "warn", "FAIL": "err"}.get(r.status, "err")
        summary_rows.append(
            "<tr>"
            f"<td>{html.escape(r.label, quote=True)}</td>"
            f"<td><code>{html.escape(r.protocol, quote=True)}</code></td>"
            f"<td><code>{html.escape(r.model, quote=True)}</code></td>"
            f"<td><span class='badge {badge_cls}'>{html.escape(r.status, quote=True)}</span></td>"
            f"<td>{html.escape(_fmt_pct(r.availability_rate), quote=True)} ({r.successful_calls}/{r.total_calls})</td>"
            f"<td>{html.escape(_fmt_pct(r.capability_pass_rate), quote=True)} ({r.probes_passed}/{r.probes_total})</td>"
            f"<td>{html.escape(_fmt_sec(r.perf_ttft_stats.p50_s), quote=True)} / {html.escape(_fmt_sec(r.perf_ttft_stats.p95_s), quote=True)} (n={r.perf_ttft_stats.sample_count})</td>"
            f"<td>{html.escape(_fmt_sec(r.perf_elapsed_stats.p50_s), quote=True)} / {html.escape(_fmt_sec(r.perf_elapsed_stats.p95_s), quote=True)} (n={r.perf_elapsed_stats.sample_count})</td>"
            "</tr>"
        )

        probe_rows = "".join(
            "<tr>"
            f"<td><code>{html.escape(p.probe_id, quote=True)}</code></td>"
            f"<td><span class='badge {'ok' if p.passed else 'err'}'>{'PASS' if p.passed else 'FAIL'}</span></td>"
            f"<td>{html.escape(str(p.http_status) if p.http_status is not None else '-', quote=True)}</td>"
            f"<td>{p.elapsed_s:.3f}s</td>"
            f"<td>{html.escape(p.reason, quote=True)}</td>"
            "</tr>"
            for p in r.probes
        )

        drift_html = ""
        if r.drift_comparison is not None:
            dc = r.drift_comparison
            drift_html = (
                f"<p class='meta'><strong>Behavioral Drift:</strong> "
                f"{html.escape(dc.status, quote=True)} "
                f"(compared={dc.compared_prompts}/{dc.expected_prompts}, "
                f"mean_jsd={html.escape(str(dc.mean_jsd), quote=True)}, "
                f"similarity_index={html.escape(str(dc.similarity_index), quote=True)}) — "
                f"{html.escape(dc.disclaimer, quote=True)}</p>"
            )

        detail_sections.append(
            f"""
        <section class="card">
          <h2>{html.escape(r.label, quote=True)} · <code>{html.escape(r.model, quote=True)}</code></h2>
          <p class="meta">
            Endpoint: <code>{html.escape(r.base_url, quote=True)}</code> ·
            Protocol: <code>{html.escape(r.protocol, quote=True)}</code> ·
            Tokens: in={r.total_input_tokens}, out={r.total_output_tokens}, reasoning={r.total_reasoning_tokens}, cache_read={r.total_cache_read_tokens}, missing_usage={r.missing_usage_calls}
          </p>
          {drift_html}
          <table>
            <thead><tr><th>Probe</th><th>Result</th><th>HTTP</th><th>Elapsed</th><th>Detail</th></tr></thead>
            <tbody>{probe_rows}</tbody>
          </table>
        </section>"""
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';">
<title>LLM Endpoint Audit Report</title>
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ font-family: -apple-system, 'Segoe UI', system-ui, sans-serif; background: #f6f8fa; color: #1f2328; padding: 24px; }}
  .container {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin-bottom: 16px; }}
  .card {{ background: #fff; border: 1px solid #d0d7de; border-radius: 10px; padding: 18px; margin-bottom: 18px; overflow-x: auto; }}
  .card h2 {{ font-size: 16px; margin-bottom: 8px; }}
  .meta {{ font-size: 12px; color: #57606a; margin-bottom: 12px; line-height: 1.6; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 9px 12px; text-align: left; border-bottom: 1px solid #eaeef2; vertical-align: top; }}
  th {{ background: #f6f8fa; color: #57606a; font-weight: 600; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
  .badge.ok {{ background: #dafbe1; color: #116329; }}
  .badge.warn {{ background: #fff8c5; color: #9a6700; }}
  .badge.err {{ background: #ffebe9; color: #cf222e; }}
  .footer {{ text-align: center; font-size: 12px; color: #6e7781; margin-top: 20px; }}
</style>
</head>
<body>
  <div class="container">
    <h1>LLM Endpoint Protocol &amp; Quality Audit Report</h1>
    <section class="card">
      <h2>Summary Matrix</h2>
      <table>
        <thead>
          <tr><th>Target</th><th>Protocol</th><th>Model</th><th>Status</th><th>Availability</th><th>Capability</th><th>Stream TTFT P50 / P95</th><th>Perf Elapsed P50 / P95</th></tr>
        </thead>
        <tbody>{''.join(summary_rows)}</tbody>
      </table>
    </section>
    {''.join(detail_sections)}
    <footer class="footer">Generated by llm-endpoint-auditor · Protocol compliance &amp; latency observations only (not cryptographic model identity proof)</footer>
  </div>
</body>
</html>
"""
