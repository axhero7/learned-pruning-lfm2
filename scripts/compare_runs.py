#!/usr/bin/env python3
"""Compare saved evaluation JSON runs: Markdown/LaTeX tables + paired bootstrap tests.

Examples:
  # Summary table of all runs
  python scripts/compare_runs.py results/r0.json results/r2_50.json results/r4_50.json results/r5_50.json

  # LaTeX table + paired bootstrap significance test (R2 vs R4)
  python scripts/compare_runs.py results/r0.json results/r2_50.json results/r4_50.json \
      --format latex --pair results/r2_50.json results/r4_50.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from lfm2_prune.eval_utils import (
    CORE_LM_EVAL_TASKS,
    paired_bootstrap_diff_ci,
    paired_macro_bootstrap_diff_ci,
)


def _fmt_float(val: float | None, decimals: int = 2) -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}"


def _fmt_pct_ci(stat: dict[str, Any] | None, show_ci: bool = False) -> str:
    if not stat or stat.get("mean") is None:
        return "—"
    mean = stat["mean"] * 100.0
    if not show_ci or stat.get("ci_low") is None or stat.get("ci_high") is None:
        return f"{mean:.2f}"
    half = 0.5 * (stat["ci_high"] - stat["ci_low"]) * 100.0
    return f"{mean:.2f} ± {half:.2f}"


def _extract_row(record: dict[str, Any], path: Path) -> dict[str, Any]:
    name = str(record.get("run_name") or record.get("method") or path.stem)
    kept_pct = record.get("params_kept_pct")
    if kept_pct is None and isinstance(record.get("survival"), dict):
        kept_pct = record["survival"].get("kept_pct")

    ppl = record.get("perplexity") or {}
    fw_ppl = (ppl.get("fineweb_edu") or {}).get("ppl")
    wt2_ppl = (ppl.get("wikitext2") or {}).get("ppl")

    lm = record.get("lm_eval") or {}
    tasks = lm.get("tasks") or {}
    macro = lm.get("macro")

    return {
        "name": name,
        "kept_pct": kept_pct,
        "fw_ppl": fw_ppl,
        "wt2_ppl": wt2_ppl,
        "tasks": tasks,
        "macro": macro,
    }


def format_results_table(
    records: list[tuple[Path, dict[str, Any]]],
    fmt: str = "markdown",
    show_task_ci: bool = False,
) -> str:
    """Format saved eval JSON records into a Markdown or LaTeX results table."""
    rows = [_extract_row(rec, p) for p, rec in records]
    headers = [
        "Run",
        "Kept (%)",
        "FW PPL",
        "WT2 PPL",
        "ARC-E",
        "ARC-C",
        "HellaSwag",
        "PIQA",
        "WinoG",
        "Macro (95% CI)",
    ]

    formatted_rows: list[list[str]] = []
    for r in rows:
        cells = [
            r["name"],
            _fmt_float(r["kept_pct"], 1),
            _fmt_float(r["fw_ppl"], 2),
            _fmt_float(r["wt2_ppl"], 2),
        ]
        for task in CORE_LM_EVAL_TASKS:
            cells.append(_fmt_pct_ci(r["tasks"].get(task), show_ci=show_task_ci))
        cells.append(_fmt_pct_ci(r["macro"], show_ci=True))
        formatted_rows.append(cells)

    if fmt == "latex":
        col_spec = "l" + "r" * (len(headers) - 1)
        lines = [
            f"\\begin{{tabular}}{{{col_spec}}}",
            "\\toprule",
            " & ".join(headers).replace("%", "\\%") + " \\\\",
            "\\midrule",
        ]
        for cells in formatted_rows:
            escaped = [c.replace("_", "\\_").replace("%", "\\%").replace("±", "$\\pm$") for c in cells]
            lines.append(" & ".join(escaped) + " \\\\")
        lines.extend(["\\bottomrule", "\\end{tabular}"])
        return "\n".join(lines)

    # Markdown table
    widths = [max(len(h), *(len(r[i]) for r in formatted_rows)) for i, h in enumerate(headers)]
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join(
        ("-" * widths[i]) if i == 0 else ("-" * max(1, widths[i] - 1) + ":") for i in range(len(headers))
    ) + " |"
    body_lines = [
        "| "
        + " | ".join(
            r[i].ljust(widths[i]) if i == 0 else r[i].rjust(widths[i]) for i in range(len(headers))
        )
        + " |"
        for r in formatted_rows
    ]
    return "\n".join([header_line, sep_line, *body_lines])


def _load_samples_for_eval(eval_path: Path, eval_record: dict[str, Any], override: str | None) -> dict[str, list[float]] | None:
    if override:
        p = Path(override)
    else:
        sp = eval_record.get("samples_path")
        if sp and Path(sp).exists():
            p = Path(sp)
        else:
            candidate = eval_path.with_name(f"{eval_path.stem}_samples.json")
            p = candidate if candidate.exists() else None
    if p is None or not p.exists():
        return None
    payload = json.loads(p.read_text())
    return payload["samples"] if "samples" in payload else payload


def compare_pair(
    path_a: Path,
    path_b: Path,
    samples_a_override: str | None = None,
    samples_b_override: str | None = None,
    num_resamples: int = 10_000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run paired bootstrap comparison between two saved eval JSON runs (A minus B)."""
    rec_a = json.loads(path_a.read_text())
    rec_b = json.loads(path_b.read_text())
    name_a = str(rec_a.get("run_name") or path_a.stem)
    name_b = str(rec_b.get("run_name") or path_b.stem)

    out: dict[str, Any] = {"run_a": name_a, "run_b": name_b, "lm_eval": None, "perplexity_nll": {}}

    # 1. Paired lm-eval bootstrap
    samples_a = _load_samples_for_eval(path_a, rec_a, samples_a_override)
    samples_b = _load_samples_for_eval(path_b, rec_b, samples_b_override)
    if samples_a is not None and samples_b is not None:
        out["lm_eval"] = paired_macro_bootstrap_diff_ci(
            samples_a,
            samples_b,
            num_resamples=num_resamples,
            seed=seed,
        )

    # 2. Paired chunk-NLL bootstrap on perplexity datasets (if both have chunk_nlls of equal length)
    ppl_a = rec_a.get("perplexity") or {}
    ppl_b = rec_b.get("perplexity") or {}
    for ds_key in ("fineweb_edu", "wikitext2"):
        sub_a = ppl_a.get(ds_key)
        sub_b = ppl_b.get(ds_key)
        if (
            isinstance(sub_a, dict)
            and isinstance(sub_b, dict)
            and sub_a.get("chunk_nlls")
            and sub_b.get("chunk_nlls")
            and len(sub_a["chunk_nlls"]) == len(sub_b["chunk_nlls"])
        ):
            out["perplexity_nll"][ds_key] = paired_bootstrap_diff_ci(
                sub_a["chunk_nlls"],
                sub_b["chunk_nlls"],
                num_resamples=num_resamples,
                seed=seed,
            )

    return out


def format_pair_report(cmp: dict[str, Any]) -> str:
    """Format paired bootstrap comparison report as readable Markdown."""
    lines = [f"### Paired Bootstrap Comparison: `{cmp['run_a']}` minus `{cmp['run_b']}`", ""]
    lm = cmp.get("lm_eval")
    if lm is not None:
        lines.append("| Task | A (%) | B (%) | Diff (pp) | 95% CI (pp) | p-value | Sig? |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | :---: |")
        for task, st in lm["tasks"].items():
            sig = "**yes**" if st["p_value"] < 0.05 else "no"
            lines.append(
                f"| {task} | {st['mean_a'] * 100:.2f} | {st['mean_b'] * 100:.2f} | "
                f"{st['mean_diff'] * 100:+.2f} | "
                f"[{st['ci_low'] * 100:+.2f}, {st['ci_high'] * 100:+.2f}] | "
                f"{st['p_value']:.4f} | {sig} |"
            )
        m = lm["macro"]
        sig = "**yes**" if m["p_value"] < 0.05 else "no"
        lines.append(
            f"| **Macro ({m['n_tasks']} tasks)** | **{m['mean_a'] * 100:.2f}** | **{m['mean_b'] * 100:.2f}** | "
            f"**{m['mean_diff'] * 100:+.2f}** | "
            f"**[{m['ci_low'] * 100:+.2f}, {m['ci_high'] * 100:+.2f}]** | "
            f"**{m['p_value']:.4f}** | {sig} |"
        )
        lines.append("")

    ppl_cmp = cmp.get("perplexity_nll") or {}
    if ppl_cmp:
        lines.append("| Dataset (Chunk NLL, lower is better) | A NLL | B NLL | Diff (A - B) | 95% CI | p-value |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: |")
        for ds_key, st in ppl_cmp.items():
            lines.append(
                f"| {ds_key} | {st['mean_a']:.5f} | {st['mean_b']:.5f} | "
                f"{st['mean_diff']:+.5f} | [{st['ci_low']:+.5f}, {st['ci_high']:+.5f}] | {st['p_value']:.4f} |"
            )
        lines.append("")

    if lm is None and not ppl_cmp:
        lines.append("_No companion per-item samples or aligned perplexity chunk NLLs found to compare._")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare saved eval JSON runs and compute paired bootstrap tests.")
    parser.add_argument("eval_jsons", nargs="+", help="Eval JSON files to tabulate.")
    parser.add_argument("--format", choices=["markdown", "latex"], default="markdown")
    parser.add_argument("--show-task-ci", action="store_true", help="Include ±95%% CI on individual task columns.")
    parser.add_argument("--pair", nargs=2, metavar=("EVAL_A", "EVAL_B"), default=None, help="Two eval JSONs for paired bootstrap (A - B).")
    parser.add_argument("--samples-a", type=str, default=None, help="Optional override path for A's per-item samples JSON.")
    parser.add_argument("--samples-b", type=str, default=None, help="Optional override path for B's per-item samples JSON.")
    parser.add_argument("--num-bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-pair-json", type=str, default=None, help="Optional path to save paired comparison JSON.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    records = [(Path(p), json.loads(Path(p).read_text())) for p in args.eval_jsons]
    print(format_results_table(records, fmt=args.format, show_task_ci=args.show_task_ci))

    if args.pair is not None:
        print()
        cmp = compare_pair(
            Path(args.pair[0]),
            Path(args.pair[1]),
            samples_a_override=args.samples_a,
            samples_b_override=args.samples_b,
            num_resamples=args.num_bootstrap,
            seed=args.seed,
        )
        print(format_pair_report(cmp))
        if args.save_pair_json:
            out_p = Path(args.save_pair_json)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(json.dumps(cmp, indent=2))
            print(f"[compare_runs] Saved paired comparison JSON to '{out_p}'.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
