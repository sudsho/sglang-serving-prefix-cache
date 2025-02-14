"""Report generator: turns the per-request CSVs from run_bench into a
markdown table + a machine-readable CSV summary.

Also provides `percentile` used by run_bench and by the tests.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Iterable


def percentile(values, q: float) -> float:
    """Linear-interpolation percentile, no numpy dep. `q` in [0, 1].

    Accepts any iterable (list, tuple, generator). Previously required a
    list, which meant callers that passed a generator saw a zero from the
    empty-check falling through to the sort step.
    """
    ordered = sorted(values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return float(ordered[0])
    if q <= 0:
        return float(ordered[0])
    if q >= 1:
        return float(ordered[-1])
    pos = q * (len(ordered) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    frac = pos - lo
    return float(ordered[lo]) * (1 - frac) + float(ordered[hi]) * frac


def _read_csv(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            rows.append(row)
    return rows


def _summarize_engine(rows: list[dict], wall_sec: float | None = None) -> dict:
    ok = [r for r in rows if int(r["ok"])]
    ttft = sorted(float(r["ttft_ms"]) for r in ok)
    total = sorted(float(r["total_ms"]) for r in ok)
    completion = [int(r["completion_tokens"]) for r in ok]
    tpots = []
    for r in ok:
        c = int(r["completion_tokens"])
        if c > 1:
            tpots.append((float(r["total_ms"]) - float(r["ttft_ms"])) / (c - 1))
    n = len(ok)
    # if the caller did not provide the measurement wall, estimate from
    # elapsed range of total_ms. This is only a fallback; the harness
    # writes the real wall to the summary json.
    if wall_sec is None:
        wall_sec = max(t / 1000.0 for t in total) if total else 1.0
    return {
        "engine": rows[0]["engine"] if rows else "?",
        "n_ok": n,
        "n_total": len(rows),
        "throughput_rps": round(n / max(1e-9, wall_sec), 2),
        "aggregate_toks_per_sec": round(sum(completion) / max(1e-9, wall_sec), 1),
        "ttft_ms_p50": round(percentile(ttft, 0.50), 1),
        "ttft_ms_p95": round(percentile(ttft, 0.95), 1),
        "ttft_ms_p99": round(percentile(ttft, 0.99), 1),
        "total_ms_p50": round(percentile(total, 0.50), 1),
        "total_ms_p99": round(percentile(total, 0.99), 1),
        "tpot_ms_mean": round(sum(tpots) / max(1, len(tpots)), 2) if tpots else 0.0,
    }


def build_report(summaries: list[dict], out_dir: Path, run_id: str) -> tuple[Path, Path]:
    md_path = out_dir / f"{run_id}-report.md"
    csv_path = out_dir / f"{run_id}-report.csv"
    _write_markdown(md_path, summaries, run_id)
    _write_summary_csv(csv_path, summaries)
    return md_path, csv_path


def _write_markdown(path: Path, summaries: list[dict], run_id: str) -> None:
    lines: list[str] = []
    lines.append(f"# Bench report: {run_id}\n")
    lines.append("| metric | " + " | ".join(s["engine"] for s in summaries) + " |")
    lines.append("|---" * (len(summaries) + 1) + "|")
    metrics = [
        ("n_ok", "successful requests"),
        ("throughput_rps", "throughput (req/s)"),
        ("aggregate_toks_per_sec", "aggregate tokens/s"),
        ("ttft_ms_p50", "TTFT p50 (ms)"),
        ("ttft_ms_p95", "TTFT p95 (ms)"),
        ("ttft_ms_p99", "TTFT p99 (ms)"),
        ("total_ms_p50", "end-to-end p50 (ms)"),
        ("total_ms_p99", "end-to-end p99 (ms)"),
        ("tpot_ms_mean", "TPOT mean (ms)"),
    ]
    for key, label in metrics:
        row = f"| {label} | " + " | ".join(str(s.get(key, "")) for s in summaries) + " |"
        lines.append(row)
    if len(summaries) == 2:
        a, b = summaries
        ratio = a["throughput_rps"] / max(1e-9, b["throughput_rps"])
        lines.append("")
        lines.append(f"Throughput ratio {a['engine']} / {b['engine']}: **{ratio:.2f}x**")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_summary_csv(path: Path, summaries: list[dict]) -> None:
    if not summaries:
        return
    fieldnames = list(summaries[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for s in summaries:
            w.writerow(s)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", type=Path, default=Path("benchmarks/results"))
    p.add_argument(
        "--wall-sec",
        type=float,
        default=None,
        help="measurement wall time (from harness summary). If omitted, estimate.",
    )
    args = p.parse_args()

    summary_json = args.out_dir / f"{args.run_id}-summary.json"
    if summary_json.exists():
        summaries = json.loads(summary_json.read_text(encoding="utf-8"))
    else:
        summaries = []
        for csv_path in sorted(args.out_dir.glob(f"{args.run_id}-*.csv")):
            if csv_path.name.endswith("-report.csv"):
                continue
            rows = _read_csv(csv_path)
            summaries.append(_summarize_engine(rows, args.wall_sec))
    md_path, csv_path = build_report(summaries, args.out_dir, args.run_id)
    print(f"wrote {md_path}")
    print(f"wrote {csv_path}")


if __name__ == "__main__":
    main()
