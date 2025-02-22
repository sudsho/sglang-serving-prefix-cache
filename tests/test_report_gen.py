"""Report generator unit tests."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from src.bench.report_gen import (
    _summarize_engine,
    build_report,
    percentile,
)


def test_percentile_edges():
    xs = [1, 2, 3, 4, 5]
    assert percentile(xs, 0) == 1
    assert percentile(xs, 1) == 5
    # linear interpolation between p50 = index 2 -> 3
    assert percentile(xs, 0.5) == pytest.approx(3.0)
    # generator should work
    assert percentile((float(i) for i in xs), 0.5) == pytest.approx(3.0)


def test_percentile_empty():
    assert percentile([], 0.5) == 0.0


def test_percentile_single():
    assert percentile([7.5], 0.99) == 7.5


def test_summarize_engine_produces_expected_keys():
    rows = [
        {"engine": "sglang", "id": "q1", "ok": "1", "ttft_ms": "80", "total_ms": "4000",
         "prompt_tokens": "3800", "completion_tokens": "200", "error": ""},
        {"engine": "sglang", "id": "q2", "ok": "1", "ttft_ms": "90", "total_ms": "4200",
         "prompt_tokens": "3800", "completion_tokens": "210", "error": ""},
        {"engine": "sglang", "id": "q3", "ok": "0", "ttft_ms": "0", "total_ms": "1200",
         "prompt_tokens": "0", "completion_tokens": "0", "error": "boom"},
    ]
    s = _summarize_engine(rows, wall_sec=10.0)
    assert s["engine"] == "sglang"
    assert s["n_ok"] == 2
    assert s["n_total"] == 3
    assert s["throughput_rps"] == 0.20
    assert s["ttft_ms_p50"] == 85.0
    # TPOT ~= (total - ttft) / (comp - 1)
    assert s["tpot_ms_mean"] > 0


def test_build_report_writes_markdown_and_csv(tmp_path: Path):
    summaries = [
        {"engine": "sglang", "n_ok": 100, "throughput_rps": 40.0,
         "aggregate_toks_per_sec": 9000.0, "ttft_ms_p50": 80, "ttft_ms_p95": 130,
         "ttft_ms_p99": 220, "total_ms_p50": 4100, "total_ms_p99": 5100,
         "tpot_ms_mean": 18.4},
        {"engine": "vllm", "n_ok": 30, "throughput_rps": 12.0,
         "aggregate_toks_per_sec": 2700.0, "ttft_ms_p50": 210, "ttft_ms_p95": 600,
         "ttft_ms_p99": 900, "total_ms_p50": 4800, "total_ms_p99": 7800,
         "tpot_ms_mean": 21.1},
    ]
    md, csv_path = build_report(summaries, tmp_path, "run42")
    assert md.exists() and csv_path.exists()
    md_text = md.read_text(encoding="utf-8")
    assert "run42" in md_text
    assert "sglang" in md_text and "vllm" in md_text
    assert "3.33x" in md_text  # 40/12 rounded to two decimals
    # csv round-trip
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert rows[0]["engine"] == "sglang"
