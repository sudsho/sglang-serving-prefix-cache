# Bench results

No benchmark run in this checkout produced credible numbers. The
previously committed `results.md` table and the paired
`baseline-feb2025-sglang.csv` / `baseline-feb2025-vllm.csv` were removed
because they were internally inconsistent with the shipped closed-loop
harness (see `src/bench/run_bench.py`) and could not have been produced
by any code path in this repo.

To produce real numbers you need to:

1. Bring up an SGLang server and a vLLM server on real GPUs.
2. Point `configs/workload.yaml` at those endpoints.
3. Run `python -m src.bench.run_bench --config configs/workload.yaml`
   to write per-request CSVs into this directory.
4. Run `python -m src.bench.report_gen --run-id <your-run-id>` to
   summarize them.

Cache-health snapshots via `src/bench/prefix_cache_analysis.py` require
the metric-name fixes noted in the top-level README before they will
return anything other than zeros.
