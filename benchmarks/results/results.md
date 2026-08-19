# Bench results

No real-GPU benchmark run is committed here. The offline smoke
(`python -m src.bench.offline_smoke`) produces numbers from mock servers
with simulated compute; those measure the harness plumbing, not an engine
comparison, so they are not written into this directory as a "result".
The prefix-cache hit-rate portion of the smoke IS a real simulation of the
radix-vs-block-hash mechanism (cold 0.0 climbing to a hot ~0.998 for the
SGLang radix profile, ~0.986 for the vLLM block-hash profile).

To produce real numbers you need to:

1. Bring up an SGLang server and a vLLM server on real GPUs.
2. Point `configs/workload.yaml` at those endpoints.
3. Run `python -m src.bench.run_bench --config configs/workload.yaml`
   to write per-request CSVs into this directory.
4. Run `python -m src.bench.report_gen --run-id <your-run-id>` to
   summarize them.

Cache-health snapshots via `src/bench/prefix_cache_analysis.py` now read
the colon-form metric names (`sglang:cache_hit_rate`, etc.) that both the
mock server and recent SGLang builds emit, so they return live values
against either.
