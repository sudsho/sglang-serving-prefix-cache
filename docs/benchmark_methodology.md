# Benchmark methodology

This document describes the intended shape of a benchmark run against
the harness in `src/bench/run_bench.py`. No end-to-end run in this
checkout produced credible numbers; see
`benchmarks/results/results.md` for the honest state.

## Intended hardware and software

- 1 x NVIDIA H100 80GB PCIe (single card, no NVLink pair)
- SGLang served via the `lmsysorg/sglang:v0.4.1-cu121` image
- vLLM served via the `vllm/vllm-openai:v0.7.0` image
- Client and both servers on the same host to keep the network out
  of the picture

## Model

`Qwen/Qwen2.5-14B-Instruct` at BF16. Both engines default their KV
cache dtype to auto (BF16 for this model).

## Workload

- Concurrency configurable via `configs/workload.yaml` (`concurrency`)
- Warmup + measurement windows configurable in the same file
- Every request shares a system prompt and a set of few-shot turns
  from `src/preamble/`
- User query varies per request, drawn from `src/queries/rag_queries.jsonl`

## What is measured

Per request the harness records:

- `ttft_ms`: milliseconds from request send to the first streamed
  content token
- `total_ms`: milliseconds from send to `[DONE]`
- `prompt_tokens`, `completion_tokens`: from the server's `usage`
  block. Note: OpenAI-compatible SSE streams only emit `usage` when the
  client passes `stream_options: {include_usage: true}`.
  `VllmClient` sends that flag; `RagClient.ask` (the SGLang path) does
  not. Until this is unified, token accounting is NOT apples-to-apples
  between the two engines.

At summary time:

- **throughput_rps** = successful requests / measurement wall
- **aggregate tokens per sec** = sum(completion_tokens) / wall
- **TTFT p50/p95/p99** = percentiles over per-request ttft_ms
- **TPOT mean** = mean of `(total - ttft) / (completion_tokens - 1)`
  across ok requests with `completion_tokens > 1`

Note: `_summarize_engine` currently estimates the wall for each engine
independently as `max(total_ms)/1000` in the fallback path. That means
a "throughput ratio" printed from those per-engine walls collapses to
the ratio of each engine's slowest single request, not a real
throughput comparison. Fix this before quoting any ratio.

Prefix cache stats come from `prefix_cache_analysis.py`, but that
module's `PROM_KEYS` list does not match the metric names SGLang
actually emits (colons, not underscores). Fix the names before relying
on the output.

## Caveats

- **Warmup matters.** Both engines are cold at t=0. The first 30 to 60 s
  is dominated by model load + first-hit prefill for the shared preamble.
- **Concurrency saturation is scheduler-dependent.** It moves with
  `mem-fraction-static` on SGLang and `gpu-memory-utilization` on vLLM.
- **Cache is warm by design.** A benchmark that picks a shared-preamble
  workload deliberately picks the case where prefix caching helps most.
- **Streaming affects TTFT numbers.** If you switch to non-streaming,
  the reported TTFT becomes the same as the total.

## Running the bench

```bash
# 1. start both servers (skip if you already have them)
docker compose up -d sglang vllm prom grafana

# 2. wait until both are ready
curl -f http://localhost:30000/health
curl -f http://localhost:30001/health

# 3. drive load
python -m src.bench.run_bench --config configs/workload.yaml

# 4. produce the report
python -m src.bench.report_gen --run-id <your-run-id>
```
