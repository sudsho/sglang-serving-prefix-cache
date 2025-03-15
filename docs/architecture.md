# Architecture

## The workload

Every incoming request is shaped like this:

```
[ system prompt ]
[ few-shot turn 1: user + assistant ]
[ few-shot turn 2: user + assistant ]
...
[ few-shot turn 8: user + assistant ]
[ user turn: query + retrieved docs ]
```

The system prompt and the few-shot turns are byte-identical across
users. Only the last (per-request) user turn varies. That is a textbook
shared-preamble workload, and it is where prefix caching is worth the
most.

The actual token counts depend on your tokenizer; the exact preamble
shipped in `src/preamble/system_prompt.txt` and
`src/preamble/few_shot.jsonl` is a small illustrative sample, not a
production-scale prompt.

## Radix tree, at a glance

SGLang keeps a tree in host memory where each node holds:

- a slice of token ids
- the KV blocks that correspond to those tokens
- a refcount + LRU timestamp
- pointers to child nodes (branching on the next token id)

When a new request arrives, the scheduler walks the tree from the root,
matching as many tokens of the request's prompt as it can. The matched
prefix reuses its existing KV cache. Only the unmatched suffix is
prefilled.

```
                (root)
                  |
          [ system prompt ]
                  |
        [ fewshot 1..8 ]
             /       |       \
     [query A]  [query B]  [query C]
```

For the workload above:

- request A arrives first: prefill (system + few-shots + A)
- request B arrives right after: matches (system + few-shots),
  prefills only its query
- request C: same as B

Once the tree is warm, per-request prefill cost drops from the full
prompt to just the divergent per-user suffix.

## vLLM comparison

vLLM 0.7 also has prefix caching. It uses block-level hashing (16-token
blocks by default): each 16-token span of the prompt gets hashed, and if
the hash matches an existing KV block that block is reused.

- **strength**: cheaper lookups, no tree walk
- **weakness**: block boundaries are fixed. A one-token shift in the
  prompt misses every block after the shift. And the hash table is
  eviction-blind to which blocks are refcounted by live generations,
  so under high concurrency the cache fragments.

For a shared-preamble workload where every request starts at token 0 of
the same system prompt, both algorithms will hit. Which one wins at a
given concurrency and prompt-mix is an empirical question - this repo
does not answer it (see `benchmarks/results/results.md`).

## System diagram

```
+----------------+           +--------------+
|  RAG clients   |           |   SGLang     |
|  (async httpx) +---------->|   :30000     |
+----------------+           +---+----------+
                                 |
                                 v
                        +-----------------+
                        |  Radix tree     |
                        |  + KV cache     |
                        +-----------------+
                                 ^
+----------------+               |
|  vLLM baseline |               |
|  :30001        |<--- same load, different engine
+----------------+
        |
        v
+-------------------+       +-----------+
|   Prometheus      +------>|  Grafana  |
|   :9090           |       |  :3000    |
+-------------------+       +-----------+
```

## Where each file fits

- `src/client/rag_client.py` builds the message list in an order that
  maximizes cache hits (fixed system + fewshots first, per-request query
  last) and streams the response to measure TTFT.
- `src/bench/run_bench.py` fans out N async workers per engine, runs
  warmup + measurement windows, dumps per-request CSVs and a summary
  JSON, then invokes report_gen to produce the human-facing tables.
- `src/bench/prefix_cache_analysis.py` polls SGLang's `/get_server_info`
  and `/metrics`. Note: the metric names currently hardcoded in
  `PROM_KEYS` do not match the colon-separated names real SGLang builds
  emit, so this module returns zeros against a live server until you
  fix the names. See the caveats section in the top-level README.
- `src/bench/report_gen.py` reads the per-request CSVs (or the summary
  JSON if present) and produces a markdown + CSV report with p50/p99
  TTFT, TPOT, throughput, and the SGLang vs vLLM ratio.

See `benchmark_methodology.md` for the intended harness knobs, and
`k8s_deploy.md` for the deploy walk-through.
