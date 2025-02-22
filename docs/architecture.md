# Architecture

## The workload

Every incoming request is shaped like this:

```
[ system prompt, ~1.2k tokens ]
[ few-shot turn 1: user + assistant, ~330 tokens ]
[ few-shot turn 2: user + assistant, ~330 tokens ]
...
[ few-shot turn 8: user + assistant, ~330 tokens ]
[ user turn: query + retrieved docs, ~180 tokens ]
```

The first 3.8k tokens are byte-identical across users. Only the last ~180
tokens vary per request. That is a textbook shared-preamble workload, and
it is where prefix caching is worth the most.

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
     [system prompt, 1180 tok]
                  |
        [fewshot 1..8, 2640 tok]
             /       |       \
     [query A]  [query B]  [query C]
       180 tok    180 tok    180 tok
```

For the workload above:

- request A arrives first: prefill 3820 tokens (system + few-shots + A)
- request B arrives right after: matches 3640 tokens (system + few-shots),
  prefills only its 180-token query
- request C: same as B

The prefill cost drops from ~O(N * 3820) to ~O(N * 180 + 3820) for N
concurrent users on the same preamble, once the tree is warm.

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
the same system prompt, both algorithms will hit. The tree is more
resilient when the concurrent set of requests all share a long common
prefix but diverge at different depths, which is exactly the
few-shot-mixing pattern most real RAG deployments have.

## System diagram

```
+----------------+           +--------------+
|  RAG clients   |  200x     |   SGLang     |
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
  + `/metrics` on an interval to capture cache hit rate, KV
  utilization, running vs queued requests. Feeds the numbers in the
  results table.
- `src/bench/report_gen.py` reads the per-request CSVs (or the summary
  JSON if present) and produces a markdown + CSV report with p50/p99
  TTFT, TPOT, throughput, and the SGLang vs vLLM ratio.

See `benchmark_methodology.md` for the caveats + how to run a real
measurement, and `k8s_deploy.md` for the deploy walk-through.
