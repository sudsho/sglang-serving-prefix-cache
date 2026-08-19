"""A tiny mock of the SGLang serving HTTP API, for CPU-only offline smokes.

The real thing needs a GPU and a 14B model. This stub speaks just enough of
the wire protocol that the client, the bench harness, the prefix-cache
analysis, and the structured-output demo all run end to end on a laptop with
no model download and no GPU.

What it implements:

  POST /v1/chat/completions   OpenAI-compatible. Streams SSE token deltas when
                              `stream: true`, returns a single JSON body
                              otherwise. Honors `response_format` of type
                              `json_schema` by emitting a schema-shaped JSON
                              object (this is the stand-in for xgrammar-
                              constrained decoding).
  POST /generate              SGLang's native endpoint. Returns canned text plus
                              a `meta_info` block carrying `cached_tokens` (the
                              fake prefix-cache-hit stat).
  GET  /get_server_info       Version-ish server info incl. max_total_num_tokens.
  GET  /metrics               Prometheus exposition with the colon-form metric
                              names that recent SGLang builds actually emit
                              (e.g. `sglang:cache_hit_rate`).
  GET  /health                Liveness probe.

The prefix cache is genuinely simulated, not a hardcoded number. A radix trie
of whitespace "tokens" is walked on every request; the matched prefix length is
the cache hit, the unmatched suffix is the (simulated) prefill cost. Because the
RAG workload prepends the same long preamble to every request, the hit rate
climbs from 0 on a cold cache toward a high steady state as the shared prefix
gets cached. A `vllm`-flavored profile approximates block-level (16-token)
hashing instead of token-level radix matching, and carries a slightly higher
per-token prefill cost, so the two backends diverge the way the README narrates.

None of the numbers are a benchmark. This is plumbing so the harness can be
exercised offline. Real throughput needs a GPU and the real servers.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

MAX_TOTAL_NUM_TOKENS = 900_000
BLOCK_SIZE = 16  # vLLM-style block hashing granularity


def _approx_tokens(text: str) -> list[str]:
    """Whitespace split as a stand-in for a real tokenizer. Good enough to make
    the shared-prefix / divergent-suffix structure observable."""
    return text.split()


class PrefixCacheSim:
    """Radix-trie prefix cache simulation, shared across all requests to one
    server instance. Thread safe."""

    def __init__(self, profile: str = "sglang") -> None:
        self.profile = profile
        self._root: dict = {}
        self._lock = threading.Lock()
        # cumulative counters that drive the exported metrics
        self.cum_prompt_tokens = 0
        self.cum_cached_tokens = 0
        self.total_requests = 0
        self.running_reqs = 0
        self.used_tokens = 0
        self.tree_nodes = 0

    def admit(self, tokens: list[str]) -> tuple[int, int]:
        """Walk the trie, return (matched_prefix_len, total_len) and insert the
        sequence so later requests that share this prefix hit the cache."""
        with self._lock:
            matched = 0
            node = self._root
            for tok in tokens:
                nxt = node.get(tok)
                if nxt is None:
                    break
                matched += 1
                node = nxt
            # insert the (possibly new) suffix
            node = self._root
            for tok in tokens:
                child = node.get(tok)
                if child is None:
                    child = {}
                    node[tok] = child
                    self.tree_nodes += 1
                node = child

            if self.profile == "vllm":
                # block-level hashing only credits whole 16-token blocks
                cached = (matched // BLOCK_SIZE) * BLOCK_SIZE
            else:
                cached = matched

            total = len(tokens)
            self.cum_prompt_tokens += total
            self.cum_cached_tokens += cached
            self.total_requests += 1
            self.used_tokens = min(MAX_TOTAL_NUM_TOKENS, self.used_tokens + (total - cached))
            return cached, total

    def hit_rate(self) -> float:
        with self._lock:
            if self.cum_prompt_tokens == 0:
                return 0.0
            return self.cum_cached_tokens / self.cum_prompt_tokens

    def enter(self) -> None:
        with self._lock:
            self.running_reqs += 1

    def leave(self) -> None:
        with self._lock:
            self.running_reqs = max(0, self.running_reqs - 1)

    def metrics_text(self) -> str:
        with self._lock:
            hr = self.cum_cached_tokens / self.cum_prompt_tokens if self.cum_prompt_tokens else 0.0
            lines = [
                "# HELP sglang:cache_hit_rate radix prefix cache hit rate",
                "# TYPE sglang:cache_hit_rate gauge",
                f"sglang:cache_hit_rate {hr:.6f}",
                "# HELP sglang:num_used_tokens KV cache tokens in use",
                "# TYPE sglang:num_used_tokens gauge",
                f"sglang:num_used_tokens {self.used_tokens}",
                "# HELP sglang:num_running_reqs requests currently decoding",
                "# TYPE sglang:num_running_reqs gauge",
                f"sglang:num_running_reqs {self.running_reqs}",
                "# HELP sglang:num_queue_reqs requests waiting to be scheduled",
                "# TYPE sglang:num_queue_reqs gauge",
                "sglang:num_queue_reqs 0",
                "# HELP sglang:tree_cache_size radix tree node count",
                "# TYPE sglang:tree_cache_size gauge",
                f"sglang:tree_cache_size {self.tree_nodes}",
            ]
            return "\n".join(lines) + "\n"


def _canned_answer(messages: list[dict]) -> str:
    """Produce a short deterministic answer grounded in the last user turn, so
    the streamed text is non-trivial without needing a model."""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = m.get("content", "")
            break
    first_doc = ""
    if "DOCUMENTS:" in last_user:
        after = last_user.split("DOCUMENTS:", 1)[1].strip()
        # first document block after its "[idx] title" header line
        parts = after.split("\n", 1)
        first_doc = parts[1].strip() if len(parts) > 1 else after
        first_doc = first_doc.split("\n")[0].strip()
    if not first_doc:
        return "I don't know"
    return f"{first_doc} [1]"


def _schema_shaped_json(schema: dict, ticket: str) -> str:
    """Emit a JSON object that satisfies `schema` (the xgrammar stand-in).

    We only handle the small flat object the structured demo uses, driven by
    the property names and any enum hints in the field descriptions.
    """
    props = schema.get("properties", {})
    out: dict = {}
    for name, spec in props.items():
        typ = spec.get("type")
        desc = spec.get("description", "")
        if typ == "boolean":
            out[name] = True
        elif typ == "integer":
            out[name] = 0
        elif typ == "number":
            out[name] = 0.0
        else:  # string
            if "one of:" in desc:
                choices = desc.split("one of:", 1)[1]
                first = choices.replace(",", " ").split()
                out[name] = first[0] if first else "unknown"
            elif name == "summary":
                s = " ".join(ticket.split())[:180]
                out[name] = s if len(s) >= 8 else (s + " ticket triage")[:180]
            else:
                out[name] = "unknown"
    return json.dumps(out)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # silence the default per-request stderr logging so the smoke output stays clean
    def log_message(self, *args) -> None:  # noqa: D401
        return

    @property
    def sim(self) -> PrefixCacheSim:
        return self.server.sim  # type: ignore[attr-defined]

    def _read_body(self) -> dict:
        length = int(self.headers.get("content-length", 0))
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return {}
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return {}

    def _send_json(self, obj: dict, status: int = 200) -> None:
        body = json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.startswith("/health"):
            self._send_json({"status": "ok"})
        elif self.path.startswith("/get_server_info"):
            self._send_json(
                {
                    "model_path": "mock/Qwen2.5-14B-Instruct",
                    "max_total_num_tokens": MAX_TOTAL_NUM_TOKENS,
                    "attention_backend": "mock-radix",
                    "profile": self.sim.profile,
                    "version": "mock-0.4.x",
                }
            )
        elif self.path.startswith("/metrics"):
            body = self.sim.metrics_text().encode()
            self.send_response(200)
            self.send_header("content-type", "text/plain; version=0.0.4")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:  # noqa: N802
        if self.path.startswith("/v1/chat/completions"):
            self._chat_completions()
        elif self.path.startswith("/generate"):
            self._generate()
        else:
            self._send_json({"error": "not found"}, status=404)

    # -- endpoints ---------------------------------------------------------

    def _simulate_prefill(self, messages: list[dict]) -> tuple[int, int]:
        prompt_text = "\n".join(m.get("content", "") for m in messages)
        toks = _approx_tokens(prompt_text)
        cached, total = self.sim.admit(toks)
        prefill = total - cached
        # simulated compute: cached prefix is ~free, only the suffix is prefilled.
        per_tok = 9e-6 if self.sim.profile == "vllm" else 6e-6
        time.sleep(prefill * per_tok)
        return cached, total

    def _chat_completions(self) -> None:
        body = self._read_body()
        messages = body.get("messages", [])
        stream = bool(body.get("stream", False))
        response_format = body.get("response_format")
        self.sim.enter()
        try:
            cached, total = self._simulate_prefill(messages)

            if response_format and response_format.get("type") == "json_schema":
                schema = response_format["json_schema"]["schema"]
                ticket = messages[-1].get("content", "") if messages else ""
                text = _schema_shaped_json(schema, ticket)
            else:
                text = _canned_answer(messages)

            completion_tokens = max(1, len(_approx_tokens(text)))
            usage = {
                "prompt_tokens": total,
                "completion_tokens": completion_tokens,
                "total_tokens": total + completion_tokens,
                "prompt_tokens_details": {"cached_tokens": cached},
            }

            if stream:
                self._stream_chat(text, usage)
            else:
                self._send_json(
                    {
                        "id": "chatcmpl-mock",
                        "object": "chat.completion",
                        "model": body.get("model", "mock"),
                        "choices": [
                            {
                                "index": 0,
                                "message": {"role": "assistant", "content": text},
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": usage,
                    }
                )
        finally:
            self.sim.leave()

    def _stream_chat(self, text: str, usage: dict) -> None:
        self.send_response(200)
        self.send_header("content-type", "text/event-stream")
        self.send_header("cache-control", "no-cache")
        self.send_header("connection", "close")
        self.end_headers()

        def _sse(obj: dict) -> None:
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        # stream word-sized deltas so the client can measure a real TTFT
        words = text.split(" ")
        for i, w in enumerate(words):
            piece = w if i == 0 else " " + w
            _sse({"choices": [{"index": 0, "delta": {"content": piece}}]})
        # final usage-only chunk, then the OpenAI sentinel
        _sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage})
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _generate(self) -> None:
        """SGLang native /generate. Accepts {"text": ...} or {"input_ids": ...}
        and returns canned output text with a meta_info prefix-cache stat."""
        body = self._read_body()
        prompt = body.get("text", "")
        if isinstance(prompt, list):
            prompt = "\n".join(str(p) for p in prompt)
        self.sim.enter()
        try:
            toks = _approx_tokens(prompt)
            cached, total = self.sim.admit(toks)
            per_tok = 6e-6
            time.sleep((total - cached) * per_tok)
            out_text = "mock completion for the given prompt"
            completion_tokens = len(_approx_tokens(out_text))
            self._send_json(
                {
                    "text": out_text,
                    "meta_info": {
                        "prompt_tokens": total,
                        "completion_tokens": completion_tokens,
                        "cached_tokens": cached,
                        "finish_reason": {"type": "stop"},
                    },
                }
            )
        finally:
            self.sim.leave()


class MockServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, host: str, port: int, profile: str) -> None:
        super().__init__((host, port), _Handler)
        self.sim = PrefixCacheSim(profile=profile)


def start_server(profile: str = "sglang", host: str = "127.0.0.1", port: int = 0):
    """Start a mock server on a background thread. `port=0` picks a free port.

    Returns (server, thread, base_url). Call server.shutdown() to stop.
    """
    server = MockServer(host, port, profile)
    thread = threading.Thread(target=server.serve_forever, name=f"mock-{profile}", daemon=True)
    thread.start()
    base_url = f"http://{host}:{server.server_address[1]}"
    return server, thread, base_url


def main() -> None:
    p = argparse.ArgumentParser(description="Mock SGLang / vLLM serving stub (CPU, no GPU).")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--profile", choices=["sglang", "vllm"], default="sglang")
    args = p.parse_args()
    server = MockServer(args.host, args.port, args.profile)
    print(
        f"mock {args.profile} server on http://{args.host}:{args.port} "
        f"(endpoints: /v1/chat/completions, /generate, /metrics, /get_server_info)",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
