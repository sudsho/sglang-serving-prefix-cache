"""Async RAG client that hits an OpenAI-compatible endpoint (SGLang or vLLM).

The point of this client is to keep the same shared preamble across every user
query so the server's prefix cache has something to hit. If you rotate the
system prompt per request you defeat the purpose of the benchmark.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


PREAMBLE_DIR = Path(__file__).resolve().parents[1] / "preamble"


@dataclass
class RagRequest:
    """One user turn plus its retrieved documents."""

    id: str
    question: str
    docs: list[dict[str, Any]]


@dataclass
class RagResult:
    id: str
    ok: bool
    ttft_ms: float
    total_ms: float
    prompt_tokens: int
    completion_tokens: int
    text: str
    error: str | None = None
    raw_meta: dict[str, Any] = field(default_factory=dict)


def load_preamble() -> tuple[str, list[dict[str, Any]]]:
    """Read the shared system prompt and few-shot examples once."""
    sys_prompt = (PREAMBLE_DIR / "system_prompt.txt").read_text(encoding="utf-8")
    few_shots: list[dict[str, Any]] = []
    with (PREAMBLE_DIR / "few_shot.jsonl").open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                few_shots.append(json.loads(line))
    return sys_prompt, few_shots


def build_messages(
    sys_prompt: str,
    few_shots: list[dict[str, Any]],
    req: RagRequest,
) -> list[dict[str, str]]:
    """Assemble the chat-completions message list.

    The message ordering is deliberate: system prompt first (largest static
    prefix), then all few-shot turns in a fixed order, then the user turn.
    Anything that varies per request must sit at the end so the server's
    prefix cache can match everything before it.
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": sys_prompt}]
    for fs in few_shots:
        docs_block = _render_docs(fs["documents"])
        user_content = f"QUESTION: {fs['question']}\n\nDOCUMENTS:\n{docs_block}"
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": fs["answer"]})
    docs_block = _render_docs(req.docs)
    messages.append(
        {"role": "user", "content": f"QUESTION: {req.question}\n\nDOCUMENTS:\n{docs_block}"}
    )
    return messages


def _render_docs(docs: list[dict[str, Any]]) -> str:
    lines = []
    for d in docs:
        idx = d.get("idx", d.get("id", "?"))
        title = d.get("title", "")
        text = d.get("text", "")
        lines.append(f"[{idx}] {title}\n{text}")
    return "\n\n".join(lines)


class RagClient:
    """Async OpenAI-compatible client that streams to measure TTFT."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "sk-local-dev",
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.sys_prompt, self.few_shots = load_preamble()

    async def ask(
        self,
        client: httpx.AsyncClient,
        req: RagRequest,
        max_tokens: int = 256,
        temperature: float = 0.0,
    ) -> RagResult:
        messages = build_messages(self.sys_prompt, self.few_shots, req)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {"authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/v1/chat/completions"
        t0 = time.perf_counter()
        ttft: float | None = None
        chunks: list[str] = []
        prompt_tokens = 0
        completion_tokens = 0
        try:
            async with client.stream(
                "POST", url, json=payload, headers=headers, timeout=self.timeout
            ) as r:
                r.raise_for_status()
                async for line in r.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    body = line[len("data:") :].strip()
                    if body == "[DONE]":
                        break
                    try:
                        obj = json.loads(body)
                    except json.JSONDecodeError:
                        continue
                    delta = obj.get("choices", [{}])[0].get("delta", {})
                    piece = delta.get("content")
                    if piece:
                        if ttft is None:
                            ttft = (time.perf_counter() - t0) * 1000.0
                        chunks.append(piece)
                    usage = obj.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
        except Exception as e:  # noqa: BLE001 - surface any transport failure
            return RagResult(
                id=req.id,
                ok=False,
                ttft_ms=0.0,
                total_ms=(time.perf_counter() - t0) * 1000.0,
                prompt_tokens=0,
                completion_tokens=0,
                text="",
                error=repr(e),
            )
        total_ms = (time.perf_counter() - t0) * 1000.0
        return RagResult(
            id=req.id,
            ok=True,
            ttft_ms=ttft if ttft is not None else total_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens or _rough_token_count("".join(chunks)),
            text="".join(chunks),
        )


def _rough_token_count(text: str) -> int:
    # crude fallback if the server did not return usage
    return max(1, len(text) // 4)


async def _demo() -> None:  # pragma: no cover - manual smoke test
    base_url = os.environ.get("SGLANG_URL", "http://localhost:30000")
    model = os.environ.get("MODEL_ID", "qwen")
    cli = RagClient(base_url=base_url, model=model)
    req = RagRequest(
        id="demo",
        question="What is the RTO for the Frankfurt region?",
        docs=[
            {
                "idx": 1,
                "title": "DR playbook",
                "text": "RTO Frankfurt 30 minutes. RPO 5 minutes.",
            }
        ],
    )
    async with httpx.AsyncClient() as h:
        res = await cli.ask(h, req)
    print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_demo())
