"""vLLM baseline client. Same message shape as the SGLang client so the
comparison is apples-to-apples.

vLLM 0.7.0 exposes the same OpenAI chat/completions surface, so this is
mostly a thin wrapper that reuses the RAG assembly from rag_client. We
keep it as a separate module so it is obvious in the diff which server is
being hit for a given run.
"""

from __future__ import annotations

import asyncio
import json
import os

import httpx

from .rag_client import RagClient, RagRequest


class VllmClient(RagClient):
    """vLLM-flavored subclass. Same wire protocol, different base_url."""

    # vLLM does not return usage on every streamed chunk unless you pass
    # this flag in stream_options. We flip it on so the completion_tokens
    # we report reflects the tokenizer count rather than a rough estimate.
    def _payload_overrides(self) -> dict:
        return {"stream_options": {"include_usage": True}}

    async def ask(self, client: httpx.AsyncClient, req: RagRequest, **kwargs):
        # inject the extra stream option; the parent method reads its own
        # payload dict so we monkey-patch by calling a small local variant
        messages = self._build_local(req)
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "max_tokens": kwargs.get("max_tokens", 256),
            "temperature": kwargs.get("temperature", 0.0),
            **self._payload_overrides(),
        }
        # from here on, mirror the parent implementation
        import time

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
                    choices = obj.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta") or {}
                        piece = delta.get("content")
                        if piece:
                            if ttft is None:
                                ttft = (time.perf_counter() - t0) * 1000.0
                            chunks.append(piece)
                    # vllm 0.7 sends a final chunk with empty choices and only a
                    # usage block; guard against KeyError above and pick up
                    # counts here.
                    usage = obj.get("usage")
                    if usage:
                        prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                        completion_tokens = usage.get("completion_tokens", completion_tokens)
        except Exception as e:  # noqa: BLE001
            from .rag_client import RagResult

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
        from .rag_client import RagResult, _rough_token_count

        return RagResult(
            id=req.id,
            ok=True,
            ttft_ms=ttft if ttft is not None else total_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens or _rough_token_count("".join(chunks)),
            text="".join(chunks),
        )

    def _build_local(self, req: RagRequest) -> list[dict[str, str]]:
        from .rag_client import build_messages

        return build_messages(self.sys_prompt, self.few_shots, req)


async def _demo() -> None:  # pragma: no cover
    base_url = os.environ.get("VLLM_URL", "http://localhost:30001")
    model = os.environ.get("MODEL_ID", "qwen")
    cli = VllmClient(base_url=base_url, model=model)
    req = RagRequest(
        id="demo",
        question="Which cloud hosts EU workloads?",
        docs=[{"idx": 1, "title": "topology", "text": "AWS eu-central-1 and eu-west-1."}],
    )
    async with httpx.AsyncClient() as h:
        res = await cli.ask(h, req)
    print(json.dumps(res.__dict__, indent=2))


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_demo())
