"""xgrammar structured-JSON demo.

Both SGLang and vLLM 0.7 speak the OpenAI `response_format` extension with
a `json_schema` variant. Under the hood SGLang uses xgrammar to compile
the schema into a byte-level mask that constrains sampling. This module
shows the wire shape and offers a small helper that builds a schema for a
"triage the customer ticket" task, which is a realistic use case for the
same shared-preamble workload as the benchmark.
"""

from __future__ import annotations

import asyncio
import json
import os

import httpx
from pydantic import BaseModel, Field


class Triage(BaseModel):
    """The schema the model must emit."""

    category: str = Field(description="one of: billing, technical, account, other")
    priority: str = Field(description="one of: p0, p1, p2, p3")
    needs_human: bool
    summary: str = Field(min_length=8, max_length=200)


TRIAGE_JSON_SCHEMA = Triage.model_json_schema()


async def triage(
    base_url: str,
    model: str,
    ticket: str,
    api_key: str = "sk-local-dev",
) -> Triage:
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a support-ticket triage assistant. "
                    "Return a single JSON object matching the given schema. "
                    "Do not add prose."
                ),
            },
            {"role": "user", "content": f"Ticket:\n{ticket}"},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "Triage", "schema": TRIAGE_JSON_SCHEMA, "strict": True},
        },
        "temperature": 0.0,
        "max_tokens": 256,
    }
    headers = {"authorization": f"Bearer {api_key}"}
    async with httpx.AsyncClient(timeout=60.0) as h:
        r = await h.post(f"{base_url.rstrip('/')}/v1/chat/completions", json=payload, headers=headers)
        r.raise_for_status()
        body = r.json()
    text = body["choices"][0]["message"]["content"]
    return Triage.model_validate_json(text)


async def _demo() -> None:  # pragma: no cover
    base = os.environ.get("SGLANG_URL", "http://localhost:30000")
    model = os.environ.get("MODEL_ID", "qwen")
    ticket = (
        "Our production dashboard has been throwing 502 for the last 25 minutes. "
        "Three enterprise customers are on the phone. Traces show the auth service "
        "returning 5xx. Please help."
    )
    out = await triage(base, model, ticket)
    print(json.dumps(out.model_dump(), indent=2))


if __name__ == "__main__":  # pragma: no cover
    asyncio.run(_demo())
