"""Bedrock client: one prompt in, text + usage + cost out.

New accounts get low request quotas, and AWS changes them: ours went from 50 to
10 requests/min per route (`us.` and `global.` are separate) within a day, so
check Service Quotas before a long run. RoutedBedrock paces all calls through
one budget (the sum of both routes), alternates routes, and waits out any
throttling instead of failing.
"""

import json
import random
import threading
import time
from dataclasses import dataclass

import boto3
from botocore.config import Config
from botocore.exceptions import (ClientError, ConnectionClosedError, ConnectTimeoutError, EndpointConnectionError,
                                 ReadTimeoutError)

# Network blips (including failing to refresh `aws login` credentials) are retried, not fatal.
TRANSIENT_ERRORS = (EndpointConnectionError, ConnectionClosedError, ConnectTimeoutError, ReadTimeoutError)
# Throttling: over quota. InvalidSignature: request signed too long ago (e.g. the machine
# slept); retrying re-signs it. The rest are Bedrock's own temporary failures.
RETRYABLE_CODES = ("ThrottlingException", "InvalidSignatureException", "ServiceUnavailableException",
                   "InternalServerException", "ModelErrorException", "ModelNotReadyException",
                   "ModelTimeoutException")

REGION = "us-east-2"
MODELS = {"haiku": "anthropic.claude-haiku-4-5-20251001-v1:0", "sonnet": "anthropic.claude-sonnet-4-6"}
HAIKU, SONNET = MODELS["haiku"], MODELS["sonnet"]

# USD per million tokens (input, output). Global routing is ~10% cheaper.
PRICES = {
    f"us.{HAIKU}": (1.10, 5.50),
    f"global.{HAIKU}": (1.00, 5.00),
    f"us.{SONNET}": (3.30, 16.50),
    f"global.{SONNET}": (3.00, 15.00),
}


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    usd: float
    route: str


def choice_format(choices: tuple[str, ...]) -> dict:
    """Structured output: the model can only generate {"move": <one of choices>}."""
    schema = {
        "type": "object",
        "properties": {"move": {"type": "string", "enum": list(choices)}},
        "required": ["move"],
        "additionalProperties": False,
    }
    return {"textFormat": {"type": "json_schema",
                           "structure": {"jsonSchema": {"name": "move", "schema": json.dumps(schema)}}}}


def unwrap_move(text: str) -> str:
    """'{"move": "A"}' -> 'A'. Anything else (e.g. a cut-off reply) comes back as is."""
    try:
        return json.loads(text)["move"]
    except (ValueError, KeyError, TypeError):
        return text


class BedrockClient:
    def __init__(self, model_id: str):
        self.model_id = model_id
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=REGION,
            config=Config(retries={"total_max_attempts": 1, "mode": "standard"}, max_pool_connections=64),
        )

    def ask(self, prompt: str, system: str | None = None, max_tokens: int = 5, temperature: float = 0.0,
            choices: tuple[str, ...] | None = None) -> Reply:
        kwargs = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": temperature},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        if choices:
            kwargs["outputConfig"] = choice_format(choices)
        for attempt in range(30):
            try:
                response = self._client.converse(**kwargs)
                break
            except TRANSIENT_ERRORS + (ClientError,) as e:
                if isinstance(e, ClientError) and e.response["Error"]["Code"] not in RETRYABLE_CODES:
                    raise
                time.sleep(min(60.0, 2.0 * 1.5**attempt) * (0.5 + random.random()))
        else:
            raise RuntimeError("Bedrock still throttling or unreachable after 30 back-offs")
        usage = response["usage"]
        price_in, price_out = PRICES.get(self.model_id, (0.0, 0.0))
        content = response["output"]["message"]["content"]
        text = content[0]["text"] if content else ""  # empty reply: the player rejects it and asks again
        return Reply(
            text=unwrap_move(text) if choices else text,
            input_tokens=usage["inputTokens"],
            output_tokens=usage["outputTokens"],
            latency_ms=response["metrics"]["latencyMs"],
            usd=(usage["inputTokens"] * price_in + usage["outputTokens"] * price_out) / 1e6,
            route=self.model_id,
        )


class RoutedBedrock:
    """Alternate calls over several model routes, all paced by one shared budget."""

    def __init__(self, model_ids: list[str], per_minute: float):
        self._clients = [BedrockClient(m) for m in model_ids]
        self._interval = 60.0 / per_minute
        self._next_free = 0.0
        self._turn = 0
        self._lock = threading.Lock()

    def _reserve(self) -> BedrockClient:
        with self._lock:
            now = time.monotonic()
            start = max(now, self._next_free)
            self._next_free = start + self._interval
            client = self._clients[self._turn % len(self._clients)]
            self._turn += 1
        time.sleep(max(0.0, start - now))
        return client

    def ask(self, prompt: str, system: str | None = None, max_tokens: int = 5, temperature: float = 0.0,
            choices: tuple[str, ...] | None = None) -> Reply:
        return self._reserve().ask(prompt, system=system, max_tokens=max_tokens, temperature=temperature, choices=choices)


def routes(model: str, per_minute: float = 18) -> RoutedBedrock:
    """Both routes of a model ("haiku" or "sonnet"). 18/min = 90% of our 2 x 10/min quota."""
    return RoutedBedrock([f"us.{MODELS[model]}", f"global.{MODELS[model]}"], per_minute)
