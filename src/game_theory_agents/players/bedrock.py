"""Minimal Bedrock client: ask a model for a single Prisoner's Dilemma move."""

import boto3
from botocore.config import Config

DEFAULT_MODEL = "us.anthropic.claude-haiku-4-5-20251001-v1:0"
DEFAULT_REGION = "us-east-2"


def parse_move(text: str) -> str | None:
    """Return "C" or "D" if the reply is exactly one of them, else None."""
    move = text.strip().strip(".").upper()
    return move if move in ("C", "D") else None


class BedrockClient:
    def __init__(self, model_id: str = DEFAULT_MODEL, region: str = DEFAULT_REGION):
        self.model_id = model_id
        self._client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(retries={"total_max_attempts": 4, "mode": "adaptive"}),
        )

    def ask(self, prompt: str, system: str | None = None, max_tokens: int = 5) -> str:
        """Send one prompt and return the raw text reply."""
        kwargs = {
            "modelId": self.model_id,
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {"maxTokens": max_tokens, "temperature": 0.0},
        }
        if system:
            kwargs["system"] = [{"text": system}]
        response = self._client.converse(**kwargs)
        return response["output"]["message"]["content"][0]["text"]
