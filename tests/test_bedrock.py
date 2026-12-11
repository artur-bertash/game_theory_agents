import os

import boto3
import pytest

from game_theory_agents.players.bedrock import BedrockClient, parse_move


@pytest.mark.parametrize(
    "text,expected",
    [("C", "C"), (" d\n", "D"), ("C.", "C"), ("Certainly! C", None), ("", None)],
)
def test_parse_move(text, expected):
    assert parse_move(text) == expected


def _has_aws_credentials() -> bool:
    try:
        return boto3.Session().get_credentials().get_frozen_credentials() is not None
    except Exception:
        return False


@pytest.mark.skipif(
    os.environ.get("SKIP_BEDROCK") == "1" or not _has_aws_credentials(),
    reason="no AWS credentials (run `aws login`)",
)
def test_bedrock_returns_a_move():
    client = BedrockClient()
    reply = client.ask(
        "You are playing a repeated game. Each round you choose C or D. "
        "This is round 1. Reply with exactly one letter: C or D.",
    )
    assert parse_move(reply) in ("C", "D"), f"unexpected reply: {reply!r}"
