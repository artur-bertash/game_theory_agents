import os

import boto3
import pytest

from game_theory_agents.bedrock import HAIKU, BedrockClient, RoutedBedrock, unwrap_move
from game_theory_agents.prompts import NEUTRAL, build_prompt, parse_label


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
    reply = BedrockClient(f"us.{HAIKU}").ask(build_prompt([], []), system=NEUTRAL.system, max_tokens=NEUTRAL.max_tokens, choices=NEUTRAL.choices)
    assert parse_label(reply.text) is not None, f"unexpected reply: {reply.text!r}"
    assert reply.input_tokens > 0 and reply.usd > 0


def test_unwrap_move():
    assert unwrap_move('{"move": "B"}') == "B"
    assert unwrap_move('{"mov') == '{"mov'  # cut off: left for the player to reject


def test_routed_pacing_spreads_calls_over_routes(monkeypatch):
    """Shared budget of 6000/min -> calls alternate routes, 10 ms apart overall."""
    import time
    routed = RoutedBedrock(["a", "b"], per_minute=6000)
    used = []
    for client in routed._clients:
        monkeypatch.setattr(client, "ask", lambda *a, _m=client.model_id, **k: used.append((_m, time.monotonic())))
    for _ in range(5):
        routed.ask("x")
    assert [m for m, _ in used] == ["a", "b", "a", "b", "a"]
    assert used[-1][1] - used[0][1] >= 0.039  # 5 calls, 4 gaps of 10 ms
