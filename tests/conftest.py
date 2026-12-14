"""A fake model for tests: no AWS calls."""

import pytest

from game_theory_agents.bedrock import Reply


class ScriptedBackend:
    """Replies from a fixed list, cycling. Raises on call number `fail_on_call` (1-based)."""

    def __init__(self, replies=("A",), fail_on_call: int | None = None):
        self.replies, self.fail_on_call = list(replies), fail_on_call
        self.prompts, self.choices = [], []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def ask(self, prompt, system, max_tokens, temperature, choices):
        self.prompts.append(prompt)
        self.choices.append(choices)
        if self.calls == self.fail_on_call:
            raise ConnectionError("network down")
        text = self.replies[(self.calls - 1) % len(self.replies)]
        return Reply(text, input_tokens=10, output_tokens=1, latency_ms=1, usd=0.001, route="fake")


@pytest.fixture
def scripted():
    return ScriptedBackend
