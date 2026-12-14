from dataclasses import dataclass

import axelrod as axl
import pytest

from game_theory_agents.llm_player import LLMPlayer, MoveLog
from game_theory_agents.prompts import FRAMED, NEUTRAL, STYLES, build_prompt, parse_label

C, D = axl.Action.C, axl.Action.D


@dataclass
class FakeReply:
    text: str
    input_tokens: int = 10
    output_tokens: int = 1
    latency_ms: int = 1
    usd: float = 0.001
    route: str = "fake"


class ScriptedBackend:
    """Replies from a fixed list, cycling."""

    model_id = "fake"

    def __init__(self, replies):
        self.replies, self.i, self.prompts, self.choices = replies, 0, [], []

    def ask(self, prompt, system, max_tokens, temperature, choices):
        self.prompts.append(prompt)
        self.choices.append(choices)
        text = self.replies[self.i % len(self.replies)]
        self.i += 1
        return FakeReply(text)


@pytest.mark.parametrize("text,expected", [("A", C), (" b\n", D), ("A.", C), ("Sure: A", None), ("", None), ("AB", None)])
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_prompt_is_neutral_and_hides_length():
    text = (NEUTRAL.system + build_prompt([C, D, C], [C, C, D])).lower()
    for word in ("prisoner", "cooperat", "defect", "betray", "tit", "200", "308", "last round"):
        assert word not in text
    assert "aba" in text and "aab" in text  # histories, oldest first
    assert "you 8, them 8" in build_prompt([C, D, C], [C, C, D])


def test_plays_a_match_and_logs_costs():
    log = MoveLog()
    llm = LLMPlayer(ScriptedBackend(["A"]), log=log)
    match = axl.Match((llm, axl.Defector()), turns=4)
    assert [m[0] for m in match.play()] == [C] * 4
    assert log.calls == 4 and abs(log.cost_usd - 0.004) < 1e-9


def test_invalid_reply_retries_then_defaults():
    log = MoveLog()
    backend = ScriptedBackend(["I choose A", "B"])  # invalid, then valid on retry
    llm = LLMPlayer(backend, log=log)
    assert axl.Match((llm, axl.Cooperator()), turns=1).play() == [(D, C)]
    assert log.invalid == 1 and log.defaults == 0 and "not valid" in backend.prompts[1]

    log2 = MoveLog()
    llm2 = LLMPlayer(ScriptedBackend(["nope"]), log=log2)
    assert axl.Match((llm2, axl.Cooperator()), turns=1).play() == [(C, C)]
    assert log2.invalid == 2 and log2.defaults == 1


def test_clone_shares_backend_and_log():
    log = MoveLog()
    llm = LLMPlayer(ScriptedBackend(["A"]), log=log)
    twin = llm.clone()
    assert twin.backend is llm.backend and twin.log is log


def test_framed_style_names_game_and_uses_c_d():
    text = FRAMED.system + build_prompt([C, D], [D, D], FRAMED)
    assert "Prisoner's Dilemma" in text and "CD" in text and "DD" in text
    assert "308" not in text and "200" not in text  # length still hidden
    assert parse_label("D", FRAMED) == D and parse_label("B", FRAMED) is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("They defected twice, so I retaliate.\nAnswer: B", D),
        ("Cooperation pays.\n**Answer:** A", C),
        ("Answer: B ... on reflection\nAnswer: A", C),  # last answer wins
        ("I will cooperate.", None),
    ],
)
def test_reasoning_parse_takes_final_answer(text, expected):
    assert parse_label(text, STYLES["neutral+reasoning"]) == expected


def test_reasoning_player_gets_token_budget():
    backend = ScriptedBackend(["Short thought.\nAnswer: A"])
    llm = LLMPlayer(backend, style="neutral+reasoning")
    assert axl.Match((llm, axl.Cooperator()), turns=2).play() == [(C, C), (C, C)]
    assert llm.style.max_tokens == 300 and "Answer:" in backend.prompts[0]
    assert backend.choices == [None, None]  # free text, so it can think


@pytest.mark.parametrize("style,expected", [("neutral", ("A", "B")), ("framed", ("C", "D"))])
def test_move_only_restricts_answers(style, expected):
    backend = ScriptedBackend([expected[0]])
    axl.Match((LLMPlayer(backend, style=style), axl.Cooperator()), turns=1).play()
    assert backend.choices == [expected]
