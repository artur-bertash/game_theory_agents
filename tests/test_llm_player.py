import json

import axelrod as axl
import pytest

from game_theory_agents.llm_player import LLMPlayer, MoveLog
from game_theory_agents.prompts import FRAMED, NEUTRAL, build_prompt, parse_label

C, D = axl.Action.C, axl.Action.D


@pytest.mark.parametrize("text,expected", [("A", C), (" b\n", D), ("A.", C), ("Sure: A", None), ("", None), ("AB", None)])
def test_parse_label(text, expected):
    assert parse_label(text) == expected


def test_prompt_is_neutral_and_hides_length():
    text = (NEUTRAL.system + build_prompt([C, D, C], [C, C, D])).lower()
    for word in ("prisoner", "cooperat", "defect", "betray", "tit", "200", "308", "last round"):
        assert word not in text
    assert "aba" in text and "aab" in text  # histories, oldest first
    assert "you 8, them 8" in build_prompt([C, D, C], [C, C, D])


def test_framed_style_names_game_and_uses_c_d():
    text = FRAMED.system + build_prompt([C, D], [D, D], FRAMED)
    assert "Prisoner's Dilemma" in text and "CD" in text and "DD" in text
    assert "308" not in text and "200" not in text  # length still hidden
    assert parse_label("D", FRAMED) == D and parse_label("B", FRAMED) is None


def test_plays_a_match_and_logs_every_call(tmp_path, scripted):
    llm = LLMPlayer(scripted(["A"]), log=MoveLog(tmp_path / "moves.jsonl"))
    assert [m[0] for m in axl.Match((llm, axl.Defector()), turns=4).play()] == [C] * 4
    rows = [json.loads(line) for line in (tmp_path / "moves.jsonl").open()]
    assert [r["round"] for r in rows] == [1, 2, 3, 4] and sum(r["usd"] for r in rows) == pytest.approx(0.004)


def test_invalid_reply_retries_then_defaults(tmp_path, scripted):
    backend = scripted(["I choose A", "B"])  # invalid, then valid on retry
    log = MoveLog(tmp_path / "moves.jsonl")
    assert axl.Match((LLMPlayer(backend, log=log), axl.Cooperator()), turns=1).play() == [(D, C)]
    assert "not valid" in backend.prompts[1]
    assert [json.loads(line)["action"] for line in log.path.open()] == [None, "D"]

    stubborn = LLMPlayer(scripted(["nope"]))  # invalid twice -> cooperate
    assert axl.Match((stubborn, axl.Cooperator()), turns=1).play() == [(C, C)]


@pytest.mark.parametrize("style,expected", [("neutral", ("A", "B")), ("framed", ("C", "D"))])
def test_answers_are_restricted_to_the_two_moves(style, expected, scripted):
    backend = scripted([expected[0]])
    axl.Match((LLMPlayer(backend, style=style), axl.Cooperator()), turns=1).play()
    assert backend.choices == [expected]
