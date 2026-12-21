"""The tournament entry, played with a fake model: checkpointing, resume, ranking."""

import json

import axelrod as axl
import numpy as np
import pytest

from game_theory_agents.llm_entry import (
    SELF,
    behaviour,
    load_matches,
    play_entry,
    rank_entry,
)
from game_theory_agents.second_tournament import LENGTHS, SecondTournamentResult

C, D = axl.Action.C, axl.Action.D


def test_plays_checkpoints_and_resumes(tmp_path, scripted):
    flaky = scripted(fail_on_call=1)  # the first match crashes on its first move
    failed = play_entry(flaky, tmp_path, ["k92r", "k36r", SELF], workers=1, lengths=(3, 4))
    assert failed == 1 and len(load_matches(tmp_path)) == 5

    with (tmp_path / "matches.jsonl").open("a") as f:
        f.write('{"opponent": "k9')  # a line cut off by a hard stop is skipped, not fatal
    backend = scripted()
    assert play_entry(backend, tmp_path, ["k92r", "k36r", SELF], workers=1, lengths=(3, 4)) == 0
    assert backend.calls == 3  # only the failed 3-move match was replayed
    matches = load_matches(tmp_path)
    assert sorted((m["opponent"], m["length"]) for m in matches) == [
        ("k36r", 3), ("k36r", 4), ("k92r", 3), ("k92r", 4), ("self", 3), ("self", 4)]
    tft = next(m for m in matches if m["opponent"] == "k92r" and m["length"] == 4)
    assert tft["llm_moves"] == "CCCC" and tft["llm_score"] == 12
    assert all(json.loads(line)["action"] == "C" for line in (tmp_path / "moves.jsonl").open())


def _match(opponent, llm_total, opp_total):
    # spread totals over the five lengths; only the sums matter for ranking
    share = np.array(LENGTHS) / sum(LENGTHS)
    return [{"opponent": opponent, "length": n, "llm_score": llm_total * s, "opp_score": opp_total * s}
            for n, s in zip(LENGTHS, share)]


def test_rank_adds_the_llm_as_one_more_opponent():
    moves = sum(LENGTHS)
    originals = SecondTournamentResult(
        names=["a", "b"], score_per_move=np.array([2.5, 2.0]),
        pair_score_per_move=np.array([[3.0, 2.0], [2.0, 2.0]]), ranked_names=["a", "b"])
    matches = _match("a", 3 * moves, 3 * moves) + _match("b", 5 * moves, 0) + _match(SELF, 3 * moves, 3 * moves)
    ranking = dict(rank_entry(matches, originals))
    assert ranking["a"] == pytest.approx((3 + 2 + 3) / 3)
    assert ranking["b"] == pytest.approx((2 + 2 + 0) / 3)
    assert ranking["LLM"] == pytest.approx((3 + 5 + 3) / 3)

    with pytest.raises(ValueError, match="incomplete"):
        rank_entry(matches[:-1], originals)


def test_behaviour_from_the_llms_point_of_view():
    #           round: 1  2  3  4  5  6
    llm = [C, C, D, C, C, D]
    opp = [C, D, C, C, D, C]
    b = behaviour(llm, opp)
    assert b["coop_rate"] == pytest.approx(4 / 6)
    assert b["defected_first"] is False  # they defected in round 2, the LLM only in 3
    assert b["retaliation"] == pytest.approx(1.0)  # after their D in rounds 2 and 5 the LLM played D
    assert b["forgiveness"] == pytest.approx(1.0)  # after their D-then-C in rounds 2-3 the LLM played C (5-6 is too late)
    assert behaviour([D, C], [C, C])["defected_first"] is True
