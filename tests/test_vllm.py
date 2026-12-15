"""Our own-model path (GPU runs), tested against a fake vLLM server: no GPU needed."""

import axelrod as axl
import pytest

from game_theory_agents.leans import compare, measure, situations
from game_theory_agents.llm_entry import SELF, bootstrap_rank, load_matches, play_entry, read_jsonl
from game_theory_agents.prompts import NEUTRAL, build_prompt
from game_theory_agents.vllm_client import VLLMClient

C, D = axl.Action.C, axl.Action.D


def test_ask_restricts_the_answer_and_turns_thinking_off(fake_vllm):
    server = fake_vllm(reply="B")
    reply = VLLMClient(server.url, "Qwen/Qwen3-8B").ask("Round 1.", system="rules", max_tokens=20,
                                                       temperature=1.0, choices=("A", "B"))
    assert reply.text == "B" and reply.input_tokens == 100 and reply.usd == 0.0
    _, body = server.requests[0]
    assert body["structured_outputs"] == {"choice": ["A", "B"]}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][0] == {"role": "system", "content": "rules"} and body["temperature"] == 1.0


def test_many_games_at_once_all_finish(tmp_path, fake_vllm):
    server = fake_vllm()
    opponents = ["k92r", "k36r", "k61r", "k34r", "krandomc", "k42r", SELF]
    failed = play_entry(VLLMClient(server.url, "m"), tmp_path, opponents, workers=7, lengths=(6, 7))
    matches = load_matches(tmp_path)
    assert failed == 0 and len(matches) == 14
    assert all(m["llm_moves"] == "C" * m["length"] for m in matches)
    moves = sum(m["length"] for m in matches) + 6 + 7  # self-play: the LLM moves on both sides
    assert len(read_jsonl(tmp_path / "moves.jsonl")) == moves


@pytest.mark.parametrize("as_text", [False, True])
def test_lean_reads_and_renormalizes_move_probabilities(fake_vllm, as_text):
    server = fake_vllm(p_coop=0.8, token_ids_as_text=as_text)
    probs = VLLMClient(server.url, "m").lean("Round 1.", "rules", ("A", "B"))
    assert probs == pytest.approx({"A": 0.8, "B": 0.2})  # the 50% on other tokens is dropped


def test_append_layout_extends_the_previous_prompt_with_the_same_information():
    mine, theirs = [C, D, C, C, D], [C, C, D, C, D]
    prev = None
    for t in range(len(mine) + 1):
        p = build_prompt(mine[:t], theirs[:t], NEUTRAL, "append")
        history = p.rsplit("\nScore so far", 1)[0]
        if prev and t > 1:
            assert history.startswith(prev)  # a server can reuse everything already sent
        prev = history
    original = build_prompt(mine, theirs, NEUTRAL)
    assert "you 12, them 12" in p and "you 12, them 12" in original
    assert "Round 6." in p and "Round 6." in original
    assert "5. B B" in p and "ABAAB" in original


def test_situations_cover_both_sides_of_self_play_and_merge_repeats():
    matches = [{"opponent": "k92r", "llm_moves": "CC", "opp_moves": "CD"},
               {"opponent": SELF, "llm_moves": "CD", "opp_moves": "CC"}]
    s = {(x["mine"], x["theirs"]): x["count"] for x in situations(matches)}
    assert s == {("", ""): 3, ("C", "C"): 3}


def test_compare_counts_only_confident_flips():
    base = [{"mine": "", "theirs": t, "count": 1, "p_coop": p} for t, p in [("C", 0.95), ("D", 0.9), ("CC", 0.52)]]
    same = compare(base, base)
    assert same["mean_abs_diff"] == 0 and same["flips"] == 0 and same["confident_situations"] == 2
    other = [{**r, "p_coop": q} for r, q in zip(base, [0.95, 0.3, 0.45])]
    diff = compare(base, other)
    assert diff["flips"] == 1 and diff["flip_rate"] == 0.5  # 0.52 -> 0.45 is a wobble, not a flip
    assert diff["p_coop_after_their_D"] == pytest.approx({"base": 0.9, "other": 0.3})


def test_measure_writes_and_resumes(tmp_path, fake_vllm):
    server = fake_vllm(p_coop=0.7)
    todo = situations([{"opponent": "k92r", "llm_moves": "CCC", "opp_moves": "CDC"}])
    out = tmp_path / "leans.jsonl"
    assert measure(VLLMClient(server.url, "m"), todo, out, workers=3) == 0
    assert measure(VLLMClient(server.url, "m"), todo, out, workers=3) == 0  # nothing left to do
    rows = read_jsonl(out)
    assert len(rows) == 3 and all(r["p_coop"] == pytest.approx(0.7) for r in rows)


def test_bootstrap_has_no_spread_when_every_game_scores_the_same():
    matches = [{"opponent": o, "length": n, "llm_score": 3 * n, "opp_score": 3 * n}
               for o in ("a", "b", SELF) for n in (63, 77)]
    ranking = [("x", 3.5), ("LLM", 3.0), ("y", 2.0)]
    b = bootstrap_rank(matches, ranking, n=50)
    assert b["score_ci95"] == pytest.approx([3.0, 3.0]) and b["rank_ci95"] == [2, 2]
