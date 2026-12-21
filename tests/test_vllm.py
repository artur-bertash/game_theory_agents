"""Our own-model path (GPU runs), tested against a fake vLLM server: no GPU needed."""

import axelrod as axl
import pytest

from game_theory_agents.leans import compare, measure, situations
from game_theory_agents.llm_entry import SELF, load_matches, play_entry, read_jsonl
from game_theory_agents.prompts import NEUTRAL, build_prompt
from game_theory_agents.vllm_client import VLLMClient

C, D = axl.Action.C, axl.Action.D


def test_ask_restricts_the_answer_and_turns_thinking_off(fake_vllm):
    server = fake_vllm(reply="B")
    client = VLLMClient(server.url, "m")
    reply = client.ask("Round 1.", system="rules", max_tokens=20, temperature=1.0, choices=("A", "B"))
    assert reply.text == "B" and reply.input_tokens == 100
    body = server.requests[0]
    assert body["structured_outputs"]["json"]["properties"]["move"]["enum"] == ["A", "B"]
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert client.counters() == {"prefix_cache_queries": 10.0, "prefix_cache_hits": 8.0, "num_preemptions": 0.0}


def test_one_token_prefills_the_json_and_generates_only_the_move(fake_vllm):
    server = fake_vllm(reply="B")
    reply = VLLMClient(server.url, "m", one_token=True).ask("hi", "sys", choices=("A", "B"))
    body = server.requests[-1]
    assert reply.text == "B"
    assert body["max_tokens"] == 1 and body["continue_final_message"] and not body["add_generation_prompt"]
    assert body["messages"][-1] == {"role": "assistant", "content": '{"move": "'}
    assert body["structured_outputs"] == {"choice": ["A", "B"]}


def test_many_games_at_once_all_finish(tmp_path, fake_vllm):
    opponents = ["k92r", "k36r", "k61r", "k34r", "krandomc", "k42r", SELF]
    assert play_entry(VLLMClient(fake_vllm().url, "m"), tmp_path, opponents, workers=7, lengths=(6, 7)) == 0
    matches = load_matches(tmp_path)
    assert len(matches) == 14 and all(m["llm_moves"] == "C" * m["length"] for m in matches)
    assert len(read_jsonl(tmp_path / "moves.jsonl")) == sum(m["length"] for m in matches) + 6 + 7  # self: both sides


def test_lean_renormalizes_over_the_two_moves(fake_vllm):
    assert VLLMClient(fake_vllm(p_coop=0.8).url, "m").lean("x", "rules", ("A", "B")) == pytest.approx({"A": 0.8, "B": 0.2})


def test_append_layout_extends_the_previous_prompt():
    mine, theirs = [C, D, C, C, D], [C, C, D, C, D]
    histories = [build_prompt(mine[:t], theirs[:t], NEUTRAL, "append").rsplit("\nScore", 1)[0] for t in range(1, 6)]
    assert all(b.startswith(a) for a, b in zip(histories, histories[1:]))
    assert "you 12, them 12" in build_prompt(mine, theirs, NEUTRAL, "append") and histories[-1].endswith("5. B B")


def test_situations_cover_both_sides_of_self_play_and_merge_repeats():
    matches = [{"opponent": "k92r", "llm_moves": "CC", "opp_moves": "CD"},
               {"opponent": SELF, "llm_moves": "CD", "opp_moves": "CC"}]
    assert {(x["mine"], x["theirs"]): x["count"] for x in situations(matches)} == {("", ""): 3, ("C", "C"): 3}


def test_compare_counts_only_confident_flips():
    base = [{"mine": "", "theirs": t, "count": 1, "p_coop": p} for t, p in [("C", 0.95), ("D", 0.9), ("CC", 0.52)]]
    same = compare(base, base)
    assert same["abs_change"] == 0 and same["flip_rate"] == 0 and same["shift_95"] == [0, 0]
    diff = compare(base, [{**r, "p_coop": q} for r, q in zip(base, [0.95, 0.3, 0.45])])
    assert diff["flip_rate"] == 0.5  # 0.52 -> 0.45 is a wobble, not a flip
    assert diff["p_coop_after_their_D"] == pytest.approx({"base": 0.9, "other": 0.3})


def test_measure_resumes_and_refuses_an_empty_source(tmp_path, fake_vllm):
    client, out = VLLMClient(fake_vllm(p_coop=0.7).url, "m"), tmp_path / "leans.jsonl"
    todo = situations([{"opponent": "k92r", "llm_moves": "CCC", "opp_moves": "CDC"}])
    assert measure(client, todo, out) == 0 and measure(client, todo, out) == 0  # second time: nothing to do
    assert [r["p_coop"] for r in read_jsonl(out)] == pytest.approx([0.7] * 3)
    with pytest.raises(ValueError):
        measure(client, [], out)
