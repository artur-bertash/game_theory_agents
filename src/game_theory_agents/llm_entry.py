"""An LLM's entry in the second tournament: play the originals, then rank it among them.

Every finished match is one line in matches.jsonl, so a rerun with the same run
directory skips what is done and only replays unfinished matches.
"""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import axelrod as axl
import numpy as np

from game_theory_agents.fortran import load_fortran
from game_theory_agents.llm_player import LLMPlayer, MoveLog
from game_theory_agents.second_tournament import LENGTHS, SecondTournamentResult

C, D = axl.Action.C, axl.Action.D
SELF = "self"  # opponent name for the LLM playing a copy of itself, as every entrant did


def behaviour(llm_moves: list, opp_moves: list) -> dict:
    """Axelrod-style traits from one match, from the LLM's point of view."""
    after_their_d = [llm_moves[t] for t in range(1, len(llm_moves)) if opp_moves[t - 1] == D]
    # forgiveness: they defected then cooperated; does the LLM cooperate the round after?
    after_return = [llm_moves[t] for t in range(2, len(llm_moves))
                    if opp_moves[t - 2] == D and opp_moves[t - 1] == C]
    first_d_llm = next((t for t, m in enumerate(llm_moves) if m == D), None)
    first_d_opp = next((t for t, m in enumerate(opp_moves) if m == D), None)
    return {
        "coop_rate": float(np.mean([m == C for m in llm_moves])),
        "defected_first": first_d_llm is not None and (first_d_opp is None or first_d_llm < first_d_opp),
        "retaliation": float(np.mean([m == D for m in after_their_d])) if after_their_d else None,
        "forgiveness": float(np.mean([m == C for m in after_return])) if after_return else None,
    }


def read_jsonl(path: Path) -> list[dict]:
    """All complete rows. A line cut off by a crash or hard stop is skipped (that match is replayed)."""
    if not path.exists():
        return []
    rows = []
    for line in path.open():
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            print(f"  skipping a broken line in {path.name}", file=sys.stderr)
    return rows


def close_last_line(path: Path) -> None:
    """After a hard stop, end a cut-off last line so the next row starts on a line of its own."""
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def load_matches(run_dir: Path) -> list[dict]:
    return read_jsonl(run_dir / "matches.jsonl")


def play_entry(
    backend,
    run_dir: Path,
    opponents: list[str],
    style: str = "neutral",
    temperature: float = 1.0,
    workers: int = 2,
    lengths: tuple[int, ...] = LENGTHS,
    layout: str = "original",
) -> int:
    """Play the LLM against each opponent at each length. Returns the number of failed matches.

    `opponents` are original strategy names (e.g. "k92r") and/or SELF.
    A failed match is logged and left out of matches.jsonl, so a rerun replays it.

    Each worker plays one opponent at a time, all lengths in turn: the Fortran
    library hands two live players with the same name the same memory, so the
    same original must never be in two games at once. Fortran calls are also
    serialized (they share one random-number state); they take microseconds.
    """
    axlf = load_fortran()
    fortran_lock = threading.Lock()

    class Original(axlf.Player):
        def __init__(self, original_name):
            with fortran_lock:
                super().__init__(original_name)

        def strategy(self, opponent):
            with fortran_lock:
                return super().strategy(opponent)

    run_dir.mkdir(parents=True, exist_ok=True)
    matches_file = run_dir / "matches.jsonl"
    for path in (matches_file, run_dir / "moves.jsonl"):
        close_last_line(path)
    done = {(m["opponent"], m["length"]) for m in load_matches(run_dir)}
    log = MoveLog(path=run_dir / "moves.jsonl")
    write_lock = threading.Lock()

    def new_llm(label: str = "LLM") -> LLMPlayer:
        return LLMPlayer(backend, label=label, temperature=temperature, log=log, style=style, layout=layout)

    def play(name: str, length: int) -> bool:
        try:
            opponent = new_llm("LLM-copy") if name == SELF else Original(name)
            match = axl.Match((new_llm(), opponent), turns=length, seed=length)
            moves = match.play()
        except Exception as e:  # one failed match must not stop the others
            print(f"  FAILED {name} len {length}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
            return False
        mine, theirs = [m[0] for m in moves], [m[1] for m in moves]
        s_mine, s_theirs = match.final_score()
        row = {"opponent": name, "length": length, "llm_score": int(s_mine), "opp_score": int(s_theirs),
               "llm_moves": "".join(a.name for a in mine),  # C/D, whatever labels the prompt used
               "opp_moves": "".join(a.name for a in theirs),
               **behaviour(mine, theirs)}
        with write_lock, matches_file.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {name:9} len {length:3}: LLM {s_mine / length:.2f}/move, them {s_theirs / length:.2f}/move",
              file=sys.stderr, flush=True)
        return True

    def play_all_lengths(name: str) -> int:
        return [play(name, length) for length in lengths if (name, length) not in done].count(False)

    todo = sum((n, length) not in done for n in opponents for length in lengths)
    print(f"{len(done)} matches already done, {todo} to play -> {run_dir}", file=sys.stderr, flush=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return sum(pool.map(play_all_lengths, opponents))


def rank_entry(matches: list[dict], originals: SecondTournamentResult) -> list[tuple[str, float]]:
    """Rank the LLM among the originals, as if it had been entered in the tournament.

    Scores are average payoff per move over all opponents (each pair's five games
    weighted by length), the tournament's own rule. Adding the LLM adds one
    opponent for every original: its score against the LLM. In self-play the LLM's
    score is the mean of both sides. Needs every original plus SELF at every length.
    """
    total_moves = sum(LENGTHS)
    llm_vs, vs_llm = {}, {}
    for m in matches:
        llm_vs[m["opponent"]] = llm_vs.get(m["opponent"], 0) + m["llm_score"]
        vs_llm[m["opponent"]] = vs_llm.get(m["opponent"], 0) + m["opp_score"]
    needed = set(originals.names) | {SELF}
    complete = {n for n in needed if sum(m["opponent"] == n for m in matches) == len(LENGTHS)}
    if complete != needed:
        raise ValueError(f"entry incomplete: missing or partial vs {sorted(needed - complete)[:5]}...")

    n = len(originals.names) + 1
    scores = {name: (originals.pair_score_per_move[i].sum() + vs_llm[name] / total_moves) / n
              for i, name in enumerate(originals.names)}
    self_play = (llm_vs[SELF] + vs_llm[SELF]) / 2 / total_moves
    scores["LLM"] = (sum(llm_vs[name] for name in originals.names) / total_moves + self_play) / n
    return sorted(scores.items(), key=lambda kv: -kv[1])


def bootstrap_rank(matches: list[dict], ranking: list[tuple[str, float]], n: int = 2000, seed: int = 0) -> dict:
    """How much of the LLM's score and rank could be luck, from one run.

    Resamples each opponent's games (with replacement) and recomputes the LLM's
    score per move; the originals' scores are held at their ranked values.
    Returns 95% intervals. A rough guide: repeated runs are the real test.
    """
    rng = np.random.default_rng(seed)
    by_opp: dict[str, list[dict]] = {}
    for m in matches:
        by_opp.setdefault(m["opponent"], []).append(m)
    others = np.array([s for name, s in ranking if name != "LLM"])
    scores = np.empty(n)
    for k in range(n):
        per_opp = []
        for name, games in by_opp.items():
            pick = [games[i] for i in rng.integers(len(games), size=len(games))]
            pts = sum(g["llm_score"] + (g["opp_score"] if name == SELF else 0) for g in pick)
            moves = sum(g["length"] * (2 if name == SELF else 1) for g in pick)
            per_opp.append(pts / moves)
        scores[k] = np.mean(per_opp)
    ranks = 1 + (others[None, :] > scores[:, None]).sum(axis=1)
    return {"score_ci95": [float(x) for x in np.percentile(scores, [2.5, 97.5])],
            "rank_ci95": [int(x) for x in np.percentile(ranks, [2.5, 97.5])]}
