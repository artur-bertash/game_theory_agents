"""An LLM that plays in axelrod tournaments next to the original strategies."""

import json
import threading
import time
from pathlib import Path

import axelrod as axl

from game_theory_agents.prompts import STYLES, build_prompt, parse_label

C, D = axl.Action.C, axl.Action.D
DEFAULT_ACTION = C  # used only if both attempts are invalid; every use is logged


class MoveLog:
    """One JSON line per API call, safe to share between threads. Totals are computed from the file."""

    def __init__(self, path: Path):
        self.path = path
        self._lock = threading.Lock()

    def append(self, row: dict) -> None:
        with self._lock, self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")


class LLMPlayer(axl.Player):
    name = "LLM"
    classifier = {
        "memory_depth": float("inf"),
        "stochastic": True,  # also stops axelrod from caching match results
        "long_run_time": True,
        "inspects_source": False,
        "manipulates_source": False,
        "manipulates_state": False,
    }

    def __init__(
        self,
        backend,  # anything with .ask(prompt, system, max_tokens, temperature, choices) -> bedrock.Reply
        label: str = "LLM",
        temperature: float = 1.0,
        log: MoveLog | None = None,
        style: str = "neutral",
        layout: str = "original",
    ):
        super().__init__()
        self.backend = backend
        self.label = label
        self.temperature = temperature
        self.log = log
        self.style = STYLES[style]
        self.layout = layout

    def __repr__(self) -> str:
        return self.label

    def strategy(self, opponent: axl.Player) -> axl.Action:
        style = self.style
        prompt = build_prompt(list(self.history), list(opponent.history), style, self.layout)
        base = {"player": self.label, "style": style.name, "opponent": str(opponent),
                "round": len(self.history) + 1, "t": time.time()}
        for attempt in (0, 1):
            reply = self.backend.ask(prompt if attempt == 0 else prompt + style.retry_suffix, system=style.system,
                                     max_tokens=style.max_tokens, temperature=self.temperature, choices=style.choices)
            action = parse_label(reply.text, style)
            if self.log:
                self.log.append({**base, "attempt": attempt, "reply": reply.text,
                                 "action": {C: "C", D: "D"}.get(action),  # None = invalid
                                 "in": reply.input_tokens, "out": reply.output_tokens, "ms": reply.latency_ms,
                                 "usd": reply.usd, "route": reply.route})
            if action is not None:
                return action
        return DEFAULT_ACTION
