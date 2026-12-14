"""An LLM that plays in axelrod tournaments next to the original strategies."""

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import axelrod as axl

from game_theory_agents.prompts import STYLES, build_prompt, parse_label

C, D = axl.Action.C, axl.Action.D
DEFAULT_ACTION = C  # used only if both attempts are invalid; every use is logged


class Backend(Protocol):
    model_id: str

    def ask(self, prompt: str, system: str | None, max_tokens: int, temperature: float,
            choices: tuple[str, ...] | None): ...


@dataclass
class MoveLog:
    """Shared, thread-safe sink for per-move records (JSONL) and running totals."""

    path: Path | None = None
    calls: int = 0
    invalid: int = 0
    defaults: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def record(self, row: dict, reply=None, cost: float = 0.0) -> None:
        with self._lock:
            if reply is not None:
                self.calls += 1
                self.input_tokens += reply.input_tokens
                self.output_tokens += reply.output_tokens
                self.cost_usd += cost
            if self.path is not None:
                with self.path.open("a") as f:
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
        backend: Backend,
        label: str = "LLM",
        temperature: float = 1.0,
        log: MoveLog | None = None,
        style: str = "neutral",
    ):
        super().__init__()
        self.backend = backend
        self.label = label
        self.temperature = temperature
        self.log = log if log is not None else MoveLog()
        self.style = STYLES[style]

    def __repr__(self) -> str:
        return self.label

    def _ask(self, prompt: str):
        reply = self.backend.ask(
            prompt, system=self.style.system, max_tokens=self.style.max_tokens, temperature=self.temperature,
            choices=self.style.choices,
        )
        return reply, reply.usd

    def strategy(self, opponent: axl.Player) -> axl.Action:
        style = self.style
        prompt = build_prompt(list(self.history), list(opponent.history), style)
        base = {"player": self.label, "style": style.name, "opponent": str(opponent),
                "round": len(self.history) + 1, "t": time.time()}
        for attempt in (0, 1):
            reply, cost = self._ask(prompt if attempt == 0 else prompt + style.retry_suffix)
            action = parse_label(reply.text, style)
            self.log.record(
                {**base, "attempt": attempt, "reply": reply.text,
                 "action": {C: "C", D: "D"}.get(action),
                 "in": reply.input_tokens, "out": reply.output_tokens, "ms": reply.latency_ms, "usd": cost,
                 "route": reply.route},
                reply,
                cost,
            )
            if action is not None:
                return action
            with self.log._lock:
                self.log.invalid += 1
        with self.log._lock:
            self.log.defaults += 1
        return DEFAULT_ACTION
