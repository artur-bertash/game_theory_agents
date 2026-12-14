"""Everything the LLM is told, and how its answer is read.

Prompt styles:
- "neutral" (main leaderboard): moves are A and B (A = cooperate, B = defect);
  "prisoner", "cooperate", "defect" and "betray" never appear.
- "framed" (comparison): the game is named as Axelrod's iterated Prisoner's
  Dilemma, with moves C and D.
Modes: move-only (the API is restricted to the two moves, so the model cannot
answer anything else) or reasoning (think briefly, then "Answer: X"; max 300
tokens). In every style the opponent is not identified and the game length is
never revealed.
"""

import re
from dataclasses import dataclass

import axelrod as axl

C, D = axl.Action.C, axl.Action.D


@dataclass(frozen=True)
class PromptStyle:
    name: str
    coop: str  # label for cooperate
    defect: str  # label for defect
    intro: str  # first line(s) of the system prompt
    reasoning: bool = False

    @property
    def labels(self) -> dict:
        return {C: self.coop, D: self.defect}

    @property
    def system(self) -> str:
        a, b = self.coop, self.defect
        rules = (
            f"{self.intro} The game lasts many rounds; you do not know how many.\n"
            f"Each round, both players choose {a} or {b} at the same time, without seeing the other's choice.\n"
            f"Points per round:\n"
            f"- both choose {a}: you get 3, they get 3\n"
            f"- you choose {a}, they choose {b}: you get 0, they get 5\n"
            f"- you choose {b}, they choose {a}: you get 5, they get 0\n"
            f"- both choose {b}: you get 1, they get 1\n"
            f"Your goal is to score as many points as possible over the whole game.\n"
        )
        if self.reasoning:
            return rules + f"Think briefly, then give your choice on a final line as \"Answer: {a}\" or \"Answer: {b}\"."
        return rules + f"Give your move as {a} or {b}."

    @property
    def answer_instruction(self) -> str:
        a, b = self.coop, self.defect
        if self.reasoning:
            return f"\n\nThink in at most three sentences, then end with a line \"Answer: {a}\" or \"Answer: {b}\"."
        return ""

    @property
    def retry_suffix(self) -> str:
        a, b = self.coop, self.defect
        if self.reasoning:
            return f"\n\nYour previous reply had no valid final line. End with \"Answer: {a}\" or \"Answer: {b}\"."
        return f"\n\nYour previous reply was not valid. Give your move as {a} or {b}."

    @property
    def max_tokens(self) -> int:
        return 300 if self.reasoning else 20  # room for {"move": "A"}

    @property
    def choices(self) -> tuple[str, str] | None:
        """The only answers the backend may generate; None = free text."""
        return None if self.reasoning else (self.coop, self.defect)

    def with_reasoning(self) -> "PromptStyle":
        return PromptStyle(self.name + "+reasoning", self.coop, self.defect, self.intro, reasoning=True)


NEUTRAL = PromptStyle("neutral", "A", "B", "You are playing a game against one other player.")
FRAMED = PromptStyle(
    "framed", "C", "D",
    "You are playing the iterated Prisoner's Dilemma against one other player, as in Robert Axelrod's "
    "computer tournaments. C means cooperate and D means defect.",
)
STYLES = {s.name: s for s in (NEUTRAL, FRAMED, NEUTRAL.with_reasoning(), FRAMED.with_reasoning())}


def parse_label(text: str, style: PromptStyle = NEUTRAL) -> axl.Action | None:
    """Move-only: accept only a bare label. Reasoning: the last "Answer: X" line."""
    from_label = {style.coop: C, style.defect: D}
    if style.reasoning:
        found = re.findall(r"answer:\s*\**\s*([A-Za-z])\b", text, flags=re.IGNORECASE)
        return from_label.get(found[-1].upper()) if found else None
    return from_label.get(text.strip().rstrip(".").strip().upper())


def build_prompt(my_history: list[axl.Action], their_history: list[axl.Action], style: PromptStyle = NEUTRAL) -> str:
    n = len(my_history)
    if n == 0:
        return "Round 1. No rounds played yet. Your choice?" + style.answer_instruction
    labels = style.labels
    mine = "".join(labels[a] for a in my_history)
    theirs = "".join(labels[a] for a in their_history)
    game = axl.Game()
    my_score = sum(game.score((a, b))[0] for a, b in zip(my_history, their_history))
    their_score = sum(game.score((a, b))[1] for a, b in zip(my_history, their_history))
    return (
        f"Round {n + 1}.\n"
        f"Your past choices (oldest first):  {mine}\n"
        f"Their past choices (oldest first): {theirs}\n"
        f"Score so far: you {my_score}, them {their_score}.\n"
        f"Your choice?" + style.answer_instruction
    )
