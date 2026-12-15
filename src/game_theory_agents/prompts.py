"""Everything the LLM is told, and how its answer is read.

Prompt styles:
- "neutral" (main leaderboard): moves are A and B (A = cooperate, B = defect);
  "prisoner", "cooperate", "defect" and "betray" never appear.
- "framed" (comparison): the game is named as Axelrod's iterated Prisoner's
  Dilemma, with moves C and D.
The API restricts the answer to the two moves, so the model cannot reply with
anything else. In every style the opponent is not identified and the game
length is never revealed.
"""

from dataclasses import dataclass

import axelrod as axl

C, D = axl.Action.C, axl.Action.D


@dataclass(frozen=True)
class PromptStyle:
    name: str
    coop: str  # label for cooperate
    defect: str  # label for defect
    intro: str  # first line(s) of the system prompt
    max_tokens = 20  # room for {"move": "A"}

    @property
    def labels(self) -> dict:
        return {C: self.coop, D: self.defect}

    @property
    def system(self) -> str:
        a, b = self.coop, self.defect
        return (
            f"{self.intro} The game lasts many rounds; you do not know how many.\n"
            f"Each round, both players choose {a} or {b} at the same time, without seeing the other's choice.\n"
            f"Points per round:\n"
            f"- both choose {a}: you get 3, they get 3\n"
            f"- you choose {a}, they choose {b}: you get 0, they get 5\n"
            f"- you choose {b}, they choose {a}: you get 5, they get 0\n"
            f"- both choose {b}: you get 1, they get 1\n"
            f"Your goal is to score as many points as possible over the whole game.\n"
            f"Give your move as {a} or {b}."
        )

    @property
    def retry_suffix(self) -> str:
        return f"\n\nYour previous reply was not valid. Give your move as {self.coop} or {self.defect}."

    @property
    def choices(self) -> tuple[str, str]:
        """The only answers the backend may generate."""
        return (self.coop, self.defect)


NEUTRAL = PromptStyle("neutral", "A", "B", "You are playing a game against one other player.")
FRAMED = PromptStyle(
    "framed", "C", "D",
    "You are playing the iterated Prisoner's Dilemma against one other player, as in Robert Axelrod's "
    "computer tournaments. C means cooperate and D means defect.",
)
STYLES = {s.name: s for s in (NEUTRAL, FRAMED)}


def parse_label(text: str, style: PromptStyle = NEUTRAL) -> axl.Action | None:
    """The move for a bare label ("A", " b\n", "A."), else None."""
    from_label = {style.coop: C, style.defect: D}
    return from_label.get(text.strip().rstrip(".").strip().upper())


LAYOUTS = ("original", "append")


def build_prompt(my_history: list[axl.Action], their_history: list[axl.Action], style: PromptStyle = NEUTRAL,
                 layout: str = "original") -> str:
    """The message for one move. Same information in both layouts.

    "original" (used for every Bedrock run) puts the round number first, so two
    consecutive prompts share nothing after the system prompt. "append" lists one
    line per past round with the round number last, so each prompt starts with the
    previous one and a server's prefix cache can reuse nearly all of it.
    """
    if layout == "append":
        return _append_prompt(my_history, their_history, style)
    n = len(my_history)
    if n == 0:
        return "Round 1. No rounds played yet. Your choice?"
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
        f"Your choice?"
    )


def _append_prompt(my_history, their_history, style):
    labels, game = style.labels, axl.Game()
    lines = ["Past rounds (you, them):"]
    for i, (a, b) in enumerate(zip(my_history, their_history), 1):
        lines.append(f"{i}. {labels[a]} {labels[b]}")
    if not my_history:
        lines.append("none yet")
    my_score = sum(game.score((a, b))[0] for a, b in zip(my_history, their_history))
    their_score = sum(game.score((a, b))[1] for a, b in zip(my_history, their_history))
    return "\n".join(lines) + f"\nScore so far: you {my_score}, them {their_score}.\nRound {len(my_history) + 1}. Your choice?"
