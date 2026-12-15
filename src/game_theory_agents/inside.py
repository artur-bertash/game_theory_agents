"""Look inside an open model while it plays: its A-vs-B decision and the hidden states behind it.

Runs a Hugging Face model locally (Apple GPU via MPS, or CUDA). For each game
situation it builds exactly the prompt the tournament uses (neutral style, chat
template with thinking off) and reads, at the last position:
- the decision margin: logit(A) - logit(B); P(cooperate) = sigmoid(margin)

The answer is started for the model as '{"move": "', the JSON format Haiku was
forced into, so the next token is where the model really decides. (Without it,
Qwen3 puts ~1e-7 of its probability on A or B: it wants to write prose first.)
- optionally the residual stream after every layer (for probes and steering)
"""

import axelrod as axl
import torch

from game_theory_agents.prompts import NEUTRAL, build_prompt

ACTION = {"C": axl.Action.C, "D": axl.Action.D}
PREFILL = '{"move": "'


def device() -> str:
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def load(name: str, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"  # so the last position is the answer position for every row
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device()).eval()
    return model, tok


def prompt_text(tok, mine: str, theirs: str, layout: str = "original") -> str:
    user = build_prompt([ACTION[a] for a in mine], [ACTION[a] for a in theirs], NEUTRAL, layout)
    messages = [{"role": "system", "content": NEUTRAL.system}, {"role": "user", "content": user},
                {"role": "assistant", "content": PREFILL}]
    return tok.apply_chat_template(messages, tokenize=False, continue_final_message=True, enable_thinking=False)


def choice_ids(tok) -> tuple[int, int]:
    ids = [tok.encode(c, add_special_tokens=False) for c in NEUTRAL.choices]
    assert all(len(i) == 1 for i in ids), ids
    return ids[0][0], ids[1][0]


@torch.no_grad()
def margins(model, tok, situations: list[dict], batch: int = 8, hidden: bool = False, mass: list | None = None):
    """Decision margin per situation; with hidden=True also the last-position residual stream,
    shape (situations, layers + 1, width), on the CPU in float32. If `mass` is a list, the
    probability the model puts on A or B (vs any other token) is appended to it per situation."""
    a, b = choice_ids(tok)
    out_m, out_h = [], []
    for i in range(0, len(situations), batch):
        texts = [prompt_text(tok, s["mine"], s["theirs"]) for s in situations[i:i + batch]]
        enc = tok(texts, return_tensors="pt", padding=True).to(model.device)
        res = model(**enc, output_hidden_states=hidden, logits_to_keep=1)  # only the answer position: full logits are GBs
        last = res.logits[:, -1].float()
        out_m.append((last[:, a] - last[:, b]).cpu())
        if mass is not None:
            mass.extend(torch.softmax(last, -1)[:, [a, b]].sum(-1).cpu().tolist())
        if hidden:
            out_h.append(torch.stack([h[:, -1].float().cpu() for h in res.hidden_states], dim=1))
    m = torch.cat(out_m)
    return (m, torch.cat(out_h)) if hidden else m
