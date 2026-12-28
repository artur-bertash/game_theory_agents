# game_theory_agents

This project is about [game theory](https://en.wikipedia.org/wiki/Game_theory). [*The Selfish Gene*](https://en.wikipedia.org/wiki/The_Selfish_Gene) by Richard Dawkins is one of the most influential books in my life.

**When you shrink and speed up an LLM for serving, does it still make the same decisions (cooperate or defect)? Which models are nicer?**

## Results (so far)

Qwen3-8B plays Axelrod's second tournament (1980) against the 63 original Fortran strategies, served with vLLM on AWS GPUs (A10G / L4). Every precision is compared on the same 46,381 game situations against a noise floor (the same model measured twice).

| | Cooperation | Points / move | Rank of 64 | Decisions / s |
|---|---|---|---|---|
| bf16 | 30.8% | 1.70 | 62 | 28.6 |
| FP8 | 34.0% | 1.69 | 62 | 26.6 |
| **INT4 (AWQ)** | **67.6%** | **2.27** | **54** | 31.1 |
| Claude Haiku (reference) | 82.6% | 2.74 | 16 | — |

- **4-bit changes the strategy, not just accuracy.** Same situations: noise floor −0.01 points, float16 +0.7, FP8 +3.0, **INT4 +31.4** (preferred move flips in 61%). It holds for two 4-bit methods (AWQ, plain rounding +20), two model sizes (Qwen3-4B: +29.7), and outside vLLM (AWQ weights in plain PyTorch: 62% vs 61% in vLLM).
- **It can't be engineered away cheaply.** Keeping the most sensitive layers at 8-bit does no better than random choices; 24 random 4/8-bit mixes all shift toward cooperation, by 1 to 36 points.
- **Serving speed: 15×** (3 → 45 decisions/s on one A10G) from batching, prefix caching and one-token answers. Nsight: GPU busy 98–99.9%, GEMMs ~93% of time.
- **The decision is readable inside the model.** A linear probe predicts it with R² 0.80 at layer 22 of 36; steering along the "opponent defected" direction at layer 24 drives cooperation from 31% to under 1%.

All numbers: `results/findings.json` (`uv run python scripts/findings.py`). GPU spend: $15.57.
