# LLMs in Axelrod's Tournament, Served on NVIDIA GPUs — Design

Date: 2026-12-05 · Status: draft for approval · Repo: `artur-bertash/game_theory_agents`

## 1. Intent

Enter LLMs into an Axelrod-style iterated Prisoner's Dilemma tournament against the
original classic strategies, then measure how serving those LLMs on NVIDIA GPUs —
TensorRT-LLM vs vLLM, at FP16 / FP8 / INT4 — changes their **speed**, their **cost**,
and **how they play**.

**Why (the owner's words, condensed):** compare LLM agents against the original
Prisoner's Dilemma solutions, in a project that is credible to AI-infrastructure
companies (NVIDIA, Tenstorrent) and shows AWS on a resume.

**Headline deliverable:** a leaderboard of LLMs vs Tit-for-Tat & co. Behind it: what each
LLM player costs to run, why (profiles), and whether compression changes its play.

## 2. Questions the project answers

**Part 1 — LLMs vs the original strategies**
1. Do LLMs beat Tit-for-Tat?
2. Where does each LLM rank among the classic strategies?
3. Which classic strategy does each LLM play most like?
4. Do stronger models play better (Haiku vs Sonnet vs 8B open model)?
5. Are LLMs nice / retaliatory / forgiving (Axelrod's traits)?
6. Who exploits LLMs, and whom do they exploit (per-opponent results)?
7. Can an LLM faithfully play a strategy it is told to play?

**Part 2 — Does compression change play?**
8. Does FP8 / INT4 change decisions vs FP16, beyond the GPU noise floor?
9. Which decision types flip (cooperate / retaliate / forgive)?
10. Does compression move a model down the leaderboard?
11. Does the quantization method matter (TensorRT-LLM ModelOpt vs vLLM AWQ/FP8)?

**Part 3 — Cost to run, and why**
12. TensorRT-LLM vs vLLM on agent traffic, across load levels.
13. Speedup and cost per decision / per game for FP8 and INT4.
14. Value of prefix-cache reuse for agents that resend growing history.
15. The bottleneck in move-only vs reason-then-move modes (Nsight evidence).
16. Self-hosted vs Bedrock cost per game.

**Tying question:** 17. The cheapest setup that plays as well as full precision.

## 3. Goals, non-goals, anti-goals

**Goals**
- Reproducible Axelrod-style tournament including LLM players.
- Head-to-head TensorRT-LLM vs vLLM × FP16/FP8/INT4 on one model, one GPU, identical settings.
- Behavioral comparison with confidence intervals against a measured noise floor.
- Nsight profiles that explain at least one bottleneck with numbers.
- One-page README with 4 charts, rerunnable by others.

**Non-goals**
- Other games (Ultimatum, Stag Hunt), evolutionary tournaments, human-vs-agent, web UI.
- Custom CUDA kernels (optional extension only).
- Explaining *why* inside the model a decision flips (interpretability).
- Generalizing to all models/GPUs — this is a careful case study.

**Anti-goals (failure even if it "works")**
- A leaderboard demo with no statistically supported result.
- Claims larger than the evidence ("quantization makes AI selfish").
- Default-settings serving presented as optimization work.
- Claiming to have "added" batching/prefix caching that the engines provide out of the box.
- Unfinished comparisons or no write-up.

## 4. Constraints

- **Budget:** ~$40–80 GPU + a few dollars Bedrock. AWS budget alarm `monthly-50usd` exists
  (alerts at 80%, 100%, forecast 100%).
- **Hardware:** 1× NVIDIA L4 (24 GB) via EC2 `g6.2xlarge`; quota is 8 vCPUs → one GPU box at a
  time. H100 optional, not assumed. NVFP4 out of scope (needs Blackwell).
- **Region:** `us-east-2`.
- **Accounts/status (2026-12-05):** Bedrock Claude Haiku 4.5 / Sonnet 4.6 / Opus 4.6 working;
  Nova 2 Lite working. G-instance quota request PENDING. Hugging Face account exists.
- **Time:** ~6–8 weeks part-time.
- **Local dev machine:** Apple M5, 16 GB — small local models only (Ollama).

## 5. Approaches considered

| Approach | Trade-off | Decision |
|---|---|---|
| A. Bedrock-only LLM agents in Docker containers over HTTP (original spec) | Simple AWS story; but only API calls — weak signal for inference/infra roles; container hops add noise | Rejected as the core; Bedrock kept as API baseline |
| B. Serverless (Lambda + DynamoDB) | Cheap, AWS-native; no GPU/inference depth | Rejected |
| C. Bedrock Agents / AgentCore | Built for tool-using multi-step agents; overkill | Rejected |
| **D. One Python codebase: tournament as workload generator + self-hosted vLLM/TensorRT-LLM on an EC2 L4, Bedrock as baseline, Terraform + S3** | Most work, but answers the owner's question *and* gives NVIDIA-relevant evidence | **Chosen** |

Within D, agents are async tasks inside the load generator, not separate containers:
the agents are trivial compute, and container hops would contaminate latency measurements.
Inference servers run in Docker on the GPU box.

## 6. Decided design

### 6.1 Game rules (Axelrod-faithful)
- Payoffs: CC 3/3, DD 1/1, DC 5/0.
- Simultaneous moves; full move history visible; **opponent identity hidden**.
- **Match length random and never revealed to players**; one fixed set of lengths
  (range ~100–200) reused for every pairing for fairness.
- Full round-robin including a match against a copy of itself.
- 5 tournament repetitions minimum (more if the pilot says so).
- Ranking by **average points per round**.

### 6.2 Players
- **Classic (~10):** Tit-for-Tat, Grim Trigger, Pavlov, Tit-for-Two-Tats, Generous TFT,
  Suspicious TFT, Joss, Always Cooperate, Always Defect, Random.
- **LLM, API:** Claude Haiku 4.5, Claude Sonnet 4.6 (Bedrock). Opus 4.6 optional.
- **LLM, self-hosted:** one ~8B open instruct model (default **Qwen3-8B** — no gated access;
  Llama 3.1 8B acceptable) × {vLLM, TensorRT-LLM} × {FP16, FP8, INT4}.
- **Two LLM modes:** *free player* ("maximize your score") is primary; *strategy-following*
  ("play Tit-for-Tat") is a secondary experiment measuring fidelity.
- **Two workload modes:** *move-only* (1 output token; prefill/cache-bound) and
  *reason-then-move* (~100 output tokens; decode/bandwidth-bound).
- **Prompt framing:** neutral wording by default; "prisoner" framing as an optional ablation.
- **Invalid outputs:** one retry, then a fixed default move; every occurrence logged and reported.

### 6.3 Metrics
- Game: avg payoff/round, cooperation rate, retaliation rate P(D | opp D), forgiveness rate,
  first-defection round, strategy-fidelity %, invalid-output rate, nearest classic strategy.
- Behavior: decision **flip rate** and shift in **P(C)** (from token logprobs) on a fixed
  bank of ~5,000 game states replayed identically to every precision.
- Serving: TTFT, decisions/s, end-to-end latency, prefix-cache hit rate, GPU memory,
  DCGM counters, cost per 1,000 decisions and per game.
- Metrics are fixed **before** the main runs.

### 6.4 Run plan
Every run is one full tournament with the classic strategies plus one LLM configuration.

| Run | LLM config | Feeds |
|---|---|---|
| A | Sonnet 4.6 (Bedrock) | Part 1, API cost |
| B | Haiku 4.5 (Bedrock) | Part 1, API cost |
| C | 8B · vLLM · FP16 | Parts 1–3, **behavior reference** |
| C′ | C with different batching | **noise floor** |
| D, E | 8B · vLLM · FP8, INT4 (AWQ) | Parts 1–3 |
| F–H | 8B · TensorRT-LLM · FP16, FP8 (W8A8), INT4 (weight-only) | Parts 1–3 |

Plus a performance sweep: both workload modes × concurrency levels × 6 self-hosted servers.

**Leaderboard construction (builder's call, marked):** each LLM config is scored against the
*fixed* classic field plus a copy of itself, so every LLM's score is comparable across runs and
can be inserted into the classic-only leaderboard. LLM-vs-LLM matches are an optional extra run.

**Bedrock limits (builder's call, marked):** Bedrock returns no token logprobs and no sampling
seed, so the state-bank probability test and seeded reproducibility apply to self-hosted models
only. Bedrock runs are reported with plain bootstrap CIs.

### 6.5 Statistics
- 20-game pilot first → measure variance → choose N (target ~100 games per opponent per config).
- Bootstrap 95% CIs (resampling whole games, not individual moves).
- Paired tests: Wilcoxon (game payoffs, shared seeds), McNemar (decision flips).
- Holm correction across metrics.
- Every behavioral claim reported against the FP16-vs-FP16 noise floor.
- Randomness: seeded sampling per game index; temperature fixed per experiment (recorded).
  Note the trap: temperature 0 vs deterministic opponents makes N games identical.

### 6.6 Architecture
```
game/       rules, classic strategies, tournament runner (Axelrod rules)
players/    LLM player → model client (Bedrock | OpenAI-compatible: vLLM, TRT-LLM, Ollama)
serving/    Dockerfiles/compose + engine build scripts (vLLM, TensorRT-LLM, quantization)
bench/      async load generator, server metrics, Nsight capture
analysis/   leaderboard, flip rate, CIs, charts (notebook)
infra/      Terraform: EC2 g6.2xlarge (Deep Learning AMI), S3 bucket, IAM role
```
- Local: Mac runs the tournament against Bedrock and Ollama.
- AWS: one EC2 L4 box runs load generator + one server under test at a time; results and
  profiles → S3. Terraform `apply` per session, `destroy` after.
- Storage: S3 (Parquet/JSON). DynamoDB dropped (not needed for analysis).

### 6.7 Tooling
Python 3.12+ (async), uv, Bedrock (boto3), vLLM, TensorRT-LLM (engines built by the owner),
NVIDIA ModelOpt, AWQ, Docker, Nsight Systems/Compute, DCGM, Terraform, S3, pandas, SciPy,
matplotlib, Jupyter.

### 6.8 Phases
| # | Phase | Where | Done when |
|---|---|---|---|
| 0 | Game engine, classic strategies, tournament runner, model client, tests | Mac | Classic-only tournament reproduces Axelrod's qualitative result (TFT near top) |
| 1 | Bedrock LLM players; Part-1 leaderboard with Haiku/Sonnet | Mac | First leaderboard with CIs |
| 2 | Terraform GPU box; vLLM FP16 baseline; noise floor; pilot → N | L4 | Baseline + chosen N |
| 3 | Build TensorRT-LLM engines + vLLM quantized configs | L4 | 6 servers, documented recipes |
| 4 | Performance sweep (2 modes × concurrency × 6 servers) | L4 | Perf tables |
| 5 | Nsight profiles; explain one bottleneck | L4 | Paragraph + profile excerpt |
| 6 | Behavior study (state bank + seeded games) | L4 | Flip rates + payoff diffs with CIs |
| 7 | README, 4 charts, limitations | — | Shareable repo |
| opt | H100 run; small custom CUDA kernel/TRT plugin | H100 | Extra signal |

## 7. Left to the builder
- Exact match-length set and seeds; exact concurrency levels in the sweep.
- Prompt wording (within "neutral framing, opponent hidden, length hidden").
- Choice between Qwen3-8B and Llama 3.1 8B if Qwen has a blocking issue.
- File formats, code structure inside each folder, test framework.
- Which 2–3 runs get Nsight Compute deep-dives.
- The temperature value used for seeded game runs.

## 8. What the results will not show
- That results generalize beyond this model, game, prompt, and GPU.
- Why the model internally changes a decision.
- CUDA-kernel-level skill (unless the optional extension is done).
