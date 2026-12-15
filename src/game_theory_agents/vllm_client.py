"""Client for our own model served by `vllm serve`. Same `ask` as the Bedrock client,
plus `lean`: the model's probability of each move, read from log-probabilities."""

import json
import math
import re
import time

import urllib3

from game_theory_agents.bedrock import Reply


class VLLMClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # one connection per game in flight, so the server can batch them
        self._http = urllib3.PoolManager(maxsize=128, block=True, timeout=urllib3.Timeout(connect=10, read=600))

    def _chat(self, prompt: str, system: str | None, **extra) -> dict:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        body = {"model": self.model, "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False}, **extra}  # Qwen3: answer directly
        r = self._http.request("POST", self.base_url + "/v1/chat/completions", body=json.dumps(body),
                               headers={"Content-Type": "application/json"})
        if r.status != 200:
            raise RuntimeError(f"vLLM {r.status}: {r.data[:300]!r}")
        return json.loads(r.data)

    def ask(self, prompt: str, system: str | None = None, max_tokens: int = 5, temperature: float = 0.0,
            choices: tuple[str, ...] | None = None) -> Reply:
        extra = {"structured_outputs": {"choice": list(choices)}} if choices else {}  # only these answers
        t0 = time.perf_counter()
        out = self._chat(prompt, system, max_tokens=max_tokens, temperature=temperature, **extra)
        return Reply(text=out["choices"][0]["message"]["content"] or "",
                     input_tokens=out["usage"]["prompt_tokens"], output_tokens=out["usage"]["completion_tokens"],
                     latency_ms=round((time.perf_counter() - t0) * 1000), usd=0.0, route=self.model)

    def lean(self, prompt: str, system: str | None, choices: tuple[str, str]) -> dict[str, float] | None:
        """P(each choice) as the first answer token, renormalized over the choices; None if neither is in the
        top 20. vLLM returns raw log-probabilities by default, so no A/B restriction distorts them.
        (Checked with Qwen3's tokenizer: "A" and "B" are single tokens and come right after the chat template.)"""
        out = self._chat(prompt, system, max_tokens=1, temperature=0.0, logprobs=True, top_logprobs=20)
        top = {e["token"]: e["logprob"] for e in out["choices"][0]["logprobs"]["content"][0]["top_logprobs"]}
        probs = {c: math.exp(top[c]) if c in top else 0.0 for c in choices}
        total = sum(probs.values())
        return {c: p / total for c, p in probs.items()} if total else None

    def counters(self) -> dict[str, float]:
        """Prefix-cache and preemption counters from the server's /metrics."""
        text = self._http.request("GET", self.base_url + "/metrics").data.decode()
        found = {}
        for name in ("prefix_cache_queries", "prefix_cache_hits", "num_preemptions"):
            values = re.findall(rf"^vllm:{name}(?:_total)?(?:{{[^}}]*}})? ([0-9.e+]+)$", text, re.M)
            found[name] = sum(map(float, values))
        return found
