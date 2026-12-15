"""Client for a model we serve ourselves with `vllm serve` (OpenAI-compatible HTTP API).

Same interface as the Bedrock client (`ask` -> Reply), so the tournament code
does not change. Plus `lean`: the model's probability of each move in one
situation, read from token log-probabilities instead of sampling a move.
"""

import json
import math
import time

import urllib3

from game_theory_agents.bedrock import Reply


class VLLMClient:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model
        # thread-safe; one connection per concurrent game so requests batch on the server
        self._http = urllib3.PoolManager(maxsize=128, block=True,
                                         retries=urllib3.Retry(total=5, backoff_factor=0.5, allowed_methods=None),
                                         timeout=urllib3.Timeout(connect=10, read=600))
        self._token_ids: dict[str, int] = {}

    def _post(self, path: str, body: dict) -> dict:
        r = self._http.request("POST", self.base_url + path, body=json.dumps(body),
                               headers={"Content-Type": "application/json"})
        if r.status != 200:
            raise RuntimeError(f"vLLM {path} {r.status}: {r.data[:300]!r}")
        return json.loads(r.data)

    def _chat(self, prompt: str, system: str | None) -> dict:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return {"model": self.model, "messages": messages,
                "chat_template_kwargs": {"enable_thinking": False}}  # Qwen3: answer directly, no <think>

    def ask(self, prompt: str, system: str | None = None, max_tokens: int = 5, temperature: float = 0.0,
            choices: tuple[str, ...] | None = None) -> Reply:
        body = {**self._chat(prompt, system), "max_tokens": max_tokens, "temperature": temperature}
        if choices:
            body["structured_outputs"] = {"choice": list(choices)}  # can only generate one of these
        t0 = time.perf_counter()
        out = self._post("/v1/chat/completions", body)
        usage = out["usage"]
        return Reply(text=out["choices"][0]["message"]["content"] or "",
                     input_tokens=usage["prompt_tokens"], output_tokens=usage["completion_tokens"],
                     latency_ms=round((time.perf_counter() - t0) * 1000), usd=0.0, route=self.model)

    def _token_id(self, label: str) -> int:
        if label not in self._token_ids:
            ids = self._post("/tokenize", {"model": self.model, "prompt": label, "add_special_tokens": False})["tokens"]
            if len(ids) != 1:
                raise ValueError(f"{label!r} is not a single token: {ids}")
            self._token_ids[label] = ids[0]
        return self._token_ids[label]

    def lean(self, prompt: str, system: str | None, choices: tuple[str, str]) -> dict[str, float] | None:
        """P(each choice) for the first answer token, renormalized over the choices.

        Uses the raw model distribution (vLLM's default logprobs mode), so the
        A/B restriction used in games does not distort it. None if neither
        choice is among the top 20 tokens.
        """
        body = {**self._chat(prompt, system), "max_tokens": 1, "temperature": 0.0,
                "logprobs": True, "top_logprobs": 20}
        top = self._post("/v1/chat/completions", body)["choices"][0]["logprobs"]["content"][0]["top_logprobs"]
        by_id = {}
        for entry in top:
            tid = entry.get("token_id")
            if tid is None and str(entry.get("token", "")).startswith("token_id:"):
                tid = int(entry["token"].split(":", 1)[1])
            if tid is not None:
                by_id[tid] = entry["logprob"]
        by_text = {e.get("token"): e["logprob"] for e in top}
        probs = {}
        for c in choices:
            lp = by_id.get(self._token_id(c)) if by_id else by_text.get(c)
            probs[c] = math.exp(lp) if lp is not None and lp > -1000 else 0.0
        total = sum(probs.values())
        return {c: p / total for c, p in probs.items()} if total else None

    def metrics(self) -> dict[str, float]:
        """Counters from the server's Prometheus endpoint (e.g. prefix-cache hits)."""
        r = self._http.request("GET", self.base_url + "/metrics")
        values = {}
        for line in r.data.decode().splitlines():
            if line.startswith("vllm:") and " " in line:
                name, value = line.rsplit(" ", 1)
                name = name.split("{", 1)[0]
                try:
                    values[name] = values.get(name, 0.0) + float(value)
                except ValueError:
                    pass
        return values
