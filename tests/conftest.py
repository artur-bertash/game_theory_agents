"""A fake model for tests: no AWS calls."""

import pytest

from game_theory_agents.bedrock import Reply


class ScriptedBackend:
    """Replies from a fixed list, cycling. Raises on call number `fail_on_call` (1-based)."""

    def __init__(self, replies=("A",), fail_on_call: int | None = None):
        self.replies, self.fail_on_call = list(replies), fail_on_call
        self.prompts, self.choices = [], []

    @property
    def calls(self) -> int:
        return len(self.prompts)

    def ask(self, prompt, system, max_tokens, temperature, choices):
        self.prompts.append(prompt)
        self.choices.append(choices)
        if self.calls == self.fail_on_call:
            raise ConnectionError("network down")
        text = self.replies[(self.calls - 1) % len(self.replies)]
        return Reply(text, input_tokens=10, output_tokens=1, latency_ms=1, usd=0.001, route="fake")


@pytest.fixture
def scripted():
    return ScriptedBackend



class FakeVLLM:
    """A stand-in for `vllm serve` on localhost: answers like the real API, records every request."""

    def __init__(self, reply="A", p_coop=0.9):
        import json
        import math
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, data: bytes):
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # /metrics: counters grow with each request
                n = len(fake.requests)
                self._send(f'vllm:prefix_cache_queries_total{{model="m"}} {10.0 * n}\n'
                           f'vllm:prefix_cache_hits_total{{model="m"}} {8.0 * n}\n'
                           f'vllm:num_preemptions_total{{model="m"}} 0.0\n'.encode())

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(body)
                choice = {"message": {"content": json.dumps({"move": reply}) if "json" in body.get("structured_outputs", {}) else reply}}
                if body.get("logprobs"):  # half the mass on another token, to check renormalizing
                    top = [("A", p_coop / 2), ("B", (1 - p_coop) / 2), (" ", 0.5)]
                    choice["logprobs"] = {"content": [{"top_logprobs": [
                        {"token": t, "logprob": math.log(p)} for t, p in top]}]}
                self._send(json.dumps({"choices": [choice],
                                       "usage": {"prompt_tokens": 100, "completion_tokens": 1}}).encode())

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def fake_vllm():
    servers = []

    def start(**kwargs):
        servers.append(FakeVLLM(**kwargs))
        return servers[-1]
    yield start
    for s in servers:
        s.server.shutdown()
