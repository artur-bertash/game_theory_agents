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

    def __init__(self, reply="A", p_coop=0.9, token_ids_as_text=False):
        import json
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.requests, self.reply, self.p_coop = [], reply, p_coop
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, payload, text=False):
                data = payload.encode() if text else json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                n = len(fake.requests)
                self._send(f"# HELP x\nvllm:prefix_cache_queries_total{{model=\"m\"}} {10.0 * n}\n"
                           f"vllm:prefix_cache_hits_total{{model=\"m\"}} {8.0 * n}\n", text=True)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append((self.path, body))
                if self.path == "/tokenize":
                    return self._send({"tokens": [ord(body["prompt"])]})  # "A" -> 65, "B" -> 66
                import math
                choice = {"message": {"content": fake.reply}}
                if body.get("logprobs"):
                    def entry(tid, p):
                        return ({"token": f"token_id:{tid}"} if token_ids_as_text else {"token": chr(tid), "token_id": tid}) \
                            | {"logprob": math.log(p)}
                    choice["logprobs"] = {"content": [{"top_logprobs": [
                        entry(65, fake.p_coop * 0.5), entry(66, (1 - fake.p_coop) * 0.5), entry(32, 0.5)]}]}
                self._send({"choices": [choice], "usage": {"prompt_tokens": 100, "completion_tokens": 1}})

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
