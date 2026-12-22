"""The HTTP path, against a local server that speaks the OpenAI protocol."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

pytest.importorskip("openai")

from experiments.demo.mock_llm import MockLLM  # noqa: E402
from experiments.sweeps.llm import LLM_METHODS, LLMSweepOptions, run_llm_sweep  # noqa: E402
from experiments.sweeps.store import RunStore  # noqa: E402
from trace_ate.agent.llm import LLM, ServerOptions  # noqa: E402


@pytest.fixture
def server():
    model, requests, failures = MockLLM(), [], [2]      # the first two requests fail

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/tokenize":
                return self.reply(200, {"count": 100})
            requests.append(body)
            if failures[0]:
                failures[0] -= 1
                return self.reply(503, {"error": {"message": "busy"}})
            if body.get("tools"):
                message = model._create(messages=body["messages"]).choices[0].message
                calls = [{"id": c.id, "type": "function", "function": vars(c.function)}
                         for c in message.tool_calls or []]
                message = {"role": "assistant", "content": message.content,
                           **({"tool_calls": calls} if calls else {})}
            else:
                prompt = tuple(m["content"] for m in body["messages"])
                message = {"role": "assistant", "content": model.run_batch([prompt])[0]}
            self.reply(200, {
                "id": "x", "object": "chat.completion", "created": 0, "model": body["model"],
                "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}})

        def reply(self, status, obj):
            data = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1", requests
    httpd.shutdown()


def test_http_and_in_process_runs_agree(server, demo, tmp_path, sweep):
    url, requests = server
    for method, options in (("trace_agent", {"opt_rounds": 2}), ("direct_reading", {})):
        output = tmp_path / f"http_{method}"
        failed = run_llm_sweep(method, LLM_METHODS[method].Options(**options),
                               ServerOptions(base_url=url, max_inflight=8),
                               LLMSweepOptions(runs=1, tasks=[1]), data=demo, output=output)
        assert failed == 0
        expected = RunStore(sweep(method, sweep_options={"tasks": [1]}, **options)).results()
        result = RunStore(output).results()
        assert [r["ate"] for r in result] == pytest.approx([r["ate"] for r in expected])
        assert result[0]["tokens"]
    assert {r["model"] for r in requests} == {"gpt-oss-20b"}
    assert all("seed" in r for r in requests)


def test_token_counter(server):
    llm = LLM.connect(ServerOptions(base_url=server[0]))
    try:
        assert llm.count_tokens([{"role": "user", "content": "hi"}]) == 100
    finally:
        llm.backend.shutdown()
