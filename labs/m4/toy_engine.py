"""A toy engine: the scheduler you completed, behind an HTTP server and a metrics page.

It answers POST /v1/completions with canned words and publishes /metrics with the same
metric names as vLLM, so you can practise reading them on a laptop. It is NOT vLLM: the
numbers come from your toy scheduler, and a round lasts a fixed time (--round-ms).
Read no speed from it.

  uv run python m4/toy_engine.py --kv-blocks 12
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from metrics_page import parse_metrics  # noqa: F401  (also used by the tests)
from toy_scheduler import Request, Scheduler

MODEL = "small"


class Handle:
    def __init__(self, req, prompt_tokens):
        self.req = req
        self.done = threading.Event()
        self.t_submit = time.monotonic()
        self.t_first = None
        self.t_done = None

    def result(self):
        r = self.req
        return {
            "id": r.id, "object": "text_completion", "model": MODEL,
            "choices": [{"index": 0, "text": " word" * r.generated, "finish_reason": "length"}],
            "usage": {"prompt_tokens": r.prompt_len, "completion_tokens": r.generated,
                      "total_tokens": r.prompt_len + r.generated},
            "toy": {"first_token_round": r.first_token_round, "finish_round": r.finish_round,
                    "preemptions": r.preemptions,
                    "ttft_ms": round(((self.t_first or self.t_submit) - self.t_submit) * 1000, 1)},
        }


class EngineCore:
    def __init__(self, sched: Scheduler):
        self.sched = sched
        self.lock = threading.Lock()
        self.handles: dict[str, Handle] = {}
        self.count = 0

    def submit(self, prompt: str, max_tokens: int) -> Handle:
        words = tuple(prompt.split()) or ("hi",)
        with self.lock:
            self.count += 1
            req = Request(f"cmpl-{self.count}", len(words), max(1, max_tokens),
                          arrival=self.sched.round_no + 1, prompt=words)
            h = Handle(req, len(words))
            self.handles[req.id] = h
            self.sched.add(req)
            return h

    def tick(self):
        """One round, if there is anything to do."""
        with self.lock:
            if self.sched.idle():
                return
            self.sched.step()
            now = time.monotonic()
            for h in self.handles.values():
                r = h.req
                if h.t_first is None and r.first_token_round is not None:
                    h.t_first = now
                if r.status == "finished" and not h.done.is_set():
                    h.t_done = now
                    h.done.set()

    def metrics_text(self) -> str:
        with self.lock:
            s = self.sched
            usage = s.blocks_used / s.kv_blocks if s.kv_blocks else 0.0
            rows = [
                ("vllm:num_requests_running", "gauge", "Number of requests in model execution batches.", float(len(s.running))),
                ("vllm:num_requests_waiting", "gauge", "Number of requests waiting to be processed.", float(len(s.waiting))),
                ("vllm:kv_cache_usage_perc", "gauge", "KV-cache usage. 1 means 100 percent usage.", usage),
                ("vllm:num_preemptions", "counter", "Cumulative number of preemption from the engine.", float(s.preemptions)),
                ("vllm:prefix_cache_queries", "counter", "Prefix cache queries, in terms of number of queried tokens.", float(s.prefix_queries)),
                ("vllm:prefix_cache_hits", "counter", "Prefix cache hits, in terms of number of cached tokens.", float(s.prefix_hits)),
            ]
        out = []
        for name, kind, doc, val in rows:
            shown = name + "_total" if kind == "counter" else name
            out += [f"# HELP {shown} {doc}", f"# TYPE {shown} {kind}",
                    f'{shown}{{engine="0",model_name="{MODEL}"}} {val}']
        return "\n".join(out) + "\n"


def make_server(core: EngineCore, host: str, port: int, round_ms: int) -> ThreadingHTTPServer:
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else body.encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, b"", "text/plain")
            elif self.path == "/metrics":
                self._send(200, core.metrics_text(), "text/plain; version=0.0.4")
            elif self.path == "/v1/models":
                self._send(200, json.dumps({"object": "list", "data": [{"id": MODEL, "object": "model"}]}))
            else:
                self._send(404, json.dumps({"error": {"message": "not found", "type": "NotFoundError", "param": None, "code": 404}}))

        def do_POST(self):
            if self.path != "/v1/completions":
                return self._send(404, json.dumps({"error": {"message": "not found", "type": "NotFoundError", "param": None, "code": 404}}))
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            h = core.submit(str(body.get("prompt", "")), int(body.get("max_tokens", 16)))
            if body.get("stream"):
                return self._stream(h)
            h.done.wait(timeout=120)
            self._send(200, json.dumps(h.result()))

        def _stream(self, h):
            """Server-sent events: one event per answer token, then [DONE]."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            sent = 0
            while True:
                done = h.done.is_set()
                made = h.req.generated
                for _ in range(sent, made):
                    ev = {"id": h.req.id, "object": "text_completion",
                          "choices": [{"index": 0, "text": " word", "finish_reason": None}]}
                    self.wfile.write(f"data: {json.dumps(ev)}\n\n".encode())
                sent = made
                self.wfile.flush()
                if done:
                    break
                time.sleep(0.01)
            end = {"id": h.req.id, "object": "text_completion",
                   "choices": [{"index": 0, "text": "", "finish_reason": "length"}]}
            self.wfile.write(f"data: {json.dumps(end)}\n\ndata: [DONE]\n\n".encode())
            self.wfile.flush()

    srv = ThreadingHTTPServer((host, port), H)
    srv.daemon_threads = True

    def rounds():
        while True:
            time.sleep(round_ms / 1000)
            core.tick()

    threading.Thread(target=rounds, daemon=True).start()
    return srv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seats", type=int, default=3, help="like --max-num-seqs")
    ap.add_argument("--budget", type=int, default=64, help="like --max-num-batched-tokens")
    ap.add_argument("--kv-blocks", type=int, default=12, help="the size of the KV pool, in blocks")
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--round-ms", type=int, default=300)
    a = ap.parse_args()
    core = EngineCore(Scheduler(seats=a.seats, token_budget=a.budget, kv_blocks=a.kv_blocks, block_size=a.block_size))
    srv = make_server(core, a.host, a.port, a.round_ms)
    print(f"toy engine on http://{a.host}:{srv.server_address[1]} (seats {a.seats}, token budget {a.budget}, "
          f"kv blocks {a.kv_blocks} of {a.block_size} tokens; a round lasts {a.round_ms} ms: read no speed from it)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
