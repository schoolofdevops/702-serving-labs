#!/usr/bin/env python3
"""A small deterministic mock of an OpenAI-style streaming chat server.

It is a correctness fixture. It lets you build and test a client without a GPU.
It is NOT a timing source: its delays are fixed numbers that say nothing about a
real engine, so never read a latency from it.

What it does:
  POST /v1/chat/completions   chat format, with or without "stream": true (SSE),
                              a usage block, optional logprobs, max_tokens limits,
                              response_format json_schema, an optional reasoning field
  POST /v1/completions        completion format: a prompt in, "text" out
  GET  /v1/models, /health    the same paths a real server answers
  GET  /metrics               one gauge named like vLLM's running-requests metric
  GET  /mock/stats            how many requests ran, finished, failed or were cancelled
A fault you cannot cause on demand on a real server is switched on with the request
header X-Mock-Fault: bad-schema, http500, midstream-error or stall.
A "token" here is one whitespace-separated word. The reply is the same canned
text every time, so tests can compare runs.

Python standard library only. Binds to 127.0.0.1 unless told otherwise.
"""
import argparse
import json
import socketserver
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CANNED = (
    "This is a canned reply from the mock server. It is the same on every run, "
    "so a test can compare two runs. It carries no latency information at all."
).split()
REASONING = "I will answer briefly and plainly.".split()
JSON_OK = '{ "category": "delivery", "urgent": true }'.split()
JSON_BAD = '{ "category": "refund", "urgent": "yes" }'.split()
FAULTS = {"bad-schema", "http500", "midstream-error", "stall"}
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def count_tokens(text: str) -> int:
    """The mock counts words. A real tokenizer counts differently."""
    return len(text.split())


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockServer:
    def __init__(self, host="127.0.0.1", port=8000, served_model_name="small",
                 event_delay_ms=0, first_event_tokens=1, max_model_len=4096,
                 max_output_tokens=None, reasoning_field=None, stall_ms=5000):
        self.host = host
        self.served_model_name = served_model_name
        self.event_delay_ms = event_delay_ms
        self.first_event_tokens = max(1, first_event_tokens)
        self.max_model_len = max_model_len
        self.max_output_tokens = max_output_tokens
        self.reasoning_field = reasoning_field  # None, "reasoning" or "reasoning_content"
        self.stall_ms = stall_ms
        self._lock = threading.Lock()
        self._stats = {"total": 0, "running": 0, "completed": 0, "cancelled": 0, "rejected": 0,
                       "failed": 0}
        self._httpd = _Server((host, port), self._handler())
        self.port = self._httpd.server_address[1]
        self._thread = None

    # -- bookkeeping ------------------------------------------------------
    def stats(self):
        with self._lock:
            return dict(self._stats)

    def _bump(self, **kw):
        with self._lock:
            for k, v in kw.items():
                self._stats[k] += v

    # -- lifecycle --------------------------------------------------------
    def start(self):
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def serve_forever(self):
        self._httpd.serve_forever()

    # -- request handling -------------------------------------------------
    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep the terminal quiet
                pass

            def _json(self, status, obj):
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _error(self, status, message, err_type="invalid_request_error"):
                outer._bump(rejected=1)
                self._json(status, {"error": {"message": message, "type": err_type,
                                              "param": None, "code": status}})

            def do_GET(self):
                if self.path == "/health":
                    self.send_response(200)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                elif self.path == "/v1/models":
                    self._json(200, {"object": "list", "data": [
                        {"id": outer.served_model_name, "object": "model", "max_model_len": outer.max_model_len}]})
                elif self.path == "/metrics":
                    text = ('vllm:num_requests_running{model_name="%s"} %d\n'
                            % (outer.served_model_name, outer.stats()["running"])).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4")
                    self.send_header("Content-Length", str(len(text)))
                    self.end_headers()
                    self.wfile.write(text)
                elif self.path == "/mock/stats":
                    self._json(200, outer.stats())
                else:
                    self._json(404, {"error": {"message": "not found", "code": 404}})

            def do_POST(self):
                if self.path not in ("/v1/chat/completions", "/v1/completions"):
                    return self._json(404, {"error": {"message": "not found", "code": 404}})
                chat = self.path == "/v1/chat/completions"
                fault = self.headers.get("X-Mock-Fault", "")
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    if chat:
                        prompt_text = " ".join(str(m.get("content", "")) for m in req["messages"])
                    else:
                        prompt_text = req["prompt"]
                        if not isinstance(prompt_text, str):
                            raise TypeError("prompt must be a string")
                except (ValueError, KeyError, TypeError, AttributeError):
                    return self._error(400, "request body is not valid %s JSON" % ("chat" if chat else "completion"))
                rf = req.get("response_format") or {}
                if rf.get("type") == "json_schema" and not rf.get("json_schema"):
                    return self._error(400, "response_format of type json_schema needs a json_schema object")
                if fault == "http500":
                    outer._bump(failed=1)
                    return self._error(500, "The mock server was told to fail this request.", "InternalServerError")
                prompt_tokens = count_tokens(prompt_text)
                # The reply is a plan of (field, word) pairs: thinking first, then the answer.
                if rf.get("type") == "json_schema":
                    answer = JSON_BAD if fault == "bad-schema" else JSON_OK
                else:
                    answer = CANNED
                plan = []
                if chat and outer.reasoning_field:
                    plan += [("reasoning", w) for w in REASONING]
                plan += [("content", w) for w in answer]
                want = req.get("max_tokens") or req.get("max_completion_tokens") or len(plan)
                if not isinstance(want, int) or want < 1:
                    return self._error(400, "max_tokens must be a positive integer")
                if prompt_tokens + want > outer.max_model_len:
                    return self._error(400, (
                        f"This model's maximum context length is {outer.max_model_len} tokens. "
                        f"However, you requested {want} output tokens and your prompt contains "
                        f"{prompt_tokens} tokens, which is too long."))
                limit = want if outer.max_output_tokens is None else min(want, outer.max_output_tokens)
                finish = "length" if len(plan) > limit else "stop"
                plan = plan[:limit]
                outer._bump(total=1, running=1)
                try:
                    if req.get("stream"):
                        self._stream(req, plan, finish, prompt_tokens, chat, fault)
                    else:
                        self._whole(plan, finish, prompt_tokens, chat)
                    outer._bump(completed=1)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    outer._bump(cancelled=1)
                finally:
                    outer._bump(running=-1)

            def _usage(self, prompt_tokens, n):
                return {"prompt_tokens": prompt_tokens, "completion_tokens": n,
                        "total_tokens": prompt_tokens + n}

            def _whole(self, plan, finish, prompt_tokens, chat):
                think = " ".join(w for f, w in plan if f == "reasoning")
                text = " ".join(w for f, w in plan if f == "content")
                if chat:
                    msg = {"role": "assistant", "content": text}
                    if outer.reasoning_field:
                        msg[outer.reasoning_field] = think
                    choice = {"index": 0, "finish_reason": finish, "message": msg}
                    obj = "chat.completion"
                else:
                    choice = {"index": 0, "finish_reason": finish, "text": text}
                    obj = "text_completion"
                self._json(200, {"id": "mock-1", "object": obj, "model": outer.served_model_name,
                                 "choices": [choice], "usage": self._usage(prompt_tokens, len(plan))})

            def _chunk(self, delta, finish=None, logprobs=None, usage=None, choices=True, chat=True):
                c = {"id": "mock-1", "model": outer.served_model_name,
                     "object": "chat.completion.chunk" if chat else "text_completion"}
                if choices:
                    ch = {"index": 0, "finish_reason": finish}
                    if chat:
                        ch["delta"] = delta
                    else:
                        ch["text"] = delta.get("content", "")
                    if logprobs is not None:
                        ch["logprobs"] = logprobs
                    c["choices"] = [ch]
                else:
                    c["choices"] = []
                if usage is not None:
                    c["usage"] = usage
                return c

            def _send(self, obj):
                payload = obj if isinstance(obj, str) else json.dumps(obj)
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()

            def _pause(self, ms=None):
                ms = outer.event_delay_ms if ms is None else ms
                if ms:
                    time.sleep(ms / 1000)

            def _stream(self, req, plan, finish, prompt_tokens, chat, fault):
                want_usage = bool((req.get("stream_options") or {}).get("include_usage"))
                want_lp = bool(req.get("logprobs"))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                if chat:
                    self._send(self._chunk({"role": "assistant", "content": ""}))
                # Group the plan into events. The first event of each field (thinking, answer)
                # carries first_event_tokens tokens, later events carry one.
                groups, i = [], 0
                while i < len(plan):
                    field = plan[i][0]
                    first = i == 0 or plan[i - 1][0] != field
                    size = outer.first_event_tokens if first else 1
                    j = i
                    while j < len(plan) and plan[j][0] == field and j - i < size:
                        j += 1
                    groups.append((field, [w for _, w in plan[i:j]]))
                    i = j
                sent = {}
                for n, (field, g) in enumerate(groups):
                    self._pause()
                    if fault == "midstream-error" and n == 3:
                        outer._bump(failed=1)
                        self._send({"error": {"message": "The mock server was told to fail this stream.",
                                              "type": "InternalServerError", "param": None, "code": 500}})
                        return
                    text = (" " if sent.get(field) else "") + " ".join(g)
                    lp = {"content": [{"token": w, "logprob": 0.0} for w in g]} if want_lp else None
                    key = outer.reasoning_field if field == "reasoning" else "content"
                    self._send(self._chunk({key: text}, logprobs=lp, chat=chat))
                    sent[field] = sent.get(field, 0) + len(g)
                    if fault == "stall" and field == "content" and n == next(
                            k for k, (f, _) in enumerate(groups) if f == "content"):
                        self._pause(outer.stall_ms)
                self._pause()
                self._send(self._chunk({}, finish=finish, chat=chat))
                if want_usage:
                    self._send(self._chunk({}, usage=self._usage(prompt_tokens, len(plan)), choices=False, chat=chat))
                self._send("[DONE]")

        return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--allow-non-loopback", action="store_true",
                    help="needed to bind to any address other than loopback")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="small")
    ap.add_argument("--event-delay-ms", type=int, default=20,
                    help="fixed pause between events so a stream looks like a stream; carries no latency information")
    ap.add_argument("--first-event-tokens", type=int, default=1)
    ap.add_argument("--max-model-len", type=int, default=2048)
    ap.add_argument("--max-output-tokens", type=int, default=None)
    ap.add_argument("--reasoning", nargs="?", const="reasoning", default=None,
                    choices=["reasoning", "reasoning_content"],
                    help="send thinking text first, in a delta field of this name (vLLM: reasoning, SGLang: reasoning_content)")
    ap.add_argument("--stall-ms", type=int, default=5000,
                    help="how long the stall fault stays quiet after the first answer event")
    a = ap.parse_args()
    if a.host not in LOOPBACK and not a.allow_non_loopback:
        ap.error("refusing to bind to a non-loopback address; pass --allow-non-loopback if you really mean it")
    s = MockServer(a.host, a.port, a.served_model_name, a.event_delay_ms,
                   a.first_event_tokens, a.max_model_len, a.max_output_tokens, a.reasoning, a.stall_ms)
    print(f"mock server on http://{a.host}:{s.port} (a correctness fixture: read no latency from it)", flush=True)
    try:
        s.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
