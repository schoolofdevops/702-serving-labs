#!/usr/bin/env python3
"""A toy engine for building and testing the comparison harness. It is NOT an engine.

Two personalities stand in for the two real engines, so that no number from this file can be read as
a result about vLLM or SGLang:
  mock-a   clears its cache with POST /reset_prefix_cache, only when VLLM_SERVER_DEV_MODE=1
  mock-b   clears its cache with /flush_cache (GET or POST)
The timing is a formula, not a measurement: a wait before the first word that grows with the words
of the prompt it has not seen before, then a fixed pause per word. A prompt start it saw earlier is
"kept" (a prefix cache in blocks of words), so a second run of the same prompts starts faster.
A "token" is one word. Python standard library only. Binds to loopback.

Faults you cannot cause on demand on a real server: --wrong-every N (every Nth answer carries the
wrong ticket code) and --fail-every N (every Nth request gets HTTP 500).
"""
import argparse
import hashlib
import json
import os
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = re.compile(r"\b[A-Z]{2}-\d{3}\b")
FILLER = "then the parcel moves through sorting and delivery as the courier scans each step".split()
PERSONALITIES = {
    # Two made-up differences: mock-b has a slower start-up (base_ms) and keeps the start of a prompt
    # it has seen more finely (a block of 1 word against 32). The other numbers are equal.
    "mock-a": dict(base_ms=15.0, prefill_ms=1.2, decode_ms=6.0, block=32, metric="vllm"),
    "mock-b": dict(base_ms=22.0, prefill_ms=1.2, decode_ms=6.0, block=1, metric="sglang"),
}
LOOPBACK = {"127.0.0.1", "::1", "localhost"}


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class ToyEngine:
    def __init__(self, personality="mock-a", host="127.0.0.1", port=8000, slots=8, natural_length=30,
                 wrong_every=0, fail_every=0, time_scale=1.0, decode_ms=None, prefill_ms=None):
        p = dict(PERSONALITIES[personality])
        if decode_ms is not None:
            p["decode_ms"] = decode_ms
        if prefill_ms is not None:
            p["prefill_ms"] = prefill_ms
        self.personality, self.cfg = personality, p
        self.slots = threading.BoundedSemaphore(slots)
        self.natural_length = natural_length
        self.wrong_every, self.fail_every = wrong_every, fail_every
        self.time_scale = time_scale
        self._lock = threading.Lock()
        self._cache = set()
        self._count = 0
        self._running = 0
        self._queries = 0
        self._hits = 0
        self.reset_calls = 0
        self.first_request_hit_words_after_reset = None
        self._since_reset = False
        self._httpd = _Server((host, port), self._handler())
        self.port = self._httpd.server_address[1]

    # -- cache ------------------------------------------------------------
    @staticmethod
    def _key(words):
        return hashlib.sha1(" ".join(words).encode()).hexdigest()

    def _lookup_and_store(self, words):
        block = self.cfg["block"]
        cached = 0
        with self._lock:
            for i in range(block, len(words) + 1, block):
                if self._key(words[:i]) in self._cache:
                    cached = i
                else:
                    break
            for i in range(block, len(words) + 1, block):
                self._cache.add(self._key(words[:i]))
            self._queries += len(words)
            self._hits += cached
            if self._since_reset:
                self.first_request_hit_words_after_reset = cached
                self._since_reset = False
        return cached

    def cache_stats(self):
        with self._lock:
            return {"hit_words": self._hits, "query_words": self._queries,
                    "cached_blocks": len(self._cache), "running": self._running}

    def reset(self):
        """Clear the cache. Returns False (and clears nothing) while a request is running."""
        with self._lock:
            if self._running:
                return False
            self._cache.clear()
            self.reset_calls += 1
            self._since_reset = True
            self.first_request_hit_words_after_reset = None
            return True

    # -- lifecycle --------------------------------------------------------
    def start(self):
        threading.Thread(target=self._httpd.serve_forever, daemon=True).start()

    def stop(self):
        self._httpd.shutdown()
        self._httpd.server_close()

    def serve_forever(self):
        self._httpd.serve_forever()

    def _sleep(self, ms):
        if self.time_scale and ms > 0:
            time.sleep(ms * self.time_scale / 1000)

    # -- http -------------------------------------------------------------
    def _handler(self):
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, status, body, ctype="application/json"):
                data = body if isinstance(body, bytes) else (body if isinstance(body, str) else json.dumps(body)).encode()
                self.send_response(status)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _route_reset(self):
                if outer.personality == "mock-a":
                    if self.path.split("?")[0] == "/reset_prefix_cache":
                        if os.environ.get("VLLM_SERVER_DEV_MODE") != "1":
                            return self._send(404, {"detail": "Not Found"})
                        return self._send(200, {"success": outer.reset()})
                else:
                    if self.path.split("?")[0] == "/flush_cache":
                        if outer.reset():
                            return self._send(200, "Cache flushed.\n", "text/plain")
                        return self._send(400, "Cache not flushed because there are pending requests.\n", "text/plain")
                return self._send(404, {"detail": "Not Found"})

            def do_GET(self):
                path = self.path.split("?")[0]
                if path == "/health":
                    return self._send(200, b"", "text/plain")
                if path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": "small", "object": "model"}]})
                if path == "/metrics":
                    st = outer.cache_stats()
                    if outer.cfg["metric"] == "vllm":
                        text = ("vllm:prefix_cache_queries_total %d\nvllm:prefix_cache_hits_total %d\n"
                                % (st["query_words"], st["hit_words"]))
                    else:
                        rate = st["hit_words"] / st["query_words"] if st["query_words"] else 0.0
                        text = "sglang:cache_hit_rate %.4f\n" % rate
                    return self._send(200, text, "text/plain")
                if path == "/flush_cache":
                    return self._route_reset()
                return self._send(404, {"detail": "Not Found"})

            def do_POST(self):
                path = self.path.split("?")[0]
                if path in ("/reset_prefix_cache", "/flush_cache"):
                    return self._route_reset()
                if path != "/v1/chat/completions":
                    return self._send(404, {"detail": "Not Found"})
                try:
                    n = int(self.headers.get("Content-Length", "0"))
                    req = json.loads(self.rfile.read(n) or b"{}")
                    prompt = " ".join(str(m.get("content", "")) for m in req["messages"])
                    want = int(req.get("max_tokens") or 16)
                except (ValueError, KeyError, TypeError):
                    return self._send(400, {"error": {"message": "bad request", "type": "invalid_request_error",
                                                      "param": None, "code": 400}})
                with outer._lock:
                    outer._count += 1
                    k = outer._count
                if outer.fail_every and k % outer.fail_every == 0:
                    return self._send(500, {"error": {"message": "The toy engine was told to fail this request.",
                                                      "type": "InternalServerError", "param": None, "code": 500}})
                m = CODE.search(prompt)
                code = m.group(0) if m else "NO-000"
                if outer.wrong_every and k % outer.wrong_every == 0:
                    code = "ZZ-000"
                length = want if req.get("ignore_eos") else min(want, outer.natural_length)
                words = (["Ticket", code] + [FILLER[i % len(FILLER)] for i in range(length)])[:length]
                finish = "length" if length >= want else "stop"
                with outer.slots:
                    with outer._lock:
                        outer._running += 1
                    try:
                        pw = prompt.split()
                        cached = outer._lookup_and_store(pw)
                        outer._sleep(outer.cfg["base_ms"] + outer.cfg["prefill_ms"] * (len(pw) - cached))
                        usage = {"prompt_tokens": len(pw), "completion_tokens": len(words),
                                 "total_tokens": len(pw) + len(words)}
                        if req.get("stream"):
                            self._stream(req, words, finish, usage)
                        else:
                            outer._sleep(outer.cfg["decode_ms"] * max(0, len(words) - 1))
                            self._send(200, {"id": "toy-1", "object": "chat.completion", "model": "small",
                                             "choices": [{"index": 0, "finish_reason": finish,
                                                          "message": {"role": "assistant", "content": " ".join(words)}}],
                                             "usage": usage})
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    finally:
                        with outer._lock:
                            outer._running -= 1

            def _event(self, obj):
                payload = obj if isinstance(obj, str) else json.dumps(obj)
                self.wfile.write(f"data: {payload}\n\n".encode())
                self.wfile.flush()

            def _stream(self, req, words, finish, usage):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.end_headers()
                base = {"id": "toy-1", "object": "chat.completion.chunk", "model": "small"}
                self._event(dict(base, choices=[{"index": 0, "finish_reason": None,
                                                 "delta": {"role": "assistant", "content": ""}}]))
                for i, w in enumerate(words):
                    if i:
                        outer._sleep(outer.cfg["decode_ms"])
                    self._event(dict(base, choices=[{"index": 0, "finish_reason": None,
                                                     "delta": {"content": ("" if i == 0 else " ") + w}}]))
                self._event(dict(base, choices=[{"index": 0, "finish_reason": finish, "delta": {}}]))
                if (req.get("stream_options") or {}).get("include_usage"):
                    self._event(dict(base, choices=[], usage=usage))
                self._event("[DONE]")

        return H


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("personality", choices=sorted(PERSONALITIES))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--slots", type=int, default=8, help="requests served at once; more wait in a line")
    ap.add_argument("--wrong-every", type=int, default=0)
    ap.add_argument("--fail-every", type=int, default=0)
    a = ap.parse_args()
    if a.host not in LOOPBACK:
        ap.error("the toy engine binds to loopback only")
    e = ToyEngine(a.personality, a.host, a.port, a.slots, wrong_every=a.wrong_every, fail_every=a.fail_every)
    print(f"toy engine {a.personality} on http://{a.host}:{e.port} (a stand-in: read no result from it)", flush=True)
    try:
        e.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
