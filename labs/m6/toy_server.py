"""A toy streaming chat server with a radix cache, for the module 6 laptop route.

It is NOT SGLang and not a model. It speaks the chat completions stream, keeps a toy radix cache of the
prompts it has seen (radix_toy.py), and reports the reused tokens the way SGLang does, in
usage.prompt_tokens_details.cached_tokens. Its pauses are fixed numbers: the time to first token here is
`prefill_ms_per_token` times the tokens it had to read, so read the pattern of the result, not a latency.
A token here is one whitespace-separated word, and every role marker counts as one token.
Standard library only.
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from radix_toy import RadixCache

ANSWER = "This is a canned reply from the toy server and it says very little".split()


def chat_tokens(messages):
    out = []
    for m in messages:
        out.append(f"<{m['role']}>")
        out.extend(str(m.get("content", "")).split())
    return out


def fill(schema):
    """The smallest JSON value that fits a schema (enough for the toy)."""
    t = schema.get("type")
    if "enum" in schema:
        return schema["enum"][0]
    if t == "object":
        props = schema.get("properties", {})
        return {k: fill(props[k]) for k in schema.get("required", list(props)) if k in props}
    if t == "boolean":
        return False
    if t in ("integer", "number"):
        return 0
    if t == "array":
        return []
    return "ok"


class ToyServer:
    def __init__(self, host="127.0.0.1", port=8000, served_model_name="small", capacity=4096,
                 prefill_ms_per_token=1.0, event_delay_ms=10, enable_cache_report=True,
                 max_model_len=4096):
        self.host, self.port = host, port
        self.model = served_model_name
        self.cache = RadixCache(capacity=capacity)
        self.capacity = capacity
        self.prefill_ms = prefill_ms_per_token
        self.event_delay_ms = event_delay_ms
        self.report = enable_cache_report
        self.max_model_len = max_model_len
        self.lock = threading.Lock()
        self.prompt_total = 0
        self.cached_total = 0
        self.httpd = None

    # ---- the cache step a request goes through
    def prefill(self, tokens):
        """Match, hold the matched branch, 'read' the rest, store the whole prompt. Returns reused tokens."""
        with self.lock:
            matched, node = self.cache.match(tokens, max_len=len(tokens) - 1)  # last token is always computed
            self.cache.lock(node)
            self.prompt_total += len(tokens)
            self.cached_total += matched
        time.sleep((len(tokens) - matched) * self.prefill_ms / 1000)
        with self.lock:
            self.cache.insert(tokens)
            self.cache.unlock(node)
        return matched

    def metrics(self):
        rate = self.cached_total / self.prompt_total if self.prompt_total else 0.0
        usage = self.cache.size / self.capacity if self.capacity else 0.0
        lab = f'{{model_name="{self.model}"}}'
        return "\n".join([
            "# HELP sglang:cache_hit_rate The prefix cache hit rate (toy: reused / read tokens, all requests).",
            "# TYPE sglang:cache_hit_rate gauge",
            f"sglang:cache_hit_rate{lab} {rate:.3f}",
            "# HELP sglang:token_usage The token usage (toy: cache size / capacity).",
            "# TYPE sglang:token_usage gauge",
            f"sglang:token_usage{lab} {usage:.3f}",
            "# TYPE sglang:num_used_tokens gauge",
            f"sglang:num_used_tokens{lab} {self.cache.size}",
            "# TYPE sglang:num_queue_reqs gauge",
            f"sglang:num_queue_reqs{lab} 0",
            ""])

    # ---- http
    def _handler(self):
        srv = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _send(self, code, body, ctype="text/plain"):
                b = body.encode() if isinstance(body, str) else body
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

            def do_GET(self):
                p = self.path.split("?")[0]
                if p == "/health":
                    self._send(200, "")
                elif p == "/metrics":
                    self._send(200, srv.metrics())
                elif p == "/tree":
                    with srv.lock:
                        self._send(200, srv.cache.render() + f"\n{srv.cache.size} of {srv.capacity} tokens held\n")
                elif p == "/flush_cache":
                    self._flush()
                elif p == "/v1/models":
                    self._send(200, json.dumps({"object": "list", "data": [{"id": srv.model, "object": "model"}]}),
                               "application/json")
                else:
                    self._send(404, "not found")

            def _flush(self):
                with srv.lock:
                    srv.cache.flush()
                self._send(200, "Cache flushed.\n")

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/flush_cache":
                    return self._flush()
                if self.path != "/v1/chat/completions":
                    return self._send(404, "not found")
                tokens = chat_tokens(body.get("messages", []))
                max_tokens = int(body.get("max_tokens") or 16)
                if len(tokens) + max_tokens > srv.max_model_len:
                    err = {"error": {"message": f"This model's maximum context length is {srv.max_model_len} tokens.",
                                     "type": "BadRequestError", "param": None, "code": 400}}
                    return self._send(400, json.dumps(err), "application/json")
                matched = srv.prefill(tokens)
                words = ANSWER
                rf = body.get("response_format") or {}
                if rf.get("type") == "json_schema":
                    schema = (rf.get("json_schema") or {}).get("schema", {})
                    words = json.dumps(fill(schema)).split(" ")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def emit(obj):
                    data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                def chunk(delta, finish=None):
                    return {"id": "toy-1", "object": "chat.completion.chunk", "model": srv.model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

                emit(chunk({"role": "assistant", "content": ""}))
                sent = 0
                for i, w in enumerate(words[:max_tokens]):
                    time.sleep(srv.event_delay_ms / 1000)
                    emit(chunk({"content": w if i == 0 else " " + w}))
                    sent += 1
                emit(chunk({}, "stop" if sent == len(words) else "length"))
                u = {"prompt_tokens": len(tokens), "completion_tokens": sent, "total_tokens": len(tokens) + sent}
                if srv.report:
                    u["prompt_tokens_details"] = {"cached_tokens": matched}
                if (body.get("stream_options") or {}).get("include_usage"):
                    emit({"id": "toy-1", "object": "chat.completion.chunk", "model": srv.model,
                          "choices": [], "usage": u})
                emit("[DONE]")
                self.wfile.write(b"0\r\n\r\n")

        return H

    def start(self):
        self.httpd = ThreadingHTTPServer((self.host, self.port), self._handler())
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def stop(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()


def main():
    ap = argparse.ArgumentParser(description="Toy radix-cache chat server (not SGLang, not a model).")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-model-name", default="small")
    ap.add_argument("--capacity", type=int, default=4096, help="tokens the toy cache can hold")
    ap.add_argument("--prefill-ms-per-token", type=float, default=1.0)
    ap.add_argument("--event-delay-ms", type=float, default=10)
    ap.add_argument("--no-cache-report", action="store_true")
    a = ap.parse_args()
    s = ToyServer(a.host, a.port, a.served_model_name, a.capacity, a.prefill_ms_per_token,
                  a.event_delay_ms, not a.no_cache_report)
    s.start()
    print(f"toy radix server on http://{s.host}:{s.port} (not SGLang: read no latency from it)", flush=True)
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        s.stop()


if __name__ == "__main__":
    main()
