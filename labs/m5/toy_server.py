"""A toy endpoint for the laptop route of module 5: the completion path and the three cache metrics.

It is not an engine. It splits a prompt into words (one word is one token), runs your block allocator on them,
holds the request's blocks while it "writes" one word per --token-delay-ms, and reports usage and prefix hits
under the names vLLM uses. Read no latency from it.

  uv run python m5/toy_server.py --port 8000 --block-size 4 --num-blocks 256
"""
import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from allocator_loader import load_allocator


class ToyEngine:
    def __init__(self, allocator, token_delay=0.05, model="small", wait_seconds=5.0):
        self.alloc = allocator
        self.delay = token_delay
        self.model = model
        self.wait_seconds = wait_seconds
        self.lock = threading.Lock()
        self.next_id = 0

    def complete(self, prompt: str, max_tokens: int) -> dict:
        tokens = prompt.split()
        deadline = time.time() + self.wait_seconds
        with self.lock:
            self.next_id += 1
            req = f"r{self.next_id}"
        OutOfBlocks = load_allocator().OutOfBlocks
        while True:
            with self.lock:
                try:
                    self.alloc.allocate(req, tokens)
                    break
                except OutOfBlocks:
                    if time.time() > deadline:
                        raise
            time.sleep(0.05)                      # the request waits for free blocks
        words, finish = [], "length"
        try:
            for i in range(max_tokens):
                if self.delay:
                    time.sleep(self.delay)
                with self.lock:
                    try:
                        self.alloc.append(req, f"toy{i + 1}")
                    except OutOfBlocks:
                        finish = "stop"
                        break
                words.append(f"toy{i + 1}")
        finally:
            with self.lock:
                self.alloc.free(req)
        return {
            "id": f"toy-{req}", "object": "text_completion", "model": self.model,
            "choices": [{"index": 0, "text": " ".join(words), "finish_reason": finish}],
            "usage": {"prompt_tokens": len(tokens), "completion_tokens": len(words),
                      "total_tokens": len(tokens) + len(words)},
        }

    def metrics_text(self) -> str:
        with self.lock:
            a = self.alloc
            usage, queries, hits = a.used_fraction(), a.queries, a.hits
            size, blocks = a.block_size, len(a.blocks)
        lab = f'engine="0",model_name="{self.model}"'
        return "\n".join([
            "# HELP vllm:kv_cache_usage_perc Fraction of used KV cache blocks (0 to 1).",
            "# TYPE vllm:kv_cache_usage_perc gauge",
            f"vllm:kv_cache_usage_perc{{{lab}}} {usage}",
            "# HELP vllm:prefix_cache_queries_total Prefix cache queries, in terms of number of queried tokens.",
            "# TYPE vllm:prefix_cache_queries_total counter",
            f"vllm:prefix_cache_queries_total{{{lab}}} {queries}",
            "# HELP vllm:prefix_cache_hits_total Prefix cache hits, in terms of number of cached tokens.",
            "# TYPE vllm:prefix_cache_hits_total counter",
            f"vllm:prefix_cache_hits_total{{{lab}}} {hits}",
            "# HELP vllm:cache_config_info Information of the cache configuration.",
            "# TYPE vllm:cache_config_info gauge",
            f'vllm:cache_config_info{{block_size="{size}",num_gpu_blocks="{blocks}",{lab}}} 1.0',
            "",
        ])


def make_server(engine, host, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, code, body, ctype="application/json"):
            data = body.encode() if isinstance(body, str) else body
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, "", "text/plain")
            elif self.path == "/metrics":
                self._send(200, engine.metrics_text(), "text/plain; version=0.0.4")
            else:
                self._send(404, json.dumps({"error": {"message": "not found", "type": "NotFoundError",
                                                      "param": None, "code": 404}}))

        def do_POST(self):
            if self.path != "/v1/completions":
                return self._send(404, json.dumps({"error": {"message": "the toy server has only /v1/completions",
                                                             "type": "NotFoundError", "param": None, "code": 404}}))
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            try:
                out = engine.complete(str(body.get("prompt", "")), int(body.get("max_tokens", 16)))
            except Exception as exc:                  # no free blocks within the wait
                return self._send(503, json.dumps({"error": {"message": str(exc), "type": "ServiceUnavailable",
                                                             "param": None, "code": 503}}))
            self._send(200, json.dumps(out))

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--block-size", type=int, default=4)
    p.add_argument("--num-blocks", type=int, default=256)
    p.add_argument("--token-delay-ms", type=float, default=50)
    p.add_argument("--served-model-name", default="small")
    args = p.parse_args()
    alloc = load_allocator().BlockAllocator(args.num_blocks, args.block_size)
    engine = ToyEngine(alloc, args.token_delay_ms / 1000, args.served_model_name)
    server = make_server(engine, args.host, args.port)
    print(f"toy server on http://{args.host}:{args.port} (blocks of {args.block_size}, {args.num_blocks} blocks; "
          f"a teaching fixture, not an engine: read no latency from it)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
