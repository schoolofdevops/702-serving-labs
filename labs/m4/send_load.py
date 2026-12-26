"""Send streaming requests at a fixed offered rate and report queue depth and time to first token.

  uv run python m4/send_load.py --rate 1 --count 12

Every request has its own first words (no shared prefix) and the same answer length.
"""
import argparse
import json
import os
import statistics
import sys
import threading
import time
import urllib.request

from metrics_page import fetch, snapshot


def stream_one(url, model, prompt, max_tokens, out, i):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": True, "stream": True}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    t0, first = time.monotonic(), None
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data: {") and first is None and json.loads(line[6:])["choices"][0].get("text"):
                first = time.monotonic() - t0
    out[i] = first


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    ap.add_argument("--rate", type=float, required=True, help="requests per second the client offers")
    ap.add_argument("--count", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=4, help="answer length of every request")
    ap.add_argument("--prompt-words", type=int, default=12)
    a = ap.parse_args(argv)
    url = a.url.rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=5) as r:
        model = json.load(r)["data"][0]["id"]
    ttft, peak, stop = {}, [0.0], threading.Event()

    def watch():
        while not stop.is_set():
            peak[0] = max(peak[0], snapshot(fetch(url))["waiting"])
            time.sleep(0.05)

    w = threading.Thread(target=watch)
    w.start()
    threads = []
    t0 = time.monotonic()
    for i in range(a.count):
        wait = t0 + i / a.rate - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        prompt = " ".join(f"r{i}w{j}" for j in range(a.prompt_words))
        th = threading.Thread(target=stream_one, args=(url, model, prompt, a.tokens, ttft, i))
        th.start()
        threads.append(th)
    for th in threads:
        th.join()
    stop.set()
    w.join()
    vals = sorted(v for v in ttft.values() if v is not None)
    print(f"offered {a.rate:g} requests/s   requests {a.count}   peak waiting {peak[0]:.0f}   "
          f"time to first token: median {statistics.median(vals) * 1000:.0f} ms, worst {vals[-1] * 1000:.0f} ms")
    return 0


if __name__ == "__main__":
    sys.exit(main())
