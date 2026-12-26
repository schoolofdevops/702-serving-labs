"""Send one long and six short requests at once, and watch the engine's metrics while they run.

  uv run python m4/send_seven.py

Works against the toy engine and against vLLM (any server with /v1/completions and /metrics).
The six short requests and the long one share the same first words, so the prefix cache has
something to find.
"""
import argparse
import json
import os
import sys
import threading
import time
import urllib.request

from metrics_page import fetch, snapshot


def build_prompts(header_words: int, own_words: int):
    head = " ".join(f"sys{i}" for i in range(header_words))
    return {name: f"{head} " + " ".join(f"{name}w{i}" for i in range(own_words))
            for name in ["L", "S1", "S2", "S3", "S4", "S5", "S6"]}


def post(url, model, prompt, max_tokens):
    body = json.dumps({"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0, "ignore_eos": True}).encode()
    req = urllib.request.Request(url + "/v1/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    ap.add_argument("--long-tokens", type=int, default=10, help="answer length of the long request")
    ap.add_argument("--short-tokens", type=int, default=3, help="answer length of each short request")
    ap.add_argument("--header-words", type=int, default=8, help="words every prompt shares at the start")
    ap.add_argument("--own-words", type=int, default=4, help="words only this prompt has")
    ap.add_argument("--stagger-ms", type=int, default=20, help="gap between sending one request and the next")
    ap.add_argument("--poll-s", type=float, default=0.5)
    a = ap.parse_args(argv)
    url = a.url.rstrip("/")
    with urllib.request.urlopen(url + "/v1/models", timeout=5) as r:
        model = json.load(r)["data"][0]["id"]
    prompts = build_prompts(a.header_words, a.own_words)
    results, t0 = {}, time.monotonic()

    def one(name):
        t = time.monotonic()
        body = post(url, model, prompts[name], a.long_tokens if name == "L" else a.short_tokens)
        results[name] = (time.monotonic() - t, body)

    threads = []
    for name in prompts:
        th = threading.Thread(target=one, args=(name,))
        th.start()
        threads.append(th)
        time.sleep(a.stagger_ms / 1000)
    print(f"{'time':>5}  {'running':>7}  {'waiting':>7}  {'kv use':>6}  {'preempted':>9}  {'prefix hit rate':>15}")
    while any(t.is_alive() for t in threads):
        s = snapshot(fetch(url))
        print(f"{time.monotonic() - t0:>4.1f}s  {s['running']:>7.0f}  {s['waiting']:>7.0f}  {s['kv_use'] * 100:>5.0f}%  "
              f"{s['preemptions']:>9.0f}  {s['hit_rate'] * 100:>14.0f}%")
        time.sleep(a.poll_s)
    for t in threads:
        t.join()
    print()
    print(f"{'id':<3} {'answer ends after':>18}  tokens")
    for name in prompts:
        secs, body = results[name]
        print(f"{name:<3} {secs:>16.1f} s  {body['usage']['completion_tokens']:>6}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
