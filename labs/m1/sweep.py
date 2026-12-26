#!/usr/bin/env python3
"""Send requests from a fixed number of concurrent clients and write one CSV row per level.

Each client sends its next request as soon as the previous one finishes.
Samples are small: the CSV reports the median and the maximum, never a p99.

usage: sweep.py --levels 1 2 4 8 --out out/curve.csv
"""
import argparse
import csv
import math
import threading

from stream_client import run_request

FIELDS = ["clients", "requests", "ok", "ttft_p50_ms", "ttft_max_ms",
          "completion_p50_ms", "completion_max_ms"]


def percentile(values, p):
    """Nearest-rank percentile of a small sample."""
    v = sorted(values)
    return v[max(0, math.ceil(p / 100 * len(v)) - 1)]


def _level(base_url, model, prompt, clients, per_client, max_tokens):
    results, lock = [], threading.Lock()

    def worker():
        for _ in range(per_client):
            r = run_request(base_url, model, prompt, max_tokens)["summary"]
            with lock:
                results.append(r)

    threads = [threading.Thread(target=worker) for _ in range(clients)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    ok = [r for r in results if r["status"] == "ok" and r["first_content_ms"] is not None]
    row = {"clients": clients, "requests": len(results), "ok": len(ok)}
    if ok:
        ttft = [r["first_content_ms"] for r in ok]
        comp = [r["completion_ms"] for r in ok]
        row.update(ttft_p50_ms=percentile(ttft, 50), ttft_max_ms=max(ttft),
                   completion_p50_ms=percentile(comp, 50), completion_max_ms=max(comp))
    return row


def sweep(base_url, model, prompt, levels, per_client=4, max_tokens=64):
    return [_level(base_url, model, prompt, n, per_client, max_tokens) for n in levels]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="small")
    ap.add_argument("--prompt", default="Explain in two sentences what a serving engine does.")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--per-client", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = sweep(a.base_url, a.model, a.prompt, a.levels, a.per_client, a.max_tokens)
    write_csv(rows, a.out)
    for r in rows:
        print(r)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
