#!/usr/bin/env python3
"""One pass of one engine on one workload, timed at the client, every request counted and checked.

The steps are the same for every engine, in this order:
  1. send a few warm-up requests (not counted)
  2. clear the engine's prefix cache, so the measured run starts from an empty shelf
  3. send the measured requests, either with a fixed number of clients (--concurrency)
     or on a fixed schedule (--rate), never both
  4. time each request on this machine's clock, check the answer and its length, count it
The result is one JSON record per run, with every request in it.
Python standard library only.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import sys
import threading
import time
from datetime import datetime, timezone
from urllib.parse import urlparse

RESET = {  # engine name -> (method, path, how it answers)
    "vllm": ("POST", "/reset_prefix_cache", "json-success"), "mock-a": ("POST", "/reset_prefix_cache", "json-success"),
    "sglang": ("POST", "/flush_cache", "status"), "mock-b": ("POST", "/flush_cache", "status"),
}


class ResetError(RuntimeError):
    pass


def percentile(values, p):
    """Nearest-rank percentile; None for an empty list."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


def classify(text, expect, n_tokens, want_tokens):
    """Return (failure, why) for an answer that came back, or (None, "") when it is right.
    The answer must hold the ticket code, and its length must be the length that was asked for."""
    if expect not in (text or ""):
        return "wrong_answer", f"the ticket code {expect} is not in the answer"
    if n_tokens != want_tokens:
        return "wrong_length", f"the answer has {n_tokens} tokens, {want_tokens} were asked for"
    return None, ""


def load_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def _post(base_url, path, body, headers=None, timeout=60):
    u = urlparse(base_url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    try:
        c.request("POST", path, body, headers or {})
        r = c.getresponse()
        return r.status, r.read().decode(errors="replace")
    finally:
        c.close()


def reset_cache(base_url, engine):
    """Clear the prefix cache the way this engine does it. Raise ResetError on a refusal."""
    if engine not in RESET:
        raise ResetError(f"no cache-reset call is known for engine '{engine}'")
    method, path, how = RESET[engine]
    status, body = _post(base_url, path, "")
    if status == 404 and engine in ("vllm", "mock-a"):
        raise ResetError(f"POST {path} answered 404: start the server with VLLM_SERVER_DEV_MODE=1 "
                         "(the reset route is a development-mode route)")
    if status != 200:
        raise ResetError(f"POST {path} answered {status}: {body.strip()[:120]}")
    if how == "json-success":
        ok = json.loads(body).get("success")
        if ok is not True:
            raise ResetError(f"POST {path} answered 200 but success is {ok}: the server was not idle, "
                             "or blocks were still held; wait and run again")
    return f"{method} {path} -> {status}" + (" success true" if how == "json-success" else "")


def _request(base_url, item, settings, timeout):
    """Send one streaming request. Returns a per-request record."""
    body = {"model": "small", "messages": [{"role": "user", "content": item["prompt"]}],
            "max_tokens": item["max_tokens"], "temperature": settings["temperature"], "seed": settings["seed"],
            "ignore_eos": settings["ignore_eos"], "stream": True, "stream_options": {"include_usage": True},
            # The pinned model thinks before it answers. Thinking is switched off for every request on both
            # engines, so the short output limit is spent on the answer and both engines do the same work.
            "chat_template_kwargs": {"enable_thinking": False}}
    rec = {"id": item["id"], "status": "failed", "failure": None, "why": "", "ttft_ms": None, "e2e_ms": None,
           "itl_ms": None, "output_tokens": None, "send_lag_ms": None}
    u = urlparse(base_url)
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    text, usage, ttft, done = "", None, None, False
    t0 = time.perf_counter()
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            resp.read()
            rec.update(failure=f"http_{resp.status}", why=f"the server answered HTTP {resp.status}")
            return rec
        while True:
            line = resp.readline()
            if not line:
                break
            line = line.decode().strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                done = True
                break
            ev = json.loads(payload)
            if "error" in ev:
                rec.update(failure="stream_error", why=str(ev["error"].get("message", ev["error"])))
                return rec
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices") or []:
                piece = (ch.get("delta") or {}).get("content") or ""
                if piece:
                    if ttft is None:
                        ttft = (time.perf_counter() - t0) * 1000
                    text += piece
        e2e = (time.perf_counter() - t0) * 1000
    except TimeoutError:
        rec.update(failure="timeout", why=f"no data for {timeout} seconds")
        return rec
    except (OSError, http.client.HTTPException, ValueError) as e:
        rec.update(failure="connection_error", why=f"{type(e).__name__}: {e}")
        return rec
    finally:
        conn.close()
    if not done or usage is None or ttft is None:
        rec.update(failure="stream_cut", why="the stream ended before the end marker or the usage block")
        return rec
    n = usage["completion_tokens"]
    rec.update(ttft_ms=round(ttft, 3), e2e_ms=round(e2e, 3), output_tokens=n,
               itl_ms=round((e2e - ttft) / (n - 1), 3) if n > 1 else None)
    failure, why = classify(text, item["expect"], n, item["max_tokens"])
    if failure:
        rec.update(status="wrong", failure=failure, why=why)
    else:
        rec["status"] = "ok"
    return rec


def _summary(recs, wall_s, cpu_s):
    ok = [r for r in recs if r["status"] == "ok"]
    lags = [r["send_lag_ms"] for r in recs if r["send_lag_ms"] is not None]
    r3 = lambda v: None if v is None else round(v, 3)
    return {"sent": len(recs), "ok": len(ok), "failed": sum(r["status"] == "failed" for r in recs),
            "wrong": sum(r["status"] == "wrong" for r in recs),
            "ttft_p50_ms": r3(percentile([r["ttft_ms"] for r in ok], 50)),
            "ttft_p95_ms": r3(percentile([r["ttft_ms"] for r in ok], 95)),
            "itl_mean_ms": r3(sum(r["itl_ms"] for r in ok if r["itl_ms"] is not None) /
                              max(1, sum(r["itl_ms"] is not None for r in ok))) if ok else None,
            "wall_s": round(wall_s, 3), "client_cpu_pct": round(100 * cpu_s / wall_s, 1) if wall_s else None,
            "send_lag_max_ms": r3(max(lags)) if lags else None}


def run_pass(base_url, engine, workload_path, warmup_path, *, concurrency=None, rate=None, warmup=3, clear=True,
             temperature=0, seed=0, timeout=60, note="", out_dir="m8/out/runs"):
    """Warm up, clear, measure. Writes and returns the run record."""
    if (concurrency is None) == (rate is None):
        raise ValueError("give exactly one arrival mode: --concurrency N (fixed clients) or --rate R (fixed schedule)")
    items = load_jsonl(workload_path)
    name = os.path.basename(workload_path).replace(".jsonl", "")
    settings = {"max_tokens": items[0]["max_tokens"], "temperature": temperature, "seed": seed, "ignore_eos": True}
    mode = f"concurrency={concurrency}" if concurrency is not None else f"rate={rate:g}/s"
    wl_hash = hashlib.sha256(open(workload_path, "rb").read()).hexdigest()
    settings_hash = hashlib.sha256(json.dumps({"workload": wl_hash, "settings": settings, "mode": mode,
                                               "warmup": warmup, "clear": clear}, sort_keys=True).encode()).hexdigest()
    warm_sent = 0
    if warmup:
        for item in load_jsonl(warmup_path)[:warmup]:
            _request(base_url, item, settings, timeout)
            warm_sent += 1
    reset = {"done": False, "detail": "not cleared (--no-clear)"}
    if clear:
        reset = {"done": True, "detail": reset_cache(base_url, engine)}

    results = [None] * len(items)
    t_wall, t_cpu = time.perf_counter(), time.process_time()
    if concurrency is not None:
        lock, nxt = threading.Lock(), [0]

        def worker():
            while True:
                with lock:
                    i = nxt[0]
                    nxt[0] += 1
                if i >= len(items):
                    return
                results[i] = _request(base_url, items[i], settings, timeout)
        threads = [threading.Thread(target=worker) for _ in range(concurrency)]
        for t in threads:
            t.start()
    else:
        threads = []
        start = time.perf_counter()

        def fire(i, due):
            lag = (time.perf_counter() - due) * 1000
            r = _request(base_url, items[i], settings, timeout)
            r["send_lag_ms"] = round(lag, 3)
            results[i] = r
        for i in range(len(items)):
            due = start + i / rate
            wait = due - time.perf_counter()
            if wait > 0:
                time.sleep(wait)
            t = threading.Thread(target=fire, args=(i, due))
            t.start()
            threads.append(t)
    for t in threads:
        t.join()
    wall, cpu = time.perf_counter() - t_wall, time.process_time() - t_cpu

    os.makedirs(out_dir, exist_ok=True)
    idx = 1 + sum(1 for f in os.listdir(out_dir) if f.startswith(f"{engine}-{name}-") and f.endswith(".json"))
    rec = {"engine": engine, "workload": name, "workload_sha256": wl_hash, "run_index": idx, "mode": mode,
           "settings": settings, "settings_hash": settings_hash, "warmup_requests": warm_sent,
           "cache_reset": reset, "note": note, "started_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "summary": _summary(results, wall, cpu), "requests": results}
    rec["path"] = os.path.join(out_dir, f"{engine}-{name}-{idx}.json")
    with open(rec["path"], "w") as f:
        json.dump(rec, f, indent=1)
    return rec


def show(rec):
    s = rec["summary"]
    f = lambda v, u="": "-" if v is None else f"{v}{u}"
    print(f"engine {rec['engine']}  workload {rec['workload']}  mode {rec['mode']}  run {rec['run_index']}"
          + (f"  note {rec['note']}" if rec["note"] else ""))
    print(f"  warm-up        {rec['warmup_requests']} requests, not counted")
    print(f"  cache          {rec['cache_reset']['detail']}")
    print(f"  requests       {s['sent']} sent, {s['ok']} ok, {s['failed']} failed, {s['wrong']} wrong")
    print(f"  ttft_ms        p50 {f(s['ttft_p50_ms'])}  p95 {f(s['ttft_p95_ms'])}  (over the {s['ok']} ok requests)")
    print(f"  itl_ms         mean {f(s['itl_mean_ms'])}")
    print(f"  client         cpu {f(s['client_cpu_pct'], '%')}"
          + (f", send lag max {s['send_lag_max_ms']} ms" if s["send_lag_max_ms"] is not None else ""))
    bad = [r for r in rec["requests"] if r["status"] != "ok"]
    for r in bad[:5]:
        print(f"  not ok         {r['id']}: {r['failure']}: {r['why']}")
    print(f"  recorded in    {rec['path']}")


def main():
    port = os.environ.get("SERVING_LAB_PORT", "8000")
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--engine", required=True, help="vllm, sglang, mock-a or mock-b")
    ap.add_argument("--workload", required=True, help="chat or repeated-prefix (a file in --workloads-dir)")
    ap.add_argument("--workloads-dir", default="m8/out/workloads")
    ap.add_argument("--base-url", default=f"http://127.0.0.1:{port}")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--concurrency", type=int, help="fixed number of clients, each waits for its reply")
    g.add_argument("--rate", type=float, help="fixed schedule, requests per second, whatever the engine does")
    ap.add_argument("--warmup", type=int, default=3, help="warm-up requests, not counted (0 for none)")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--no-clear", action="store_true", help="do not clear the cache before the measured run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timeout", type=float, default=60)
    ap.add_argument("--note", default="", help="a label such as a tuning setting; labelled runs are not baseline runs")
    ap.add_argument("--out-dir", default="m8/out/runs")
    a = ap.parse_args()
    wl = os.path.join(a.workloads_dir, f"{a.workload}.jsonl")
    try:
        rec = run_pass(a.base_url, a.engine, wl, os.path.join(a.workloads_dir, f"{a.workload}.warmup.jsonl"),
                       concurrency=a.concurrency, rate=a.rate, warmup=0 if a.no_warmup else a.warmup,
                       clear=not a.no_clear, seed=a.seed, timeout=a.timeout, note=a.note, out_dir=a.out_dir)
    except ResetError as e:
        print(f"stop: {e}", file=sys.stderr)
        sys.exit(2)
    show(rec)
    s = rec["summary"]
    sys.exit(0 if s["failed"] == 0 and s["wrong"] == 0 else 1)


if __name__ == "__main__":
    main()
