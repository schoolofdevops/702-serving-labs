#!/usr/bin/env python3
"""Run several engine starts in a row, one engine at a time on one port, and measure each.

For each step it starts the engine with m8/start-engine.sh, waits until it answers /health, runs the
paired pass for every workload (warm-up, clear, measure), then stops the engine it started. Steps run
in the order you give them, so you can alternate the engines: a b b a a b. It stops only the process
it started. Python standard library only.
"""
import argparse
import http.client
import os
import shlex
import signal
import subprocess
import sys
import time

import paired_run

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_step(text):
    parts = shlex.split(text)
    return parts[0], parts[1:]


def alternating_order(a, b, repeats):
    """a b b a a b ... : the engine that starts changes every two runs, so drift in the session
    falls on both engines the same way."""
    order = []
    for i in range(repeats):
        pair = [a, b] if i % 2 == 0 else [b, a]
        order += pair
    return order


def wait_healthy(port, seconds):
    end = time.time() + seconds
    while time.time() < end:
        try:
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
            c.request("GET", "/health")
            if c.getresponse().status == 200:
                return True
        except OSError:
            pass
        time.sleep(0.5)
    return False


def main():
    port = int(os.environ.get("SERVING_LAB_PORT", "8000"))
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--step", action="append", required=True,
                    help="an engine and its extra start arguments, for example 'mock-b --slots 16'; repeat it")
    ap.add_argument("--workload", action="append", required=True)
    ap.add_argument("--concurrency", type=int)
    ap.add_argument("--rate", type=float)
    ap.add_argument("--note", default="")
    ap.add_argument("--workloads-dir", default="m8/out/workloads")
    ap.add_argument("--out-dir", default="m8/out/runs")
    ap.add_argument("--start-script", default=os.path.join(HERE, "start-engine.sh"))
    ap.add_argument("--wait", type=float, default=600, help="seconds to wait for an engine to answer /health")
    a = ap.parse_args()
    bad = 0
    for text in a.step:
        engine, extra = parse_step(text)
        env = dict(os.environ, VLLM_SERVER_DEV_MODE="1")
        proc = subprocess.Popen([a.start_script, engine] + extra, env=env, start_new_session=True,
                                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            if not wait_healthy(port, a.wait):
                print(f"stop: {engine} did not answer /health within {a.wait:g} seconds", file=sys.stderr)
                sys.exit(2)
            for w in a.workload:
                rec = paired_run.run_pass(f"http://127.0.0.1:{port}", engine, os.path.join(a.workloads_dir, f"{w}.jsonl"),
                                          os.path.join(a.workloads_dir, f"{w}.warmup.jsonl"),
                                          concurrency=a.concurrency, rate=a.rate, note=a.note, out_dir=a.out_dir)
                s = rec["summary"]
                bad += s["failed"] + s["wrong"]
                print(f"{engine:<8} {w:<16} run {rec['run_index']}  {s['ok']}/{s['sent']} ok  ttft p50 {s['ttft_p50_ms']} ms"
                      f"  itl mean {s['itl_mean_ms']} ms  -> {rec['path']}", flush=True)
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
