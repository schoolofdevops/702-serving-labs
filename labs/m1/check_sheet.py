#!/usr/bin/env python3
"""Check a filled traffic sheet against the arithmetic. Prints problems, exits 1 if any.

usage: check_sheet.py <sheet.ini> [core|optional]
"""
import configparser
import sys

METRICS = {"ttft", "tpot", "both", "neither"}
DIRECTIONS = {"up", "down", "unchanged"}
HELD = {"yes", "no", "unclear"}


def _num(cp, sec, key, problems):
    raw = cp.get(sec, key, fallback="").strip()
    if not raw:
        problems.append(f"[{sec}] {key} is empty")
        return None
    try:
        return float(raw)
    except ValueError:
        problems.append(f"[{sec}] {key} is not a number: {raw!r}")
        return None


def _expected(cp, run):
    g = cp["given"]
    n = float(g["request_rate_per_second"]) * float(g["window_seconds"])
    out = {}
    tot = 0.0
    for c in "abc":
        reqs = n * float(cp[run][f"share_percent_{c}"]) / 100
        out[f"requests_{c}"] = reqs
        tot += reqs * float(g[f"input_tokens_class_{c}"])
    out["total_input_tokens"] = tot
    out["input_tokens_per_second"] = tot / float(g["window_seconds"])
    return out


def check(path, stage="core"):
    cp = configparser.ConfigParser()
    cp.read(path)
    problems = []
    for run in ("run_a", "run_b"):
        exp = _expected(cp, run)
        keys = ["requests_a", "requests_b", "requests_c", "total_input_tokens"]
        tol = {k: 0.5 for k in keys}
        if stage == "optional":
            keys = ["input_tokens_per_second"]
            tol = {"input_tokens_per_second": 0.1}
        for k in keys:
            v = _num(cp, run, k, problems)
            if v is not None and abs(v - exp[k]) > tol[k]:
                problems.append(f"[{run}] {k} is {v:g}, the arithmetic gives {exp[k]:g}")
    if stage == "core":
        for key, allowed in (("metric_that_moves", METRICS), ("direction", DIRECTIONS)):
            v = cp.get("prediction", key, fallback="").strip().lower()
            if v not in allowed:
                problems.append(f"[prediction] {key} must be one of {sorted(allowed)}, got {v!r}")
        if len(cp.get("prediction", "reason", fallback="").split()) < 3:
            problems.append("[prediction] reason is missing or too short")
    else:
        a, b = _expected(cp, "run_a"), _expected(cp, "run_b")
        want = (b["total_input_tokens"] / a["total_input_tokens"] - 1) * 100
        v = _num(cp, "check", "percent_change_input_rate", problems)
        if v is not None and abs(v - want) > 0.1:
            problems.append(f"[check] percent_change_input_rate is {v:g}, the arithmetic gives {want:.1f}")
        if cp.get("check", "prediction_held", fallback="").strip().lower() not in HELD:
            problems.append(f"[check] prediction_held must be one of {sorted(HELD)}")
        if not cp.get("check", "what_i_would_measure_next", fallback="").strip():
            problems.append("[check] what_i_would_measure_next is empty")
    return problems


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    found = check(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "core")
    print("\n".join(found) if found else "sheet ok")
    sys.exit(1 if found else 0)
