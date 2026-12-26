#!/usr/bin/env python3
"""Read the tuning tries: runs labelled with --note, against the baseline run of the same engine.

Equal effort is part of a fair comparison: the same number of tries on each engine. This report
shows each try next to its baseline, says whether it helped, and says so when the tries are unequal.
A try that changed nothing is a result and stays in the table. Python standard library only.
"""
import argparse
import os

from read_runs import load_runs

HELP_PCT = 10.0  # a change smaller than this is "did not help"


def report(runs):
    base, tries = {}, {}
    for r in runs:
        key = (r["engine"], r["workload"])
        (tries.setdefault(key, []) if r.get("note") else base.setdefault(key, [])).append(r)
    rows = []
    for (engine, workload), ts in sorted(tries.items()):
        b = sorted(base.get((engine, workload), []), key=lambda r: r["run_index"])
        for t in sorted(ts, key=lambda r: r["run_index"]):
            ts_ = t["summary"]
            row = {"engine": engine, "workload": workload, "note": t["note"], "ttft_p50_ms": ts_["ttft_p50_ms"],
                   "baseline_ms": None, "change_pct": None, "verdict": "no baseline"}
            if b:
                vals = sorted(r["summary"]["ttft_p50_ms"] for r in b)
                row["baseline_ms"] = vals[len(vals) // 2]  # the median of the baseline runs
                if ts_["failed"] + ts_["wrong"]:
                    row["verdict"] = "not comparable"
                else:
                    row["change_pct"] = round(100 * (ts_["ttft_p50_ms"] - row["baseline_ms"]) / row["baseline_ms"], 1)
                    row["verdict"] = "helped" if row["change_pct"] <= -HELP_PCT else "did not help"
            rows.append(row)
    count = {}
    for r in rows:
        count[r["engine"]] = count.get(r["engine"], 0) + 1
    return {"rows": rows, "tries": count, "equal_tries": len(set(count.values())) <= 1}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("folder")
    a = ap.parse_args()
    rep = report(load_runs(a.folder))
    print(f"{'engine':<8} {'workload':<16} {'try':<14} {'baseline ms':>12} {'try ms':>8} {'change':>8}  verdict")
    for r in rep["rows"]:
        ch = "-" if r["change_pct"] is None else f"{r['change_pct']:+.1f}%"
        print(f"{r['engine']:<8} {r['workload']:<16} {r['note']:<14} {r['baseline_ms']!s:>12} {r['ttft_p50_ms']!s:>8} {ch:>8}  {r['verdict']}")
    t = ", ".join(f"{e} {n}" for e, n in sorted(rep["tries"].items()))
    print(("equal effort: " if rep["equal_tries"] else "UNEQUAL effort, not a fair tuning comparison: ") + f"tries per engine: {t}")


if __name__ == "__main__":
    main()
