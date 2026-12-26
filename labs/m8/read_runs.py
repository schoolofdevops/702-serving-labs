#!/usr/bin/env python3
"""Read a folder of run records: per workload, what the runs do and do not say.

Rules the reader applies before it compares anything:
  - a run with a failed or wrong answer is not comparable (the count stays out of the table of times)
  - runs with different settings (workload hash, arrival mode, warm-up, clear) are not comparable
  - a client that could not keep up (send lag or CPU) says nothing about the engines
  - one run each has no spread, so it supports no claim
  - overlapping spreads are inconclusive; separated spreads are the first level of a claim
Runs that carry a --note (a tuning try) are left out; tuning_report.py reads those.
Python standard library only.
"""
import argparse
import glob
import json
import os

LAG_LIMIT_MS = 250.0
CPU_LIMIT_PCT = 90.0


def load_runs(inputs):
    """Read run records from folders, files or a mix of both."""
    if isinstance(inputs, (str, os.PathLike)):
        inputs = [inputs]
    paths = []
    for item in map(str, inputs):
        paths += sorted(glob.glob(os.path.join(item, "*.json"))) if os.path.isdir(item) else [item]
    runs = []
    for p in paths:
        try:
            r = json.load(open(p))
        except ValueError:
            continue
        if isinstance(r, dict) and "summary" in r and "engine" in r:
            runs.append(r)
    return runs


def _spread(recs):
    v = [r["summary"]["ttft_p50_ms"] for r in recs]
    return min(v), max(v)


def verdicts(runs):
    """Return {workload: {status, text, lower, runs: {engine: [records]}}}."""
    out = {}
    for w in sorted({r["workload"] for r in runs}):
        by = {}
        for r in runs:
            if r["workload"] == w and not r.get("note"):
                by.setdefault(r["engine"], []).append(r)
        for e in by:
            by[e].sort(key=lambda r: r["run_index"])
        v = {"runs": by, "lower": None}
        engines = sorted(by)
        allruns = [r for e in engines for r in by[e]]
        if len(engines) != 2:
            v.update(status="no-claim", text=f"need runs of two engines on {w}; found {', '.join(engines) or 'none'}")
        elif any(r["summary"]["failed"] + r["summary"]["wrong"] for r in allruns):
            bad = [r for r in allruns if r["summary"]["failed"] + r["summary"]["wrong"]]
            parts = [f"{r['engine']} run {r['run_index']} has {r['summary']['wrong']} wrong and "
                     f"{r['summary']['failed']} failed out of {r['summary']['sent']}" for r in bad]
            v.update(status="not-comparable", text="not comparable: " + "; ".join(parts) +
                     ". Fix the cause and run again; a wrong answer never counts as a fast one.")
        elif len({r["settings_hash"] for r in allruns}) > 1:
            modes = sorted({r["mode"] for r in allruns})
            v.update(status="not-comparable", text="not comparable: settings differ between the runs"
                     + (f" (arrival modes {' and '.join(modes)})" if len(modes) > 1 else "")
                     + ". Run both engines with the same workload, mode, warm-up and clear step.")
        elif any((r["summary"]["send_lag_max_ms"] or 0) > LAG_LIMIT_MS or
                 (r["summary"]["client_cpu_pct"] or 0) > CPU_LIMIT_PCT for r in allruns):
            r = max(allruns, key=lambda r: (r["summary"]["send_lag_max_ms"] or 0))
            v.update(status="not-comparable", text="not comparable: the client could not keep up "
                     f"(send lag max {r['summary']['send_lag_max_ms']} ms, cpu {r['summary']['client_cpu_pct']}%). "
                     "Check the client before the engines: lower the rate or give the client its own cores.")
        elif all(len(by[e]) == 1 for e in engines):
            p = ", ".join(f"{e} {by[e][0]['summary']['ttft_p50_ms']}" for e in engines)
            v.update(status="no-claim", text=f"one run each: no spread, so no claim. Time to first token p50 (ms): {p}. "
                     "Repeat the pass, three runs each in alternating order, to see how far one engine's own runs move.")
        else:
            (a, b) = engines
            sa, sb = _spread(by[a]), _spread(by[b])
            n = min(len(by[a]), len(by[b]))
            if sa[1] >= sb[0] and sb[1] >= sa[0]:
                v.update(status="inconclusive", text=f"inconclusive on this load: the spreads overlap "
                         f"({a} {sa[0]} to {sa[1]} ms, {b} {sb[0]} to {sb[1]} ms, {n} runs each). "
                         "Say so, and say what would settle it: more repeats, or a load closer to real traffic.")
            else:
                lo, hi = (a, b) if sa[1] < sb[0] else (b, a)
                s_lo, s_hi = (sa, sb) if lo == a else (sb, sa)
                v.update(status="separated", lower=lo, text=f"{lo} has the lower time to first token on this load: "
                         f"its runs span {s_lo[0]} to {s_lo[1]} ms, below {hi}'s {s_hi[0]} to {s_hi[1]} ms. "
                         f"Evidence level 2 (a fair side by side on this load, {n} runs each). "
                         "It says nothing about other loads.")
        out[w] = v
    return out


def read_matrix(path, engine, workload, value):
    """Place one of your numbers beside the instructor's recorded runs."""
    if not os.path.exists(path):
        return (f"the instructor's matrix is not published yet (no file at {path}): "
                "your pass stands alone and supports no claim about the engines")
    vals = [r["ttft_p50_ms"] for r in json.load(open(path)).get("runs", [])
            if r["engine"] == engine and r["workload"] == workload]
    if not vals:
        return f"the matrix has no recorded runs of {engine} on {workload}"
    lo, hi = min(vals), max(vals)
    if lo <= value <= hi:
        return f"{value} ms is inside the instructor's band {lo} to {hi} ms: consistent with the recorded runs"
    return (f"{value} ms is outside the instructor's band {lo} to {hi} ms: check your own setup first "
            "(memory settings, cache cleared, client on its own cores), then read the dot")


def evidence_table(vd, matrix):
    rows = ["| workload | engine | runs | ttft p50 ms (each run) | itl mean ms (each run) | failed + wrong | instructor band |",
            "|---|---|---|---|---|---|---|"]
    for w, v in vd.items():
        for e, recs in v["runs"].items():
            t = ", ".join(str(r["summary"]["ttft_p50_ms"]) for r in recs)
            i = ", ".join(str(r["summary"]["itl_mean_ms"]) for r in recs)
            bad = sum(r["summary"]["failed"] + r["summary"]["wrong"] for r in recs)
            band = read_matrix(matrix, e, w, recs[-1]["summary"]["ttft_p50_ms"]) if matrix else "no matrix given"
            rows.append(f"| {w} | {e} | {len(recs)} | {t} | {i} | {bad} | {band} |")
    rows += ["", "| workload | what the evidence says | engine you choose | evidence level (1, 2 or 3) | what would settle it |",
             "|---|---|---|---|---|"]
    for w, v in vd.items():
        rows.append(f"| {w} | {v['text']} | ____ | ____ | ____ |")
    return "\n".join(rows) + "\n"


def decision_page(vd, sheet_path):
    lines = ["# Engine decision", "",
             f"Freeze sheet: `{sheet_path}`. A second engineer can rerun every line below from it.", ""]
    for w, v in vd.items():
        lines += [f"## {w}", "", f"- Evidence: {v['text']}", "- Engine I choose, or inconclusive: ____",
                  "- Evidence level (1 answers are right, 2 a fair side by side, 3 a claim about real traffic): ____",
                  "- What would settle it: ____", ""]
    return "\n".join(lines)


def show(vd, matrix=None):
    for w, v in vd.items():
        print(f"workload {w}")
        for e, recs in v["runs"].items():
            t = ", ".join(str(r["summary"]["ttft_p50_ms"]) for r in recs)
            i = ", ".join(str(r["summary"]["itl_mean_ms"]) for r in recs)
            bad = sum(r["summary"]["failed"] + r["summary"]["wrong"] for r in recs)
            print(f"  {e:<8} {len(recs)} run(s)  ttft p50 ms [{t}]  itl mean ms [{i}]  failed+wrong {bad}")
        print(f"  reading  {v['text']}")
        if matrix:
            for e, recs in v["runs"].items():
                print(f"  matrix   {e}: {read_matrix(matrix, e, w, recs[-1]['summary']['ttft_p50_ms'])}")
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inputs", nargs="+", help="folders or files of run records, for example m8/out/runs")
    ap.add_argument("--matrix", help="the instructor's recorded runs (JSON)")
    ap.add_argument("--workload", help="read only this workload")
    ap.add_argument("--table", help="write the evidence table to this file")
    ap.add_argument("--decision", help="write the decision page, with blanks, to this file")
    ap.add_argument("--sheet", default="m8/out/freeze-sheet.json")
    a = ap.parse_args()
    vd = verdicts(load_runs(a.inputs))
    if a.workload:
        vd = {w: v for w, v in vd.items() if w == a.workload}
    if not vd:
        raise SystemExit(f"no run records in {' '.join(a.inputs)}")
    show(vd, a.matrix)
    if a.table:
        open(a.table, "w").write(evidence_table(vd, a.matrix))
        print(f"evidence table written to {a.table}")
    if a.decision:
        open(a.decision, "w").write(decision_page(vd, a.sheet))
        print(f"decision page written to {a.decision}")


if __name__ == "__main__":
    main()
