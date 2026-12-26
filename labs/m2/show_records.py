#!/usr/bin/env python3
"""Print the per-request records of the module 2 client as one table.

usage: show_records.py m2/out/records.jsonl
"""
import json
import sys

COLUMNS = [("id", "request_id"), ("try", "attempt"), ("result", None), ("finish", "finish_reason"),
           ("first_content", "first_content_ms"), ("last_content", "last_content_ms"),
           ("completion", "completion_ms"), ("first_ev_tokens", "first_event_tokens")]


def _cell(rec, key):
    if key is None:
        return rec["failure"] or rec["status"]
    v = rec.get(key)
    if v is None:
        return "-"
    return f"{v:.1f}" if isinstance(v, float) else str(v)


def render(records):
    rows = [[name for name, _ in COLUMNS]] + [[_cell(r, k) for _, k in COLUMNS] for r in records]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(row, widths)).rstrip() for row in rows]
    n = {s: sum(1 for r in records if r["status"] == s) for s in ("ok", "cancelled", "failed")}
    lines.append(f"{len(records)} records: {n['ok']} ok, {n['cancelled']} cancelled, {n['failed']} failed")
    return "\n".join(lines)


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    with open(sys.argv[1]) as f:
        print(render([json.loads(line) for line in f if line.strip()]))


if __name__ == "__main__":
    main()
