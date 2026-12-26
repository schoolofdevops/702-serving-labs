#!/usr/bin/env python3
"""Open the supplied request map against a pinned vLLM source tree.

  request_map.py                 the map: one line per stop and per place, with the file and line found
  request_map.py show ID         the code at each anchor of one entry, with line numbers
  request_map.py note ID "text"  write your own one-line note for an entry
  request_map.py notes           your notes, one line per entry
  request_map.py check           every anchor still resolves in the tree (exit 1 if one does not)

The map (request-map.json) holds a file and a pattern per anchor, never a line number: the line is
looked up in the tree you checked out, so the map still works if the tree is a different version
and it tells you when a name has moved.
"""
import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_MAP = HERE / "request-map.json"
DEFAULT_TREE = HERE.parent.parent / "vllm-src"
DEFAULT_NOTES = HERE / "out" / "notes.jsonl"


class Missing(Exception):
    """An anchor does not resolve in the tree."""


def load_map(path=DEFAULT_MAP):
    return json.loads(Path(path).read_text())


def _find(entry, anchor, tree):
    path = Path(tree) / anchor["file"]
    if not path.is_file():
        raise Missing(f"{entry['id']}: file {anchor['file']} is not in the tree")
    rx = re.compile(anchor["pattern"])
    lines = path.read_text().splitlines()
    for n, line in enumerate(lines, 1):
        if rx.search(line):
            return n, lines
    raise Missing(f"{entry['id']}: pattern {anchor['pattern']!r} not found in {anchor['file']}")


def resolve(entry, tree):
    """[(file, line)] for each anchor of the entry."""
    return [(a["file"], _find(entry, a, tree)[0]) for a in entry["anchors"]]


def check_all(mapping, tree):
    problems = []
    for entry in mapping["entries"]:
        try:
            resolve(entry, tree)
        except Missing as e:
            problems.append(str(e))
    return problems


def render_list(mapping, tree):
    rows = [("id", "kind", "process", "where")]
    for e in mapping["entries"]:
        try:
            where = ", ".join(f"{f}:{n}" for f, n in resolve(e, tree))
        except Missing:
            where = "NOT FOUND in this tree"
        rows.append((e["id"], e["kind"], e["process"], where))
    widths = [max(len(r[i]) for r in rows) for i in range(3)]
    return "\n".join(
        "  ".join(r[i].ljust(widths[i]) for i in range(3)) + "  " + r[3] for r in rows)


def render_show(entry, tree):
    out = [f"{entry['name']}  ({entry['process']})"]
    for a in entry["anchors"]:
        n, lines = _find(entry, a, tree)
        lo = max(1, n - a.get("before", 1))
        hi = min(len(lines), n + a.get("after", 10))
        out.append("")
        out.append(f"-- {a['file']}:{n}")
        for i in range(lo, hi + 1):
            out.append(f"{i:>4} | {lines[i - 1]}")
    out.append("")
    out.append(f"Look for: {entry['look']}")
    return "\n".join(out)


def add_note(path, entry_id, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps({"id": entry_id, "note": text}) + "\n")


def add_checked_note(mapping, path, entry_id, text):
    if entry_id not in {e["id"] for e in mapping["entries"]}:
        raise KeyError(entry_id)
    add_note(path, entry_id, text)


def _read_notes(path):
    notes = {}
    path = Path(path)
    if path.exists():
        for line in path.read_text().splitlines():
            rec = json.loads(line)
            notes[rec["id"]] = rec["note"]
    return notes


def render_notes(mapping, path):
    notes = _read_notes(path)
    ids = [e["id"] for e in mapping["entries"]]
    w = max(len(i) for i in ids + ["id"])
    out = [f"{'id'.ljust(w)}  note"]
    for i in ids:
        out.append(f"{i.ljust(w)}  {notes.get(i, '-')}")
    out.append(f"{sum(1 for i in ids if i in notes)} of {len(ids)} noted")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tree", default=str(DEFAULT_TREE), help="the vLLM source tree (default ../vllm-src)")
    p.add_argument("--map", default=str(DEFAULT_MAP))
    p.add_argument("--notes", default=str(DEFAULT_NOTES))
    sub = p.add_subparsers(dest="cmd")
    s = sub.add_parser("show"); s.add_argument("id")
    n = sub.add_parser("note"); n.add_argument("id"); n.add_argument("text")
    sub.add_parser("notes")
    sub.add_parser("check")
    a = p.parse_args(argv)
    mapping = load_map(a.map)
    if not (Path(a.tree) / "vllm").is_dir() and a.cmd in (None, "show", "check"):
        print(f"No source tree at {a.tree}. Run ./m3/fetch-source.sh first.", file=sys.stderr)
        return 2
    try:
        if a.cmd is None:
            print(render_list(mapping, a.tree))
        elif a.cmd == "show":
            entry = next((e for e in mapping["entries"] if e["id"] == a.id), None)
            if entry is None:
                print(f"No entry '{a.id}'. Ids: " + ", ".join(e["id"] for e in mapping["entries"]), file=sys.stderr)
                return 2
            print(render_show(entry, a.tree))
        elif a.cmd == "note":
            add_checked_note(mapping, a.notes, a.id, a.text)
            print(f"noted {a.id}")
        elif a.cmd == "notes":
            print(render_notes(mapping, a.notes))
        elif a.cmd == "check":
            problems = check_all(mapping, a.tree)
            for pr in problems:
                print("MISSING", pr)
            print(f"{len(mapping['entries']) - len(problems)} of {len(mapping['entries'])} entries resolve")
            return 1 if problems else 0
    except KeyError as e:
        print(f"No entry {e}. Ids: " + ", ".join(x["id"] for x in mapping["entries"]), file=sys.stderr)
        return 2
    except Missing as e:
        print("NOT FOUND:", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
