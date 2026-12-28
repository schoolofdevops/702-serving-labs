#!/usr/bin/env python3
"""Extract the GPU-route blocks of a lab page: the command fences followed by the italic "GPU route block" line.

  python3 extract.py <repo>/site/docs/m2-.../lab.md            # JSON: all command blocks, marker lines, default anchors
  python3 extract.py <lab.md> --cmd <block-id>                 # print one block's command text (what run.sh executes)
  python3 extract.py <lab.md> --inline <marker-line>           # the command in backticks in the paragraph above a marker

Ids come from video/pipeline/lab.py (the same ids the walkthrough cues use), so results fold back by id.
Exits with a message on stderr when a block cannot be matched to the page.
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]                      # labs/tools/gpu-run -> repo root


def _labmod():
    """video/pipeline/lab.py, imported when a page is read (the GPU host has no video/: it uses extracted/*.json)."""
    sys.path.insert(0, str(REPO / "video"))
    from pipeline import lab
    return lab

MARK = re.compile(r"^_GPU route block:")


def fences(text):
    """[(first_line_no, body_lines)] of every fenced block, in page order."""
    lines = text.splitlines()
    out, i = [], 0
    while i < len(lines):
        if re.match(r"\s*```", lines[i]):
            start, body, i = i, [], i + 1
            while i < len(lines) and lines[i].strip() != "```":
                body.append(lines[i].rstrip())
                i += 1
            out.append((start + 1, body))
        i += 1
    return out


def extract(page):
    """Every marker line is anchored to the nearest command block above it (its page line and pipeline.lab id).
    A marker whose command is not that block is listed in blocks.tsv with an explicit anchor id."""
    text = Path(page).read_text()
    lines = text.splitlines()
    lab = _labmod().parse(text)
    cmds = [(s, b) for s in lab["steps"] for b in s["blocks"] if b["kind"] == "cmd"]
    # give every command block its page line: command blocks appear in the page in the order pipeline.lab lists them
    placed, k = [], 0
    for line_no, body in fences(text):
        if k < len(cmds) and [l.rstrip() for l in cmds[k][1]["lines"]] == body:
            placed.append((line_no, cmds[k]))
            k += 1
    if k != len(cmds):
        sys.exit(f"extract: {page}: matched {k} of {len(cmds)} command blocks to page lines")
    blocks = {b["id"]: {"id": b["id"], "line": ln, "optional": bool(s.get("optional")),
                        "step": s["title"], "cmd": "\n".join(b["lines"])} for ln, (s, b) in placed}
    marks = [i + 1 for i, l in enumerate(lines) if MARK.match(l.strip())]
    anchors = []
    for m in marks:
        above = [(ln, c) for ln, c in placed if ln < m]
        anchors.append({"marker_line": m, "anchor": above[-1][1][1]["id"] if above else None})
    files = {b["id"]: {"path": b["path"], "lines": b["lines"]}
             for st in lab["steps"] for b in st["blocks"] if b["kind"] == "file"}
    return {"blocks": blocks, "order": [b["id"] for _, (_, b) in placed], "markers": anchors, "files": files}


def inline(page, marker_line):
    """The command in backticks in the paragraph right above a marker line (a GPU command the page gives in prose)."""
    para = []
    for l in reversed(Path(page).read_text().splitlines()[:marker_line - 1]):
        if not l.strip() and para:
            break
        if l.strip():
            para.append(l)
    spans = re.findall(r"`([^`]+)`", " ".join(reversed(para)))
    spans = [x for x in spans if re.match(r"(uv run|\./|curl|docker|python)", x)]
    if not spans:
        sys.exit(f"extract: no command in backticks above line {marker_line} of {page}")
    return spans[-1]


if __name__ == "__main__":
    a = sys.argv[1:]
    res = extract(a[0])
    if len(a) == 3 and a[1] == "--cmd":
        if a[2] not in res["blocks"]:
            sys.exit(f"extract: {a[0]} has no command block {a[2]}")
        print(res["blocks"][a[2]]["cmd"])
    elif len(a) == 3 and a[1] == "--inline":
        print(inline(a[0], int(a[2])))
    else:
        print(json.dumps(res, indent=1))
