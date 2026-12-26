#!/usr/bin/env python3
"""A small behaviour suite for an OpenAI-compatible chat endpoint.

A case is one request and the checks its reply must pass. You write the cases once, in a JSON file,
and run the same file against each engine:

  python m7/behaviour_suite.py run --base-url http://localhost:8000/vllm --label vllm
  python m7/behaviour_suite.py run --base-url http://localhost:8000/sglang --label sglang
  python m7/behaviour_suite.py compare m7/out/vllm.json m7/out/sglang.json

Every check sits on one of four levels, each stronger than the one before:
  arrives  the reply came back with the status and finish reason you expect
  parses   the tool arguments or the answer parse as JSON
  fits     they fit the schema in your request
  right    the value is the right one, and the answer is really there

The suite never streams and measures no time: it asks whether the answers behave the same, not how fast.
Python standard library only (the schema check comes from module 2's client).
"""
import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "m2"))
from api_client import validate  # noqa: E402  the module 2 schema check

LEVELS = ("arrives", "parses", "fits", "right")
THINKING_KEYS = ("reasoning", "reasoning_content")


# ---------------------------------------------------------------- reading a reply

def _message(reply):
    try:
        return reply["body"]["choices"][0]["message"] or {}
    except (KeyError, IndexError, TypeError):
        return {}


def _finish(reply):
    try:
        return reply["body"]["choices"][0]["finish_reason"]
    except (KeyError, IndexError, TypeError):
        return None


def _answer(msg):
    return msg.get("content") or ""


def _thinking(msg):
    for key in THINKING_KEYS:
        if msg.get(key):
            return key, msg[key]
    return None, ""


def _first_call(msg):
    calls = msg.get("tool_calls") or []
    return calls[0] if calls else None


def _tool_schema(request, call):
    name = (call.get("function") or {}).get("name")
    tools = request.get("tools") or []
    for t in tools:
        if (t.get("function") or {}).get("name") == name:
            return (t["function"].get("parameters")) or {}
    return ((tools[0].get("function") or {}).get("parameters") or {}) if tools else {}


def _error_text(reply):
    body = reply.get("body")
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        return body["error"].get("message", "")
    return ""


# ---------------------------------------------------------------- the checks
# Each check returns (level, passed, why). `why` is for a person: what was seen.

def _status(c, req, rep, msg):
    got = rep.get("status")
    if got == c.get("equals", 200):
        return "arrives", True, f"HTTP {got}"
    extra = _error_text(rep)
    return "arrives", False, f"expected HTTP {c.get('equals', 200)}, got {got}" + (f" ({extra})" if extra else "")


def _finish_reason(c, req, rep, msg):
    got = _finish(rep)
    return "arrives", got == c["equals"], f"finish_reason is {got}" if got == c["equals"] else \
        f"finish_reason: expected {c['equals']}, got {got}"


def _answer_not_empty(c, req, rep, msg):
    if _answer(msg).strip():
        return "right", True, "the final answer has text"
    if _finish(rep) == "length" and _thinking(msg)[1]:
        return "right", False, ("cut off while thinking: finish_reason is length, "
                                "there is thinking text and no final answer")
    return "right", False, "the final answer is empty"


def _answer_contains(c, req, rep, msg):
    ok = c["text"] in _answer(msg)
    return "right", ok, f"the answer holds '{c['text']}'" if ok else f"the answer does not hold '{c['text']}'"


def _answer_not_contains(c, req, rep, msg):
    ok = c["text"] not in _answer(msg)
    return "right", ok, f"the answer is free of '{c['text']}'" if ok else f"the answer still holds '{c['text']}'"


def _tool_call_name(c, req, rep, msg):
    call = _first_call(msg)
    if call is None:
        return "right", False, "no tool call in the reply"
    got = (call.get("function") or {}).get("name")
    return "right", got == c["equals"], f"tool call is {got}" if got == c["equals"] else \
        f"tool call: expected {c['equals']}, got {got}"


def _args(call):
    """Return (parsed, problem). The arguments must be one JSON string that holds an object."""
    raw = (call.get("function") or {}).get("arguments")
    if not isinstance(raw, str):
        return None, f"arguments should be one JSON string, got {type(raw).__name__}"
    try:
        value = json.loads(raw)
    except ValueError as e:
        return None, f"the arguments are not valid JSON: {e}"
    return value, None


def _tool_args_parse(c, req, rep, msg):
    call = _first_call(msg)
    if call is None:
        return "parses", False, "no tool call in the reply"
    _, problem = _args(call)
    return "parses", problem is None, problem or "the arguments parse as JSON"


def _tool_args_schema(c, req, rep, msg):
    call = _first_call(msg)
    if call is None:
        return "fits", False, "no tool call in the reply"
    value, problem = _args(call)
    if problem:
        return "fits", False, problem
    problems = validate(value, _tool_schema(req, call))
    return "fits", not problems, "; ".join(problems) if problems else "the arguments fit the tool's schema"


def _tool_arg_equals(c, req, rep, msg):
    call = _first_call(msg)
    if call is None:
        return "right", False, "no tool call in the reply"
    value, problem = _args(call)
    if problem:
        return "right", False, problem
    got = value.get(c["name"]) if isinstance(value, dict) else None
    if got == c["value"]:
        return "right", True, f"{c['name']} is {got}"
    return "right", False, f"{c['name']}: expected {c['value']}, got {got}"


def _reasoning_field_filled(c, req, rep, msg):
    names = c["field"] if isinstance(c["field"], list) else [c["field"]]
    found = next((n for n in names if msg.get(n)), None)
    if found is None:
        have = ", ".join(sorted(msg)) or "nothing"
        return "right", False, f"no thinking text in {' or '.join(repr(n) for n in names)} (the message has: {have})"
    if msg[found] in _answer(msg):
        return "right", False, f"the answer still holds the thinking text from '{found}'"
    return "right", True, f"thinking text is in '{found}', apart from the answer"


def _no_reasoning(c, req, rep, msg):
    key, text = _thinking(msg)
    return "right", not text, "no thinking text in the reply" if not text else f"thinking text found in '{key}'"


def _answer_parses(c, req, rep, msg):
    try:
        json.loads(_answer(msg))
    except ValueError as e:
        return "parses", False, f"the answer does not parse as JSON: {e}"
    return "parses", True, "the answer parses as JSON"


def _answer_fits(c, req, rep, msg):
    schema = ((req.get("response_format") or {}).get("json_schema") or {}).get("schema")
    if schema is None:
        return "fits", False, "the request has no response_format schema to check against"
    try:
        value = json.loads(_answer(msg))
    except ValueError as e:
        return "fits", False, f"the answer does not parse as JSON: {e}"
    problems = validate(value, schema)
    return "fits", not problems, "; ".join(problems) if problems else "the answer fits the schema"


CHECKS = {
    "status": _status, "finish_reason": _finish_reason, "answer_not_empty": _answer_not_empty,
    "answer_contains": _answer_contains, "answer_not_contains": _answer_not_contains,
    "tool_call_name": _tool_call_name, "tool_args_parse": _tool_args_parse,
    "tool_args_schema": _tool_args_schema, "tool_arg_equals": _tool_arg_equals,
    "reasoning_field_filled": _reasoning_field_filled, "no_reasoning": _no_reasoning,
    "answer_parses": _answer_parses, "answer_fits": _answer_fits,
}


def evaluate(case, reply):
    """Run every check of a case against one reply. Return a list of {kind, level, passed, why}."""
    request = case.get("request", {})
    out = []
    if reply.get("status") is None:
        why = reply.get("error") or "no reply"
        return [{"kind": "status", "level": "arrives", "passed": False, "why": why}]
    msg = _message(reply)
    for c in case["checks"]:
        fn = CHECKS.get(c["kind"])
        if fn is None:
            out.append({"kind": c["kind"], "level": "arrives", "passed": False,
                        "why": f"unknown check kind '{c['kind']}'"})
            continue
        try:
            level, passed, why = fn(c, request, reply, msg)
        except (KeyError, TypeError, AttributeError) as e:
            level, passed, why = "arrives", False, f"the check could not run ({type(e).__name__}: {e})"
        out.append({"kind": c["kind"], "level": level, "passed": passed, "why": why})
    return out


# ---------------------------------------------------------------- cases and requests

def fill(value, variables):
    """Replace {name} in every string of a request. A {name} with no value is an error."""
    if isinstance(value, str):
        for k, v in variables.items():
            value = value.replace("{" + k + "}", v)
        left = re.search(r"\{[a-z_][a-z0-9_]*\}", value)
        if left:
            raise KeyError(left.group(0))
        return value
    if isinstance(value, list):
        return [fill(v, variables) for v in value]
    if isinstance(value, dict):
        return {k: fill(v, variables) for k, v in value.items()}
    return value


def load_cases(paths):
    cases, seen = [], set()
    for path in paths:
        try:
            data = json.loads(Path(path).read_text())
        except ValueError as e:
            raise ValueError(f"{path}: not valid JSON ({e})") from e
        for c in data.get("cases", []):
            for key in ("id", "request", "checks"):
                if key not in c:
                    raise ValueError(f"{path}: a case is missing '{key}' ({c.get('id', 'no id')})")
            if c["id"] in seen:
                raise ValueError(f"{path}: duplicate case id '{c['id']}'")
            seen.add(c["id"])
            cases.append(c)
    return cases


def send(base_url, request, timeout=30):
    """POST one chat request. Never raises: a failure comes back as a reply with no status."""
    data = json.dumps(request).encode()
    req = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode()
            status = r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode(), e.code
    except (urllib.error.URLError, OSError) as e:
        return {"status": None, "body": None, "raw": "", "error": f"could not reach {base_url}: {e}"}
    try:
        body = json.loads(raw)
    except ValueError:
        body = None
    return {"status": status, "body": body, "raw": raw}


def run_cases(cases, base_url, label, variables=None, timeout=30):
    results = []
    for case in cases:
        try:
            request = fill(case["request"], variables or {})
        except KeyError as e:
            checks = [{"kind": "status", "level": "arrives", "passed": False,
                       "why": f"the request has a placeholder {e.args[0]} with no value (pass --set)"}]
            results.append({"id": case["id"], "passed": False, "checks": checks, "reply": {}})
            continue
        if "model" not in request:
            request["model"] = "small"
        reply = send(base_url, request, timeout)
        checks = evaluate({**case, "request": request}, reply)
        msg = _message(reply)
        results.append({"id": case["id"], "passed": all(c["passed"] for c in checks), "checks": checks,
                        "reply": {"status": reply.get("status"), "finish_reason": _finish(reply),
                                  "answer": _answer(msg), "thinking_field": _thinking(msg)[0],
                                  "has_tool_call": bool(_first_call(msg))}})
    return {"label": label, "base_url": base_url, "cases": results}


# ---------------------------------------------------------------- what is printed

def format_run(res):
    lines = [f"suite {res['label']}  {res['base_url']}"]
    for c in res["cases"]:
        if c["passed"]:
            lines.append(f"PASS  {c['id']}")
            continue
        lines.append(f"FAIL  {c['id']}")
        for k in c["checks"]:
            mark = "ok  " if k["passed"] else "FAIL"
            lines.append(f"        {mark}  {k['level']:<8} {k['why']}")
    passed = sum(1 for c in res["cases"] if c["passed"])
    lines.append(f"{res['label']}: {passed} passed, {len(res['cases']) - passed} failed")
    return "\n".join(lines)


def _first_failure(case):
    for k in case["checks"]:
        if not k["passed"]:
            return f"{k['kind']}: {k['why']}"
    return ""


def compare(a, b):
    """Return (text, number of cases that pass on one run and fail on the other)."""
    la, lb = a["label"], b["label"]
    by_a = {c["id"]: c for c in a["cases"]}
    by_b = {c["id"]: c for c in b["cases"]}
    ids = list(by_a) + [i for i in by_b if i not in by_a]
    width = max([len(i) for i in ids] + [4])
    mark = lambda c: "-" if c is None else ("PASS" if c["passed"] else "FAIL")
    lines = [f"{'case':<{width}}  {la:<6} {lb}"]
    differ, both = 0, []
    notes = []
    for i in ids:
        ca, cb = by_a.get(i), by_b.get(i)
        lines.append(f"{i:<{width}}  {mark(ca):<6} {mark(cb)}")
        pa, pb = (ca or {}).get("passed"), (cb or {}).get("passed")
        if pa != pb:
            differ += 1
            for name, c in ((la, ca), (lb, cb)):
                if c is not None and not c["passed"]:
                    notes.append(f"  {name}: {_first_failure(c)}")
        elif pa is False:
            both.append(i)
    lines += notes
    if both:
        lines.append("fails on both: " + ", ".join(both) + "  (look at the request before the engines)")
    lines.append(f"{differ} of {len(ids)} cases differ" if differ else "no case differs")
    return "\n".join(lines), differ


# ---------------------------------------------------------------- the command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run the cases against one endpoint")
    r.add_argument("--base-url", required=True, help="for example http://localhost:8000/vllm (no /v1)")
    r.add_argument("--label", required=True, help="a short name for this run, such as vllm")
    r.add_argument("--cases", nargs="+", default=[str(HERE / "cases.json")], help="one or more case files")
    r.add_argument("--set", action="append", default=[], metavar="NAME=VALUE",
                   help="fill a {name} placeholder in the cases")
    r.add_argument("--out", help="results file (default m7/out/<label>.json)")
    r.add_argument("--timeout", type=float, default=30)
    c = sub.add_parser("compare", help="show where two results files differ")
    c.add_argument("first")
    c.add_argument("second")
    a = ap.parse_args(argv)

    if a.cmd == "compare":
        try:
            first, second = (json.loads(Path(p).read_text()) for p in (a.first, a.second))
        except (OSError, ValueError) as e:
            print(f"could not read a results file: {e}", file=sys.stderr)
            return 2
        text, differ = compare(first, second)
        print(text)
        return 1 if differ else 0

    variables = {}
    for item in a.set:
        if "=" not in item:
            print(f"--set needs NAME=VALUE, got '{item}'", file=sys.stderr)
            return 2
        k, v = item.split("=", 1)
        variables[k] = v
    try:
        cases = load_cases(a.cases)
    except (OSError, ValueError) as e:
        print(f"cases file problem: {e}", file=sys.stderr)
        return 2
    res = run_cases(cases, a.base_url, a.label, variables, a.timeout)
    out = Path(a.out) if a.out else HERE / "out" / f"{a.label}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2) + "\n")
    print(format_run(res))
    print(f"saved to {os.path.relpath(out)}")
    return 0 if all(c["passed"] for c in res["cases"]) else 1


if __name__ == "__main__":
    sys.exit(main())
