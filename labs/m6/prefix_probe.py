"""The module 6 harness: send prompts that share a start, and read what the engine reused.

It talks to any chat completions endpoint (SGLang, or the toy radix server on the laptop route).
Everything that makes a comparison fair is locked in this file: the texts, the token limit, the
temperature, a flush before each measurement, one primer request, a warm-up, and at least three
repetitions in an order that changes from one repetition to the next.

  prefix_probe.py send --kind cold|identical|partly|unrelated   one request, one line
  prefix_probe.py kinds                                         identical, partly shared, unrelated
  prefix_probe.py classes --prefix distinct|shared              two traffic classes, one prefix choice
  prefix_probe.py layout --template FILE --seed N               does the template keep the shared start?
  prefix_probe.py json                                          the same question with and without a JSON schema

Set M6_BASE_URL or pass --base-url to use another address than http://127.0.0.1:8000.
"""
import argparse
import http.client
import json
import os
import random
import statistics
import time
from urllib.parse import urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
MAX_TOKENS = 8
QUESTION_A = "How do I restart my router?"
KIND_LABEL = {"cold": "cold", "identical": "identical", "partly": "partly shared", "unrelated": "unrelated"}
QUESTIONS = [
    "How do I restart my router?", "Which plan includes a static address?", "Why is my bill higher this month?",
    "Can I book a technician for Saturday?", "What does a red light on the router mean?",
    "How fast is the Plus plan?", "Can I change my plan today?", "Where do I find my ticket number?",
]
PLANS = ["Basic", "Plus", "Max"]
SCHEMA = {"type": "object", "additionalProperties": False, "required": ["category", "urgent"],
          "properties": {"category": {"type": "string", "enum": ["billing", "outage", "other"]},
                         "urgent": {"type": "boolean"}}}
JSON_QUESTION = ('Classify this message and answer as JSON with the fields "category" (billing, outage or other) '
                 'and "urgent" (true or false): "My internet has been down since morning."')


def _read(name):
    with open(os.path.join(HERE, name)) as f:
        return f.read().strip()


def kind_messages():
    """Same question every time. What changes is how much of the start of the system text is the same:
    identical = all of it, partly = the first half of the rules, then different rules; unrelated = none."""
    policy, other = _read("policy.txt").splitlines(), _read("other.txt").splitlines()
    half = len(policy) // 2
    revised = policy[:half] + other[half:]
    mk = lambda lines: [{"role": "system", "content": "\n".join(lines)}, {"role": "user", "content": QUESTION_A}]
    return {"cold": mk(policy), "identical": mk(policy), "partly": mk(revised), "unrelated": mk(other)}


def kind_order(rep):
    base = ["identical", "partly", "unrelated"]
    k = (rep - 1) % 3
    order = base[k:] + base[:k]
    return order[::-1] if rep % 2 == 0 else order


# ------------------------------------------------------------------ one request

def flush(base_url):
    u = urlparse(base_url)
    c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=30)
    try:
        c.request("POST", "/flush_cache")
        resp = c.getresponse()
        resp.read()
        return resp.status == 200
    finally:
        c.close()


def send(base_url, model, messages, max_tokens=MAX_TOKENS, response_format=None, timeout=120):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}}
    if response_format:
        body["response_format"] = response_format
    u = urlparse(base_url)
    r = {"status": "failed", "http_status": None, "prompt_tokens": None, "completion_tokens": None,
         "cached_tokens": None, "ttft_ms": None, "total_ms": None, "finish_reason": None, "text": ""}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    ms = lambda: round((time.perf_counter() - t0) * 1000, 3)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        resp = conn.getresponse()
        r["http_status"] = resp.status
        if resp.status == 200:
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.decode().strip()
                if not line.startswith("data: "):
                    continue
                if line == "data: [DONE]":
                    resp.read()  # drain the end of the reply so the server closes cleanly
                    break
                ev = json.loads(line[6:])
                if ev.get("usage"):
                    use = ev["usage"]
                    r["prompt_tokens"], r["completion_tokens"] = use.get("prompt_tokens"), use.get("completion_tokens")
                    det = use.get("prompt_tokens_details")
                    r["cached_tokens"] = det.get("cached_tokens") if det else None
                for ch in ev.get("choices") or []:
                    r["finish_reason"] = ch.get("finish_reason") or r["finish_reason"]
                    text = (ch.get("delta") or {}).get("content") or ""
                    if text:
                        r["text"] += text
                        if r["ttft_ms"] is None:
                            r["ttft_ms"] = ms()
            r["total_ms"] = ms()
            if r["finish_reason"] and r["ttft_ms"] is not None:
                r["status"] = "ok"
        else:
            resp.read()
    except (OSError, http.client.HTTPException, ValueError):
        pass
    finally:
        conn.close()
    return r


def _append(out, rec):
    if out:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        with open(out, "a") as f:
            f.write(json.dumps(rec) + "\n")


def _med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def medians(recs, field):
    out = {}
    for k in {r["kind"] for r in recs}:
        out[k] = _med([r[field] for r in recs if r["kind"] == k])
    return out


# ------------------------------------------------------------------ kinds

def run_kinds(base_url, model, reps=3, out=None):
    """Warm-up, then per repetition and per kind: flush, send the primer, send the probe."""
    msgs = kind_messages()
    flush(base_url)
    send(base_url, model, msgs["cold"])  # warm-up of the code path, not of the prefix cache
    recs = []
    for rep in range(1, reps + 1):
        for kind in kind_order(rep):
            flush(base_url)
            primer = send(base_url, model, msgs["cold"])
            rec = dict(rep=rep, kind="cold", **primer)
            recs.append(rec)
            _append(out, rec)
            probe = send(base_url, model, msgs[kind])
            rec = dict(rep=rep, kind=kind, **probe)
            recs.append(rec)
            _append(out, rec)
    return recs


def _fmt(v, nd=1):
    return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def kinds_table(recs):
    rows = [("kind", "prompt_tokens", "reused_tokens", "reused", "ttft_ms")]
    pt, ct, tt = medians(recs, "prompt_tokens"), medians(recs, "cached_tokens"), medians(recs, "ttft_ms")
    for k in ("cold", "identical", "partly", "unrelated"):
        if k not in pt:
            continue
        pct = None if ct[k] is None or not pt[k] else 100 * ct[k] / pt[k]
        rows.append((KIND_LABEL[k], _fmt(pt[k], 0), _fmt(ct[k], 0), "-" if pct is None else f"{pct:.0f}%", _fmt(tt[k])))
    w = [max(len(r[i]) for r in rows) for i in range(5)]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    n = len({r["rep"] for r in recs})
    lines.append(f"(median of {n} repetitions; each probe follows a flush and one primer request)")
    return "\n".join(lines)


# ------------------------------------------------------------------ classes (optional B)

def _long_messages(i, prefix):
    policy = _read("policy.txt")
    system = policy if prefix == "shared" else f"Policy copy {i}. " + policy
    return [{"role": "system", "content": system}, {"role": "user", "content": QUESTIONS[i % len(QUESTIONS)]}]


def _short_messages(i):
    return [{"role": "system", "content": "Answer in one line."},
            {"role": "user", "content": f"{QUESTIONS[i % len(QUESTIONS)]} (case {i})"}]


def run_classes(base_url, model, prefix="shared", n=12, out=None):
    flush(base_url)
    recs = []
    for i in range(n):
        for cls, msgs in (("long", _long_messages(i, prefix)), ("short", _short_messages(i))):
            rec = dict(cls=cls, prefix=prefix, i=i, **send(base_url, model, msgs))
            recs.append(rec)
            _append(out, rec)
    return recs


def class_summary(recs):
    out = {}
    for cls in ("long", "short"):
        rs = [r for r in recs if r["cls"] == cls]
        if not rs:
            continue
        pt = sum(r["prompt_tokens"] or 0 for r in rs)
        ct = sum(r["cached_tokens"] or 0 for r in rs)
        out[cls] = {"n": len(rs), "prompt_tokens": pt, "reused_tokens": ct,
                    "reused_pct": 100 * ct / pt if pt else 0.0, "ttft_ms": _med([r["ttft_ms"] for r in rs]),
                    "ok": sum(1 for r in rs if r["status"] == "ok")}
    return out


def classes_table(recs):
    s = class_summary(recs)
    rows = [("class", "requests", "prompt_tokens", "reused_tokens", "reused", "ttft_ms", "ok")]
    for cls in ("short", "long"):
        if cls in s:
            v = s[cls]
            rows.append((cls, str(v["n"]), str(v["prompt_tokens"]), str(v["reused_tokens"]),
                         f"{v['reused_pct']:.0f}%", _fmt(v["ttft_ms"]), str(v["ok"])))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    prefix = recs[0]["prefix"] if recs else "-"
    return f"long-class prefix: {prefix}\n" + "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)


# ------------------------------------------------------------------ layout (optional C)

def session_mix(seed, n):
    rng = random.Random(seed)
    return [(f"S-{rng.randint(1000, 9999)}", rng.choice(PLANS), rng.choice(QUESTIONS)) for _ in range(n)]


def run_layout(base_url, model, template_path, sessions=8, seed=1, out=None):
    with open(template_path) as f:
        template = f.read().strip()
    policy = _read("policy.txt")
    build = lambda s, p, q: [{"role": "system", "content": template.format(policy=policy, session=s, plan=p)},
                             {"role": "user", "content": q}]
    flush(base_url)
    send(base_url, model, build("S-0000", "Basic", QUESTIONS[0]))  # primer: the first session ever seen
    recs = []
    for i, (sid, plan, q) in enumerate(session_mix(seed, sessions)):
        rec = dict(i=i, session=sid, seed=seed, first_line=template.splitlines()[0], **send(base_url, model, build(sid, plan, q)))
        recs.append(rec)
        _append(out, rec)
    return recs


def layout_summary(recs):
    pt = sum(r["prompt_tokens"] or 0 for r in recs)
    ct = sum(r["cached_tokens"] or 0 for r in recs)
    return {"n": len(recs), "prompt_tokens": pt, "reused_tokens": ct, "reused_pct": 100 * ct / pt if pt else 0.0,
            "ttft_ms": _med([r["ttft_ms"] for r in recs])}


def layout_table(recs, template_path):
    s = layout_summary(recs)
    seed = recs[0]["seed"] if recs else "-"
    first = recs[0]["first_line"] if recs else "-"
    rows = [("prompt_tokens", "reused_tokens", "reused", "ttft_ms"),
            (str(s["prompt_tokens"]), str(s["reused_tokens"]), f"{s['reused_pct']:.0f}%", _fmt(s["ttft_ms"]))]
    w = [max(len(r[i]) for r in rows) for i in range(4)]
    body = "\n".join("  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows)
    return (f"template {os.path.basename(template_path)}, first line: {first}\n"
            f"session mix: seed {seed}, {s['n']} requests\n{body}")


# ------------------------------------------------------------------ json (optional D)

def run_json(base_url, model, n=5, out=None):
    msgs = [{"role": "user", "content": JSON_QUESTION}]
    rf = {"type": "json_schema", "json_schema": {"name": "ticket", "schema": SCHEMA}}
    recs = []
    for i in range(n + 1):  # the first pair is a warm-up (a new schema may be compiled once)
        for mode, fmt in (("plain", None), ("schema", rf)):
            rec = dict(i=i, mode=mode, **send(base_url, model, msgs, max_tokens=60, response_format=fmt))
            if i > 0:
                recs.append(rec)
                _append(out, rec)
    return recs


def _parses(text):
    try:
        obj = json.loads(text)
        return isinstance(obj, dict) and set(SCHEMA["required"]) <= set(obj)
    except ValueError:
        return False


def json_summary(recs):
    out = {}
    for mode in ("plain", "schema"):
        rs = [r for r in recs if r["mode"] == mode]
        itl = [(r["total_ms"] - r["ttft_ms"]) / (r["completion_tokens"] - 1) for r in rs
               if r["total_ms"] and r["ttft_ms"] is not None and (r["completion_tokens"] or 0) > 1]
        out[mode] = {"n": len(rs), "completion_tokens": _med([r["completion_tokens"] for r in rs]),
                     "ttft_ms": _med([r["ttft_ms"] for r in rs]), "total_ms": _med([r["total_ms"] for r in rs]),
                     "itl_ms": _med(itl), "parses": sum(1 for r in rs if _parses(r["text"]))}
    return out


def json_table(recs):
    s = json_summary(recs)
    rows = [("mode", "requests", "tokens", "ttft_ms", "total_ms", "itl_ms", "parses")]
    for mode in ("plain", "schema"):
        v = s[mode]
        rows.append((mode, str(v["n"]), _fmt(v["completion_tokens"], 0), _fmt(v["ttft_ms"]), _fmt(v["total_ms"]),
                     _fmt(v["itl_ms"], 2), f"{v['parses']}/{v['n']}"))
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    lines = ["  ".join(c.ljust(w[i]) for i, c in enumerate(r)).rstrip() for r in rows]
    lines.append("(medians; itl_ms = (total - ttft) / (tokens - 1))")
    return "\n".join(lines)


# ------------------------------------------------------------------ command line

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default=os.environ.get("M6_BASE_URL", "http://127.0.0.1:8000"))
    ap.add_argument("--model", default="small")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("send")
    s.add_argument("--kind", choices=list(KIND_LABEL), required=True)
    k = sub.add_parser("kinds")
    k.add_argument("--reps", type=int, default=3)
    k.add_argument("--out", default="m6/out/kinds.jsonl")
    c = sub.add_parser("classes")
    c.add_argument("--prefix", choices=["distinct", "shared"], required=True)
    c.add_argument("--requests", type=int, default=12)
    c.add_argument("--out", default="m6/out/classes.jsonl")
    ly = sub.add_parser("layout")
    ly.add_argument("--template", default=os.path.join(HERE, "template.txt"))
    ly.add_argument("--sessions", type=int, default=8)
    ly.add_argument("--seed", type=int, default=1)
    ly.add_argument("--out", default="m6/out/layout.jsonl")
    j = sub.add_parser("json")
    j.add_argument("--requests", type=int, default=5)
    j.add_argument("--out", default="m6/out/json.jsonl")
    a = ap.parse_args(argv)

    if a.cmd == "send":
        r = send(a.base_url, a.model, kind_messages()[a.kind])
        print(f"{a.kind:<10} prompt_tokens {_fmt(r['prompt_tokens'])}  reused_tokens {_fmt(r['cached_tokens'])}  ttft_ms {_fmt(r['ttft_ms'])}")
    elif a.cmd == "kinds":
        recs = run_kinds(a.base_url, a.model, a.reps, a.out)
        print(kinds_table(recs))
    elif a.cmd == "classes":
        recs = run_classes(a.base_url, a.model, a.prefix, a.requests, a.out)
        print(classes_table(recs))
    elif a.cmd == "layout":
        recs = run_layout(a.base_url, a.model, a.template, a.sessions, a.seed, a.out)
        print(layout_table(recs, a.template))
    elif a.cmd == "json":
        recs = run_json(a.base_url, a.model, a.requests, a.out)
        print(json_table(recs))


if __name__ == "__main__":
    main()
