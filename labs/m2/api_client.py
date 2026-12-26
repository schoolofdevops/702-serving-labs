#!/usr/bin/env python3
"""Send one streaming request and record what happened, including how it failed.

The client does five jobs that a plain chat client skips:
  1. checks the answer in three steps (stopped normally, parses as JSON, fits the schema)
  2. cancels a stream after N events by closing the connection
  3. keeps thinking text (reasoning / reasoning_content) apart from the answer
  4. names every failure and retries only the ones worth a retry
  5. records, per request, the first-content, last-content and completion times and the
     tokens in the first event

Times are milliseconds from the moment the request is sent. Python standard library only.
One record per attempt is appended to a JSON-lines file.
"""
import argparse
import http.client
import json
import os
import sys
import time
from urllib.parse import urlparse

RETRYABLE = {"timeout", "server_error", "stream_cut", "stream_error"}
THINKING_KEYS = ("reasoning", "reasoning_content")


def parse_sse_line(line):
    """Return the parsed JSON, the string "[DONE]", or None for a comment or blank line.
    The same reader as module 1's stream client."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    return "[DONE]" if payload == "[DONE]" else json.loads(payload)


# ---------------------------------------------------------------- the schema check

_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}


def _type_name(v):
    for name in ("boolean", "integer", "number", "string", "array", "object", "null"):
        if _TYPES[name](v):
            return name
    return type(v).__name__


def validate(value, schema, path="$"):
    """Return a list of problems; empty means the value fits. Supports a small, common subset of
    JSON Schema: type, enum, required, properties, additionalProperties and items."""
    errors = []
    t = schema.get("type")
    if t and not _TYPES.get(t, lambda v: True)(value):
        return [f"{path}: expected {t}, got {_type_name(value)}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: {value!r} is not one of {schema['enum']}")
    if isinstance(value, dict):
        for name in schema.get("required", []):
            if name not in value:
                errors.append(f"{path}: missing required field {name!r}")
        props = schema.get("properties", {})
        for name, sub in props.items():
            if name in value:
                errors.extend(validate(value[name], sub, f"{path}.{name}"))
        if schema.get("additionalProperties") is False:
            for name in value:
                if name not in props:
                    errors.append(f"{path}: unexpected field {name!r}")
    if isinstance(value, list) and "items" in schema:
        for i, item in enumerate(value):
            errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    return errors


# ---------------------------------------------------------------- the checks

def classify(r, schema):
    """Return (failure_class, detail) for a finished attempt, or (None, "") when it is fine.

    Transport first (status, timeout, an error inside the stream, a stream that just stops),
    then the three checks on the answer: stopped normally, parses, fits the schema."""
    status = r["http_status"]
    if status is not None and status >= 400:
        return ("request_rejected" if status < 500 else "server_error"), str(r.get("http_error") or "")
    if r["timed_out"]:
        return "timeout", "no event arrived before the client's timeout"
    if r["error_event"]:
        return "stream_error", str(r["error_event"].get("message", r["error_event"]))
    if not r["done"] and r["finish_reason"] is None:
        return "stream_cut", "the stream ended with no finish reason and no end marker"
    content = r["content"]
    if schema is not None:
        if r["finish_reason"] == "length":
            return "length_cut", "finish_reason is length: the reply stopped at the token limit"
        try:
            parsed = json.loads(content)
        except ValueError as e:
            return "bad_json", f"the answer does not parse as JSON: {e}"
        problems = validate(parsed, schema)
        if problems:
            return "schema_mismatch", "; ".join(problems)
        return None, ""
    if not content:
        return "empty_answer", "the answer is empty (finish_reason " + str(r["finish_reason"]) + ")"
    return None, ""


# ---------------------------------------------------------------- one attempt

def _next_id(records):
    n = 0
    if records and os.path.exists(records):
        with open(records) as f:
            n = len({json.loads(l)["request_id"] for l in f if l.strip()})
    return f"r{n + 1}"


def _first_tokens(choice):
    lp = choice.get("logprobs") or {}
    items = lp.get("content") if lp.get("content") is not None else lp.get("tokens")
    return len(items) if items is not None else None


def _attempt(base_url, model, prompt, fmt, schema, max_tokens, logprobs, cancel_after, timeout, fault):
    u = urlparse(base_url)
    if fmt == "chat":
        path = "/v1/chat/completions"
        body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    else:
        path = "/v1/completions"
        body = {"model": model, "prompt": prompt}
    body.update({"max_tokens": max_tokens, "stream": True, "stream_options": {"include_usage": True}})
    if fmt == "chat" and schema is not None:
        body["response_format"] = {"type": "json_schema",
                                   "json_schema": {"name": "answer", "schema": schema}}
    if logprobs:
        body["logprobs"] = True
    headers = {"Content-Type": "application/json"}
    if fault:
        headers["X-Mock-Fault"] = fault

    r = {"http_status": None, "http_error": None, "finish_reason": None, "done": False,
         "error_event": None, "timed_out": False, "usage": None, "cancelled": False,
         "content": "", "reasoning": "", "first_reasoning_ms": None, "first_content_ms": None,
         "last_content_ms": None, "completion_ms": None, "cancel_ms": None,
         "first_event_tokens": None, "events_before_cancel": None, "events": 0}
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    ms = lambda: round((time.perf_counter() - t0) * 1000, 3)
    text_events = 0
    try:
        conn.request("POST", path, json.dumps(body), headers)
        resp = conn.getresponse()
        r["http_status"] = resp.status
        if resp.status != 200:
            raw = resp.read().decode(errors="replace")
            try:
                err = json.loads(raw).get("error", raw)
                r["http_error"] = err.get("message", raw) if isinstance(err, dict) else err
            except ValueError:
                r["http_error"] = raw[:300]
        else:
            while True:
                line = resp.readline()
                if not line:
                    break
                try:
                    ev = parse_sse_line(line.decode())
                except ValueError:
                    continue
                if ev is None:
                    continue
                if ev == "[DONE]":
                    r["done"] = True
                    break
                r["events"] += 1
                if "error" in ev:
                    r["error_event"] = ev["error"]
                    break
                if ev.get("usage"):
                    r["usage"] = ev["usage"]
                for ch in ev.get("choices") or []:
                    r["finish_reason"] = ch.get("finish_reason") or r["finish_reason"]
                    if fmt == "chat":
                        delta = ch.get("delta") or {}
                        think = next((delta[k] for k in THINKING_KEYS if delta.get(k)), "")
                        text = delta.get("content") or ""
                    else:
                        think, text = "", ch.get("text") or ""
                    if think:
                        r["reasoning"] += think
                        if r["first_reasoning_ms"] is None:
                            r["first_reasoning_ms"] = ms()
                    if text:
                        r["content"] += text
                        if r["first_content_ms"] is None:
                            r["first_content_ms"] = ms()
                            r["first_event_tokens"] = _first_tokens(ch)
                        r["last_content_ms"] = ms()
                    if think or text:
                        text_events += 1
                if cancel_after and text_events >= cancel_after:
                    # Cancel: close the response and the connection, not only stop reading.
                    r["cancelled"] = True
                    r["cancel_ms"] = ms()
                    r["events_before_cancel"] = text_events
                    break
            if not r["cancelled"] and not r["error_event"] and (r["done"] or r["finish_reason"]):
                r["completion_ms"] = ms()
    except TimeoutError:
        r["timed_out"] = True
    except (OSError, http.client.HTTPException) as e:
        r["error_event"] = {"message": f"{type(e).__name__}: {e}"}
    finally:
        conn.close()
    return r


def send(base_url, model, prompt, *, fmt="chat", schema=None, max_tokens=64, logprobs=False,
         cancel_after=None, timeout=30, fault=None, retries=1, records=None, request_id=None):
    """Send one request. Returns one record per attempt, and appends each to `records`.
    Retries (at most `retries`) happen only for a timeout, a 5xx, a stream that stops or an
    error inside the stream. A 4xx, a bad schema or a cut reply is the request's fault: no retry."""
    request_id = request_id or _next_id(records)
    out, attempt = [], 0
    while True:
        attempt += 1
        r = _attempt(base_url, model, prompt, fmt, schema, max_tokens, logprobs, cancel_after, timeout, fault)
        failure, detail = (None, "") if r["cancelled"] else classify(r, schema)
        usage = r["usage"] or {}
        n = usage.get("completion_tokens")
        itl = None
        if not r["reasoning"] and n and n > 1 and r["completion_ms"] and r["first_content_ms"] is not None:
            itl = round((r["completion_ms"] - r["first_content_ms"]) / (n - 1), 3)
        rec = {
            "request_id": request_id, "attempt": attempt, "format": fmt,
            "status": "cancelled" if r["cancelled"] else ("failed" if failure else "ok"),
            "failure": failure, "detail": detail, "http_status": r["http_status"],
            "finish_reason": r["finish_reason"],
            "first_reasoning_ms": r["first_reasoning_ms"], "first_content_ms": r["first_content_ms"],
            "last_content_ms": r["last_content_ms"], "completion_ms": r["completion_ms"],
            "cancel_ms": r["cancel_ms"], "events_before_cancel": r["events_before_cancel"],
            "first_event_tokens": r["first_event_tokens"], "itl_ms": itl,
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": n,
            "content": r["content"], "reasoning": r["reasoning"],
        }
        if failure and r["content"] is not None:
            rec["raw"] = r["content"]
        out.append(rec)
        if records:
            os.makedirs(os.path.dirname(os.path.abspath(records)), exist_ok=True)
            with open(records, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if failure in RETRYABLE and attempt <= retries:
            continue
        return out


# ---------------------------------------------------------------- command line

def _show(rec):
    def fmt(v):
        return "-" if v is None else v
    print(f"{rec['request_id']}  attempt {rec['attempt']}  {rec['format']}  status {rec['status']}"
          + (f"  failure {rec['failure']}" if rec["failure"] else ""))
    if rec["detail"]:
        print(f"  why                  {rec['detail']}")
    if rec["reasoning"]:
        print(f"  thinking             {rec['reasoning']}")
    print(f"  answer               {rec['content'] or '(empty)'}")
    for k in ("first_reasoning_ms", "first_content_ms", "last_content_ms", "completion_ms"):
        print(f"  {k:<20} {fmt(rec[k])}")
    if rec["status"] == "cancelled":
        print(f"  cancelled_at_ms      {rec['cancel_ms']}  after {rec['events_before_cancel']} events with text")
    for k in ("first_event_tokens", "finish_reason", "completion_tokens"):
        print(f"  {k:<20} {fmt(rec[k])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="small")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--format", choices=["chat", "completion"], default="chat")
    ap.add_argument("--schema", help="path to a JSON schema file; asks for a structured answer and checks it")
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--logprobs", action="store_true", help="count the tokens in the first event")
    ap.add_argument("--cancel-after", type=int, help="close the connection after this many events with text")
    ap.add_argument("--timeout", type=float, default=30, help="seconds of silence before the client gives up")
    ap.add_argument("--no-retry", action="store_true")
    ap.add_argument("--fault", choices=["bad-schema", "http500", "midstream-error", "stall"],
                    help="ask the mock server to misbehave (a real server ignores this header)")
    ap.add_argument("--records", default="m2/out/records.jsonl")
    a = ap.parse_args()
    schema = json.load(open(a.schema)) if a.schema else None
    recs = send(a.base_url, a.model, a.prompt, fmt=a.format, schema=schema, max_tokens=a.max_tokens,
                logprobs=a.logprobs, cancel_after=a.cancel_after, timeout=a.timeout, fault=a.fault,
                retries=0 if a.no_retry else 1, records=a.records)
    for rec in recs:
        _show(rec)
    print(f"  recorded in          {a.records}")
    sys.exit(0 if recs[-1]["failure"] is None else 1)


if __name__ == "__main__":
    main()
