#!/usr/bin/env python3
"""Send one streaming chat request and save the response with its timestamps.

Records, for the request (all in milliseconds from the moment the request is sent):
  first_content_ms   first event with non-empty content
  last_content_ms    last event with non-empty content
  completion_ms      the stream ended ([DONE] or the connection closed)
  first_event_tokens tokens in the first content event; needs the server to return
                     logprobs (--logprobs), otherwise None
plus the gaps between content events, the text, the finish reason and the usage block.

Python standard library only. Saves one JSON file: every event with its time, and a summary.
"""
import argparse
import http.client
import json
import sys
import time
from urllib.parse import urlparse


def parse_sse_line(line: str):
    """Return the parsed JSON, the string "[DONE]", or None for a comment or blank line."""
    line = line.strip()
    if not line.startswith("data:"):
        return None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return "[DONE]"
    return json.loads(payload)


def _content(ev):
    ch = (ev["data"].get("choices") or [{}])[0]
    return ch.get("delta", {}).get("content") or ""


def summarize(events, completion_ms, status="ok"):
    content_events = [e for e in events if _content(e)]
    first = content_events[0] if content_events else None
    first_tokens = None
    if first is not None:
        lp = (first["data"]["choices"][0].get("logprobs") or {}).get("content")
        if lp is not None:
            first_tokens = len(lp)
    finish, usage = None, None
    for e in events:
        for ch in e["data"].get("choices") or []:
            finish = ch.get("finish_reason") or finish
        usage = e["data"].get("usage") or usage
    times = [e["t_ms"] for e in content_events]
    return {
        "status": status,
        "first_content_ms": times[0] if times else None,
        "last_content_ms": times[-1] if times else None,
        "completion_ms": completion_ms,
        "first_event_tokens": first_tokens,
        "event_gaps_ms": [round(b - a, 3) for a, b in zip(times, times[1:])],
        "text": "".join(_content(e) for e in content_events),
        "finish_reason": finish,
        "usage": usage,
    }


def run_request(base_url, model, prompt, max_tokens=64, logprobs=False, out=None, timeout=120):
    u = urlparse(base_url)
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": True,
            "stream_options": {"include_usage": True}}
    if logprobs:
        body["logprobs"] = True
    events, status = [], "ok"
    conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
    t0 = time.perf_counter()
    ms = lambda: round((time.perf_counter() - t0) * 1000, 3)
    try:
        conn.request("POST", "/v1/chat/completions", json.dumps(body),
                     {"Content-Type": "application/json"})
        resp = conn.getresponse()
        if resp.status != 200:
            status = f"http_{resp.status}"
            events.append({"t_ms": ms(), "data": {"error_body": resp.read().decode(errors="replace")[:500]}})
        else:
            while True:
                raw = resp.readline()
                if not raw:
                    break
                try:
                    parsed = parse_sse_line(raw.decode())
                except ValueError:
                    status = "error: bad event"
                    continue
                if parsed == "[DONE]":
                    break
                if parsed is not None:
                    events.append({"t_ms": ms(), "data": parsed})
    except (OSError, http.client.HTTPException) as e:
        status = f"error: {type(e).__name__}"
    finally:
        completion = ms()
        conn.close()
    summary = summarize([e for e in events if "choices" in e["data"] or "usage" in e["data"]],
                        completion, status)
    usage = summary["usage"] or {}
    summary["completion_tokens_reported"] = usage.get("completion_tokens")
    result = {"request": {"base_url": base_url, "model": model, "prompt": prompt,
                          "max_tokens": max_tokens, "logprobs": logprobs},
              "summary": summary, "events": events}
    if out:
        with open(out, "w") as f:
            json.dump(result, f, indent=2)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", default="small")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--logprobs", action="store_true",
                    help="ask for logprobs so the first event's token count can be recorded")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    r = run_request(a.base_url, a.model, a.prompt, a.max_tokens, a.logprobs, a.out)
    s = r["summary"]
    print(f"status              {s['status']}")
    for k in ("first_content_ms", "last_content_ms", "completion_ms", "first_event_tokens",
              "finish_reason", "completion_tokens_reported"):
        print(f"{k:<19} {s[k]}")
    print(f"saved               {a.out}")
    sys.exit(0 if s["status"] == "ok" else 1)


if __name__ == "__main__":
    main()
