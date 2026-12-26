"""Read the text metrics page of an engine (the toy engine or vLLM)."""
import re
import urllib.request


def parse_metrics(text: str) -> dict:
    """Map each metric name, without a _total suffix, to its value. Labels are dropped;
    if a name appears with several label sets, the values are added."""
    out: dict = {}
    for line in text.splitlines():
        m = re.match(r"^([a-zA-Z_:][\w:]*)(\{[^}]*\})?\s+([-+0-9.eE]+|NaN)$", line)
        if m:
            name = re.sub(r"_total$", "", m.group(1))
            out[name] = out.get(name, 0.0) + float(m.group(3))
    return out


def fetch(url: str) -> dict:
    with urllib.request.urlopen(url.rstrip("/") + "/metrics", timeout=5) as r:
        return parse_metrics(r.read().decode())


def snapshot(m: dict) -> dict:
    q, h = m.get("vllm:prefix_cache_queries", 0.0), m.get("vllm:prefix_cache_hits", 0.0)
    return {
        "running": m.get("vllm:num_requests_running", 0.0),
        "waiting": m.get("vllm:num_requests_waiting", 0.0),
        "kv_use": m.get("vllm:kv_cache_usage_perc", 0.0),
        "preemptions": m.get("vllm:num_preemptions", 0.0),
        "prefix_queries": q, "prefix_hits": h,
        "hit_rate": (h / q) if q else 0.0,
    }
