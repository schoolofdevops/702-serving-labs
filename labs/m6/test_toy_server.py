"""Tests for the toy radix server. Written first (TDD). Fast: no delays."""
import json
import urllib.request

import pytest

from toy_server import ToyServer, chat_tokens


def post(s, path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{s.port}{path}", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def get(s, path):
    return urllib.request.urlopen(f"http://127.0.0.1:{s.port}{path}").read().decode()


def events(resp):
    out = []
    for line in resp.read().decode().splitlines():
        if line.startswith("data: ") and line != "data: [DONE]":
            out.append(json.loads(line[6:]))
    return out


def chat(s, system, user, **extra):
    body = {"model": "small", "stream": True, "max_tokens": 6,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    body.update(extra)
    return events(post(s, "/v1/chat/completions", body))


def usage(evs):
    (u,) = [e["usage"] for e in evs if e.get("usage")]
    return u


@pytest.fixture()
def server():
    s = ToyServer(port=0, prefill_ms_per_token=0, event_delay_ms=0, enable_cache_report=True)
    s.start()
    yield s
    s.stop()


def test_chat_tokens_count_role_markers_and_words():
    toks = chat_tokens([{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}])
    assert toks == ["<system>", "be", "brief", "<user>", "hi", "there"]


def test_first_request_reuses_nothing(server):
    u = usage(chat(server, "rule one rule two", "question one"))
    assert u["prompt_tokens"] == 8
    assert u["prompt_tokens_details"]["cached_tokens"] == 0


def test_identical_request_reuses_all_but_the_last_token(server):
    chat(server, "rule one rule two", "question one")
    u = usage(chat(server, "rule one rule two", "question one"))
    assert u["prompt_tokens_details"]["cached_tokens"] == u["prompt_tokens"] - 1


def test_partly_shared_request_reuses_the_shared_start(server):
    chat(server, "rule one rule two", "question one")
    u = usage(chat(server, "rule one rule two", "question two"))
    # <system> rule one rule two <user> question = 7 tokens shared
    assert u["prompt_tokens_details"]["cached_tokens"] == 7


def test_unrelated_request_reuses_nothing(server):
    chat(server, "rule one rule two", "question one")
    u = usage(chat(server, "different words here", "question one"))
    # only the role marker <system> matches; the first word differs
    assert u["prompt_tokens_details"]["cached_tokens"] == 1


def test_cache_report_off_hides_the_field():
    s = ToyServer(port=0, prefill_ms_per_token=0, event_delay_ms=0, enable_cache_report=False)
    s.start()
    try:
        u = usage(chat(s, "a b", "c"))
        assert "prompt_tokens_details" not in u
    finally:
        s.stop()


def test_stream_has_a_usage_chunk_with_empty_choices_then_done(server):
    resp = post(server, "/v1/chat/completions", {"model": "small", "stream": True, "max_tokens": 3,
                "stream_options": {"include_usage": True}, "messages": [{"role": "user", "content": "hi"}]})
    raw = resp.read().decode()
    assert raw.rstrip().endswith("data: [DONE]")
    evs = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
    assert evs[-1]["choices"] == [] and "usage" in evs[-1]


def test_finish_reason_length_when_the_limit_is_short(server):
    evs = chat(server, "a", "b", max_tokens=2)
    reasons = [c["finish_reason"] for e in evs for c in e["choices"] if c.get("finish_reason")]
    assert reasons == ["length"]


def test_flush_cache_forgets_everything(server):
    chat(server, "rule one rule two", "q")
    assert get(server, "/flush_cache").startswith("Cache flushed")
    u = usage(chat(server, "rule one rule two", "q"))
    assert u["prompt_tokens_details"]["cached_tokens"] == 0


def test_tree_endpoint_shows_a_split_after_a_partly_shared_request(server):
    chat(server, "rule one rule two", "question one")
    chat(server, "rule one rule two", "question two")
    tree = get(server, "/tree")
    assert "[7 tokens] <system> rule one rule two <user>" in tree
    assert tree.count("└─") + tree.count("├─") == 3


def test_metrics_hold_the_three_gauges_named_like_sglangs(server):
    chat(server, "rule one rule two", "q")
    chat(server, "rule one rule two", "q")
    m = get(server, "/metrics")
    for name in ("sglang:cache_hit_rate", "sglang:token_usage", "sglang:num_queue_reqs"):
        assert name in m
    rate = [float(l.split()[-1]) for l in m.splitlines() if l.startswith("sglang:cache_hit_rate")][0]
    assert 0 < rate < 1


def test_json_schema_reply_is_valid_json_with_the_required_fields(server):
    schema = {"type": "object", "required": ["category", "urgent"],
              "properties": {"category": {"type": "string", "enum": ["delivery", "billing"]},
                             "urgent": {"type": "boolean"}}}
    evs = chat(server, "a", "b", max_tokens=40,
               response_format={"type": "json_schema", "json_schema": {"name": "a", "schema": schema}})
    text = "".join((c.get("delta") or {}).get("content") or "" for e in evs for c in e["choices"])
    obj = json.loads(text)
    assert set(obj) == {"category", "urgent"} and obj["category"] in ("delivery", "billing")


def test_capacity_evicts_and_a_pushed_out_start_no_longer_matches():
    s = ToyServer(port=0, prefill_ms_per_token=0, event_delay_ms=0, enable_cache_report=True, capacity=10)
    s.start()
    try:
        chat(s, "aa bb cc dd", "q1")      # 7 tokens
        chat(s, "ee ff gg hh", "q1")      # 6 new tokens: 13 is over 10, the first branch must go
        u = usage(chat(s, "aa bb cc dd", "q1"))
        assert u["prompt_tokens_details"]["cached_tokens"] <= 1
    finally:
        s.stop()
