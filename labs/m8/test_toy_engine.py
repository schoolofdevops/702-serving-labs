import http.client
import json
import threading
import time

import pytest

from toy_engine import ToyEngine


def post(port, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("POST", path, json.dumps(body or {}), {"Content-Type": "application/json"})
    r = c.getresponse()
    data = r.read().decode()
    c.close()
    return r.status, data


def chat(port, prompt, **kw):
    body = {"model": "small", "messages": [{"role": "user", "content": prompt}], "max_tokens": 10,
            "stream": False, **kw}
    status, data = post(port, "/v1/chat/completions", body)
    return status, (json.loads(data) if status == 200 else data)


@pytest.fixture
def engine():
    made = []

    def make(personality="mock-a", **kw):
        e = ToyEngine(personality, port=0, time_scale=0, **kw)
        e.start()
        made.append(e)
        return e
    yield make
    for e in made:
        e.stop()


def test_answer_repeats_the_ticket_code_and_has_the_requested_length(engine):
    e = engine()
    st, r = chat(e.port, "Ticket code is KX-417. Repeat it.", max_tokens=12, ignore_eos=True)
    assert st == 200
    text = r["choices"][0]["message"]["content"]
    assert "KX-417" in text
    assert r["usage"]["completion_tokens"] == 12 == len(text.split())


def test_without_ignore_eos_the_reply_stops_at_its_natural_end(engine):
    e = engine()
    _, r = chat(e.port, "Ticket code is KX-417.", max_tokens=200)
    assert r["usage"]["completion_tokens"] < 200
    assert r["choices"][0]["finish_reason"] == "stop"
    _, r2 = chat(e.port, "Ticket code is KX-417.", max_tokens=200, ignore_eos=True)
    assert r2["usage"]["completion_tokens"] == 200 and r2["choices"][0]["finish_reason"] == "length"


def test_wrong_every_makes_every_nth_answer_wrong(engine):
    e = engine(wrong_every=2)
    texts = [chat(e.port, f"Ticket code is KX-41{i}.", max_tokens=6, ignore_eos=True)[1]["choices"][0]["message"]["content"]
             for i in range(4)]
    ok = ["KX-41%d" % i in t for i, t in enumerate(texts)]
    assert ok.count(False) == 2


def test_fail_every_returns_http_500(engine):
    e = engine(fail_every=2)
    codes = [chat(e.port, "Ticket code is KX-417.")[0] for _ in range(4)]
    assert codes.count(500) == 2


def test_prefix_cache_counts_hits_and_reset_clears_it(engine, monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    e = engine("mock-a")
    prompt = " ".join(f"w{i}" for i in range(64)) + " KX-417"
    chat(e.port, prompt)
    assert e.cache_stats()["hit_words"] == 0
    chat(e.port, prompt)
    assert e.cache_stats()["hit_words"] >= 48
    st, body = post(e.port, "/reset_prefix_cache")
    assert st == 200 and json.loads(body) == {"success": True}
    before = e.cache_stats()["hit_words"]
    chat(e.port, prompt)
    assert e.cache_stats()["hit_words"] == before


def test_vllm_style_reset_route_needs_dev_mode(engine, monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    e = engine("mock-a")
    st, _ = post(e.port, "/reset_prefix_cache")
    assert st == 404


def test_sglang_style_flush_route(engine):
    e = engine("mock-b")
    prompt = " ".join(f"w{i}" for i in range(64)) + " KX-417"
    chat(e.port, prompt)
    chat(e.port, prompt)
    assert e.cache_stats()["hit_words"] > 0
    st, _ = post(e.port, "/flush_cache")
    assert st == 200
    assert e.cache_stats()["cached_blocks"] == 0
    st, _ = post(e.port, "/reset_prefix_cache")
    assert st == 404


def test_reset_fails_while_a_request_is_running(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    e = ToyEngine("mock-a", port=0, time_scale=1.0, decode_ms=100)
    e.start()
    try:
        t = threading.Thread(target=lambda: chat(e.port, "Ticket code is KX-417.", max_tokens=6, ignore_eos=True))
        t.start()
        time.sleep(0.15)
        st, body = post(e.port, "/reset_prefix_cache")
        assert st == 200 and json.loads(body) == {"success": False}
        t.join()
    finally:
        e.stop()


def test_streaming_ends_with_usage_and_done(engine):
    e = engine()
    c = http.client.HTTPConnection("127.0.0.1", e.port, timeout=10)
    body = {"model": "small", "messages": [{"role": "user", "content": "Ticket code is KX-417."}],
            "max_tokens": 5, "stream": True, "stream_options": {"include_usage": True}, "ignore_eos": True}
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
    lines = [l for l in c.getresponse().read().decode().split("\n") if l.startswith("data:")]
    assert lines[-1] == "data: [DONE]"
    last = json.loads(lines[-2][5:])
    assert last["choices"] == [] and last["usage"]["completion_tokens"] == 5


def test_metrics_names_follow_each_engine(engine):
    a, b = engine("mock-a"), engine("mock-b")
    for e, name in ((a, "vllm:prefix_cache_hits_total"), (b, "sglang:cache_hit_rate")):
        c = http.client.HTTPConnection("127.0.0.1", e.port)
        c.request("GET", "/metrics")
        assert name in c.getresponse().read().decode()
