import json
import threading
import urllib.request

import pytest

from toy_engine import EngineCore, make_server, parse_metrics
from toy_scheduler import Scheduler


def core(**kw):
    kw.setdefault("seats", 3)
    kw.setdefault("kv_blocks", 12)
    return EngineCore(Scheduler(block_size=4, **kw))


def seven(c):
    head = " ".join(f"sys{i}" for i in range(8))
    hs = []
    for i, n in enumerate([10, 3, 3, 3, 3, 3, 3]):
        hs.append(c.submit(f"{head} u{i}a u{i}b u{i}c u{i}d", n))
    return hs


def test_metrics_use_the_engine_metric_names():
    c = core()
    m = parse_metrics(c.metrics_text())
    for name in ["vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
                 "vllm:num_preemptions", "vllm:prefix_cache_queries", "vllm:prefix_cache_hits"]:
        assert name in m and m[name] == 0.0


def test_the_text_page_names_counters_with_total():
    text = core().metrics_text()
    assert 'vllm:num_preemptions_total{engine="0",model_name="small"} 0.0' in text
    assert "# TYPE vllm:num_requests_waiting gauge" in text


def test_waiting_and_running_follow_the_scheduler():
    c = core(kv_blocks=1000)
    seven(c)
    assert parse_metrics(c.metrics_text())["vllm:num_requests_waiting"] == 7.0
    c.tick()
    m = parse_metrics(c.metrics_text())
    assert m["vllm:num_requests_running"] == 3.0 and m["vllm:num_requests_waiting"] == 4.0


def test_a_small_pool_shows_in_usage_and_preemptions():
    c = core(kv_blocks=12)
    hs = seven(c)
    peak = 0.0
    for _ in range(100):
        c.tick()
        peak = max(peak, parse_metrics(c.metrics_text())["vllm:kv_cache_usage_perc"])
        if all(h.done.is_set() for h in hs):
            break
    m = parse_metrics(c.metrics_text())
    assert all(h.done.is_set() for h in hs)
    assert peak > 0.9 and m["vllm:num_preemptions"] >= 1
    assert m["vllm:prefix_cache_hits"] > 0 and m["vllm:prefix_cache_queries"] == 7 * 12


def test_a_finished_request_reports_its_rounds():
    c = core(kv_blocks=1000)
    h = c.submit("a b c d", 2)
    c.tick(); c.tick()
    assert h.done.is_set()
    r = h.result()
    assert r["usage"] == {"prompt_tokens": 4, "completion_tokens": 2, "total_tokens": 6}
    assert r["toy"]["first_token_round"] == 1 and r["toy"]["finish_round"] == 2


def test_idle_ticks_do_not_count_rounds():
    c = core()
    c.tick(); c.tick()
    assert c.sched.round_no == 0


@pytest.fixture
def server():
    c = core(kv_blocks=1000)
    srv = make_server(c, "127.0.0.1", 0, round_ms=5)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_http_completion_and_metrics(server):
    base = f"http://127.0.0.1:{server.server_address[1]}"
    req = urllib.request.Request(base + "/v1/completions", method="POST",
                                 data=json.dumps({"model": "small", "prompt": "one two three", "max_tokens": 3}).encode(),
                                 headers={"Content-Type": "application/json"})
    body = json.load(urllib.request.urlopen(req, timeout=5))
    assert body["choices"][0]["finish_reason"] == "length" and body["usage"]["completion_tokens"] == 3
    text = urllib.request.urlopen(base + "/metrics", timeout=5).read().decode()
    assert "vllm:num_requests_waiting" in text
    assert urllib.request.urlopen(base + "/health", timeout=5).status == 200
    models = json.load(urllib.request.urlopen(base + "/v1/models", timeout=5))
    assert models["data"][0]["id"] == "small"


def test_send_seven_prompts_share_a_start_and_differ_at_the_end():
    from send_seven import build_prompts
    p = build_prompts(8, 4)
    assert list(p) == ["L", "S1", "S2", "S3", "S4", "S5", "S6"]
    heads = {" ".join(v.split()[:8]) for v in p.values()}
    assert len(heads) == 1 and len(set(p.values())) == 7


def test_snapshot_computes_the_hit_rate_from_two_running_totals():
    from metrics_page import snapshot
    s = snapshot({"vllm:prefix_cache_queries": 1000.0, "vllm:prefix_cache_hits": 300.0})
    assert s["hit_rate"] == pytest.approx(0.3)
    assert snapshot({})["hit_rate"] == 0.0


def test_parse_metrics_reads_real_prometheus_lines():
    from metrics_page import parse_metrics
    text = ('# HELP vllm:num_preemptions_total x\n# TYPE vllm:num_preemptions_total counter\n'
            'vllm:num_preemptions_total{engine="0",model_name="m"} 4.0\n'
            'vllm:time_to_first_token_seconds_bucket{le="0.1",engine="0"} 2.0\n')
    m = parse_metrics(text)
    assert m["vllm:num_preemptions"] == 4.0


def test_http_stream_sends_one_event_per_token_then_done(server):
    base = f"http://127.0.0.1:{server.server_address[1]}"
    req = urllib.request.Request(base + "/v1/completions", method="POST",
                                 data=json.dumps({"model": "small", "prompt": "a b", "max_tokens": 3, "stream": True}).encode(),
                                 headers={"Content-Type": "application/json"})
    lines = [l.decode().strip() for l in urllib.request.urlopen(req, timeout=5) if l.strip()]
    texts = [json.loads(l[6:])["choices"][0]["text"] for l in lines if l.startswith("data: {")]
    assert texts == [" word"] * 3 + [""] and lines[-1] == "data: [DONE]"
