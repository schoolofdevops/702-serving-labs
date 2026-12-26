"""Tests for the toy server that wraps the allocator and reports vLLM-style metrics. Written first (TDD)."""
import json
import threading
import urllib.request

import toy_server
from allocator_loader import load_allocator

M = load_allocator()


def engine(num_blocks=64, block_size=4, delay=0.0):
    return toy_server.ToyEngine(M.BlockAllocator(num_blocks, block_size), token_delay=delay)


PROMPT = " ".join(f"w{i}" for i in range(1, 21))      # 20 tokens: five blocks of four


def metric(text, name):
    for line in text.splitlines():
        if line.startswith(f"vllm:{name}"):
            return float(line.rsplit(" ", 1)[1])
    raise AssertionError(f"{name} not in metrics")


def test_a_completion_reports_prompt_and_completion_tokens():
    e = engine()
    out = e.complete(PROMPT, 6)
    assert out["usage"] == {"prompt_tokens": 20, "completion_tokens": 6, "total_tokens": 26}
    assert out["choices"][0]["text"].split()[:2] == ["toy1", "toy2"]


def test_first_request_queries_every_prompt_token_and_hits_none():
    e = engine()
    e.complete(PROMPT, 2)
    m = e.metrics_text()
    assert metric(m, "prefix_cache_queries_total") == 20 and metric(m, "prefix_cache_hits_total") == 0


def test_the_same_prompt_again_hits_all_but_the_last_block():
    e = engine()
    e.complete(PROMPT, 2)
    e.complete(PROMPT, 2)
    m = e.metrics_text()
    assert metric(m, "prefix_cache_queries_total") == 40
    assert metric(m, "prefix_cache_hits_total") == 16     # 4 of 5 blocks: the cap leaves the last block out


def test_a_prompt_with_a_different_ending_hits_only_the_shared_start():
    e = engine()
    e.complete(PROMPT, 2)
    e.complete(" ".join(PROMPT.split()[:10] + ["other"] * 10), 2)
    assert metric(e.metrics_text(), "prefix_cache_hits_total") == 8


def test_usage_is_zero_when_idle_and_rises_while_a_request_runs():
    e = engine(num_blocks=100, delay=0.02)
    assert metric(e.metrics_text(), "kv_cache_usage_perc") == 0.0
    t = threading.Thread(target=e.complete, args=(PROMPT, 30))
    t.start()
    seen = 0.0
    while t.is_alive():
        seen = max(seen, metric(e.metrics_text(), "kv_cache_usage_perc"))
    t.join()
    assert seen > 0.05
    assert metric(e.metrics_text(), "kv_cache_usage_perc") == 0.0


def test_cache_config_info_reports_block_size_and_block_count():
    text = engine(num_blocks=64, block_size=4).metrics_text()
    line = [l for l in text.splitlines() if l.startswith("vllm:cache_config_info")][0]
    assert 'block_size="4"' in line and 'num_gpu_blocks="64"' in line


def test_http_round_trip():
    e = engine()
    server = toy_server.make_server(e, "127.0.0.1", 0)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        base = f"http://127.0.0.1:{port}"
        assert urllib.request.urlopen(base + "/health").status == 200
        req = urllib.request.Request(base + "/v1/completions", method="POST",
                                     data=json.dumps({"model": "small", "prompt": PROMPT, "max_tokens": 3}).encode(),
                                     headers={"Content-Type": "application/json"})
        body = json.load(urllib.request.urlopen(req))
        assert body["object"] == "text_completion" and body["usage"]["prompt_tokens"] == 20
        assert "vllm:kv_cache_usage_perc" in urllib.request.urlopen(base + "/metrics").read().decode()
    finally:
        server.shutdown()
        server.server_close()
