import json

import pytest

import paired_run as pr
from make_workloads import write_all
from toy_engine import ToyEngine


@pytest.fixture
def files(tmp_path):
    write_all(tmp_path / "wl", seed=1)
    return tmp_path / "wl"


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("VLLM_SERVER_DEV_MODE", "1")
    made = []

    def make(personality="mock-a", **kw):
        e = ToyEngine(personality, port=0, time_scale=0, **kw)
        e.start()
        made.append(e)
        return e
    yield make
    for e in made:
        e.stop()


def go(e, files, tmp_path, workload="chat", **kw):
    kw.setdefault("concurrency", 4)
    return pr.run_pass(f"http://127.0.0.1:{e.port}", e.personality, files / f"{workload}.jsonl",
                       files / f"{workload}.warmup.jsonl", out_dir=tmp_path / "runs", **kw)


def test_clean_pass_counts_every_request(engine, files, tmp_path):
    e = engine()
    rec = go(e, files, tmp_path)
    s = rec["summary"]
    assert (s["sent"], s["ok"], s["failed"], s["wrong"]) == (20, 20, 0, 0)
    assert s["ttft_p50_ms"] is not None and s["itl_mean_ms"] is not None
    assert rec["mode"] == "concurrency=4"
    assert (tmp_path / "runs" / "mock-a-chat-1.json").exists()


def test_run_index_counts_up_per_engine_and_workload(engine, files, tmp_path):
    e = engine()
    go(e, files, tmp_path)
    rec2 = go(e, files, tmp_path)
    assert rec2["run_index"] == 2
    assert (tmp_path / "runs" / "mock-a-chat-2.json").exists()


def test_wrong_answers_stay_in_the_count_and_out_of_the_latency(engine, files, tmp_path):
    e = engine(wrong_every=5)
    rec = go(e, files, tmp_path)
    s = rec["summary"]
    assert s["sent"] == 20 and s["wrong"] == 4 and s["ok"] == 16
    assert s["ok"] + s["wrong"] + s["failed"] == s["sent"]
    assert sum(1 for r in rec["requests"] if r["status"] == "wrong") == 4


def test_http_failures_are_counted_not_dropped(engine, files, tmp_path):
    e = engine(fail_every=4)
    rec = go(e, files, tmp_path)
    s = rec["summary"]
    assert s["failed"] == 5 and s["sent"] == 20
    assert {r["failure"] for r in rec["requests"] if r["status"] == "failed"} == {"http_500"}


def test_classify_names_the_wrong_answer_and_the_wrong_length():
    assert pr.classify("Ticket KX-417 more", "KX-417", 3, 3) == (None, "")
    assert pr.classify("Ticket ZZ-000 more", "KX-417", 3, 3)[0] == "wrong_answer"
    assert pr.classify("Ticket KX-417", "KX-417", 2, 48)[0] == "wrong_length"
    assert pr.classify("", "KX-417", 0, 48)[0] == "wrong_answer"


def test_the_cache_is_cleared_before_the_measured_run(engine, files, tmp_path):
    e = engine()
    rec = go(e, files, tmp_path, workload="repeated-prefix")
    assert rec["cache_reset"]["done"] is True
    assert e.reset_calls == 1
    # the measured run started from an empty cache: its first request hit nothing
    assert e.first_request_hit_words_after_reset == 0


def test_no_clear_leaves_warmup_cards_on_the_shelf(engine, files, tmp_path):
    e = engine()
    rec = go(e, files, tmp_path, workload="repeated-prefix", clear=False)
    assert rec["cache_reset"]["done"] is False
    assert e.reset_calls == 0


def test_a_reset_that_is_refused_stops_the_run_with_a_clear_message(files, tmp_path, monkeypatch):
    monkeypatch.delenv("VLLM_SERVER_DEV_MODE", raising=False)
    e = ToyEngine("mock-a", port=0, time_scale=0)
    e.start()
    try:
        with pytest.raises(pr.ResetError) as err:
            go(e, files, tmp_path)
        assert "VLLM_SERVER_DEV_MODE" in str(err.value)
    finally:
        e.stop()


def test_sglang_style_engine_resets_through_flush_cache(files, tmp_path):
    e = ToyEngine("mock-b", port=0, time_scale=0)
    e.start()
    try:
        rec = go(e, files, tmp_path)
        assert rec["cache_reset"]["done"] and "/flush_cache" in rec["cache_reset"]["detail"]
    finally:
        e.stop()


def test_rate_mode_records_send_lag(engine, files, tmp_path):
    e = engine()
    rec = go(e, files, tmp_path, concurrency=None, rate=200)
    assert rec["mode"] == "rate=200/s"
    assert all(r["send_lag_ms"] is not None for r in rec["requests"])
    assert rec["summary"]["send_lag_max_ms"] is not None


def test_exactly_one_arrival_mode(engine, files, tmp_path):
    e = engine()
    with pytest.raises(ValueError):
        go(e, files, tmp_path, concurrency=None, rate=None)
    with pytest.raises(ValueError):
        go(e, files, tmp_path, concurrency=4, rate=10)


def test_same_settings_give_the_same_settings_hash_on_two_engines(engine, files, tmp_path):
    a, b = engine("mock-a"), engine("mock-b")
    ra = go(a, files, tmp_path)
    rb = go(b, files, tmp_path)
    assert ra["settings_hash"] == rb["settings_hash"]
    rc = go(a, files, tmp_path, concurrency=8)
    assert rc["settings_hash"] != ra["settings_hash"]


def test_percentile():
    assert pr.percentile([1, 2, 3, 4, 5], 50) == 3
    assert pr.percentile([10], 95) == 10
    assert pr.percentile([], 50) is None


def test_note_is_recorded(engine, files, tmp_path):
    e = engine()
    rec = go(e, files, tmp_path, note="slots=16")
    assert json.loads((tmp_path / "runs" / "mock-a-chat-1.json").read_text())["note"] == "slots=16"
    assert rec["note"] == "slots=16"
