"""Tests for the module 2 client. Written first (TDD), run against the mock streaming server."""
import json
import time

import pytest

from mock_server import CANNED, REASONING, MockServer
from api_client import classify, send, validate

SCHEMA = {
    "type": "object",
    "required": ["category", "urgent"],
    "additionalProperties": False,
    "properties": {
        "category": {"type": "string", "enum": ["delivery", "billing", "other"]},
        "urgent": {"type": "boolean"},
    },
}


def make_server(**kw):
    s = MockServer(port=0, event_delay_ms=0, reasoning_field="reasoning", **kw)
    s.start()
    return s


@pytest.fixture()
def server():
    s = make_server()
    yield s
    s.stop()


def url(s):
    return f"http://127.0.0.1:{s.port}"


# ---- the schema check -------------------------------------------------------------

def test_validate_accepts_a_fitting_value():
    assert validate({"category": "delivery", "urgent": True}, SCHEMA) == []


def test_validate_names_each_problem():
    errs = validate({"category": "refund", "urgent": "yes", "extra": 1}, SCHEMA)
    joined = " | ".join(errs)
    assert "category" in joined and "urgent" in joined and "extra" in joined
    assert len(errs) == 3


def test_validate_missing_required_and_wrong_root_type():
    assert validate({"urgent": True}, SCHEMA) == ["$: missing required field 'category'"]
    assert validate([1], SCHEMA)[0].startswith("$: expected object")


def test_validate_bool_is_not_an_integer():
    assert validate(True, {"type": "integer"}) != []
    assert validate(3, {"type": "integer"}) == []


def test_validate_items_and_nested_path():
    schema = {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "number"}}}}
    assert validate([{"n": 1}, {"n": "x"}], schema) == ["$[1].n: expected number, got string"]


# ---- classify: the three checks and the transport failures --------------------------

def base(**kw):
    r = {"http_status": 200, "finish_reason": "stop", "content": '{"category": "other", "urgent": false}',
         "done": True, "error_event": None, "timed_out": False, "http_error": None}
    r.update(kw)
    return r


def test_classify_ok():
    assert classify(base(), SCHEMA) == (None, "")


def test_classify_order_length_then_json_then_schema():
    assert classify(base(finish_reason="length"), SCHEMA)[0] == "length_cut"
    assert classify(base(content="{not json"), SCHEMA)[0] == "bad_json"
    assert classify(base(content='{"category": "x", "urgent": 1}'), SCHEMA)[0] == "schema_mismatch"


def test_classify_transport_failures():
    assert classify(base(http_status=400, http_error="too long"), None)[0] == "request_rejected"
    assert classify(base(http_status=503, http_error="busy"), None)[0] == "server_error"
    assert classify(base(timed_out=True), None)[0] == "timeout"
    assert classify(base(error_event={"message": "boom"}), None)[0] == "stream_error"
    assert classify(base(done=False, finish_reason=None), None)[0] == "stream_cut"


def test_classify_empty_answer_without_schema():
    assert classify(base(content="", finish_reason="length"), None)[0] == "empty_answer"
    assert classify(base(content="", finish_reason="length"), SCHEMA)[0] == "length_cut"


def test_length_stop_is_fine_without_a_schema():
    assert classify(base(finish_reason="length", content="some text"), None) == (None, "")


# ---- the client against the mock ----------------------------------------------------

def test_ok_request_keeps_thinking_apart_from_the_answer(server, tmp_path):
    rec = send(url(server), "small", "hello there", records=str(tmp_path / "r.jsonl"))[0]
    assert rec["status"] == "ok" and rec["failure"] is None
    assert rec["content"].startswith("This is a canned reply")
    assert rec["reasoning"].startswith("I will answer")
    assert "I will answer" not in rec["content"]
    assert 0 <= rec["first_reasoning_ms"] <= rec["first_content_ms"] <= rec["last_content_ms"] <= rec["completion_ms"]
    assert rec["completion_tokens"] == len(REASONING) + len(CANNED)


def test_records_are_appended_as_json_lines(server, tmp_path):
    path = tmp_path / "out" / "r.jsonl"
    send(url(server), "small", "one", records=str(path))
    send(url(server), "small", "two", records=str(path))
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    assert [r["request_id"] for r in rows] == ["r1", "r2"]
    assert all(r["attempt"] == 1 for r in rows)


def test_schema_reply_that_fits_is_ok(server):
    rec = send(url(server), "small", "where is my parcel", schema=SCHEMA)[0]
    assert rec["status"] == "ok"
    assert json.loads(rec["content"]) == {"category": "delivery", "urgent": True}


def test_schema_reply_cut_at_the_length_limit_is_recorded_with_raw_text(server):
    # 6 thinking tokens + 3 answer tokens: the JSON stops half way.
    rec = send(url(server), "small", "x", schema=SCHEMA, max_tokens=9)[0]
    assert rec["failure"] == "length_cut"
    assert rec["finish_reason"] == "length"
    assert rec["raw"] == '{ "category": "delivery",'
    with pytest.raises(ValueError):
        json.loads(rec["raw"])


def test_thinking_that_uses_the_whole_limit_leaves_an_empty_answer(server):
    rec = send(url(server), "small", "x", max_tokens=6)[0]
    assert rec["failure"] == "empty_answer" and rec["content"] == "" and rec["reasoning"]


def test_bad_schema_fault_is_a_schema_mismatch(server):
    rec = send(url(server), "small", "x", schema=SCHEMA, fault="bad-schema")[0]
    assert rec["failure"] == "schema_mismatch"
    assert "urgent" in rec["detail"] and "category" in rec["detail"]
    assert rec["raw"]


def test_too_long_is_rejected_and_not_retried(tmp_path):
    s = make_server(max_model_len=30)
    try:
        recs = send(url(s), "small", "hi", max_tokens=100000, records=str(tmp_path / "r.jsonl"))
        assert len(recs) == 1
        assert recs[0]["failure"] == "request_rejected" and recs[0]["http_status"] == 400
        assert "maximum context length" in recs[0]["detail"]
    finally:
        s.stop()


def test_server_error_is_retried_once(server):
    recs = send(url(server), "small", "x", fault="http500")
    assert [r["attempt"] for r in recs] == [1, 2]
    assert all(r["failure"] == "server_error" for r in recs)
    assert len({r["request_id"] for r in recs}) == 1


def test_no_retry_flag(server):
    assert len(send(url(server), "small", "x", fault="http500", retries=0)) == 1


def test_error_inside_a_200_stream_is_found(server):
    recs = send(url(server), "small", "x", fault="midstream-error", retries=0)
    assert recs[0]["http_status"] == 200
    assert recs[0]["failure"] == "stream_error"
    assert "told to fail this stream" in recs[0]["detail"]
    assert recs[0]["content"] or recs[0]["reasoning"]  # what arrived before the failure is kept
    assert recs[0]["completion_ms"] is None  # a stream that failed did not complete


def test_a_silent_stream_hits_our_timeout_then_one_retry():
    s = make_server(stall_ms=600)
    try:
        t0 = time.time()
        recs = send(url(s), "small", "x", fault="stall", timeout=0.2)
        assert [r["failure"] for r in recs] == ["timeout", "timeout"]
        assert time.time() - t0 < 3
    finally:
        s.stop()


def test_cancel_after_n_events_closes_the_connection():
    s = MockServer(port=0, event_delay_ms=20)
    s.start()
    try:
        rec = send(url(s), "small", "x", cancel_after=3)[0]
        assert rec["status"] == "cancelled" and rec["failure"] is None
        assert rec["events_before_cancel"] == 3
        assert rec["completion_ms"] is None and rec["cancel_ms"] > 0
        for _ in range(100):
            if s.stats()["cancelled"] >= 1:
                break
            time.sleep(0.05)
        assert s.stats()["cancelled"] == 1 and s.stats()["running"] == 0
    finally:
        s.stop()


def test_tokens_in_the_first_event_come_from_logprobs():
    s = make_server(first_event_tokens=3)
    try:
        rec = send(url(s), "small", "x", logprobs=True)[0]
        assert rec["first_event_tokens"] == 3
        assert send(url(s), "small", "x")[0]["first_event_tokens"] is None
    finally:
        s.stop()


def test_completion_format(server):
    rec = send(url(server), "small", "Say hello.", fmt="completion", max_tokens=4)[0]
    assert rec["format"] == "completion" and rec["status"] == "ok"
    assert rec["content"] == "This is a canned"
    assert rec["reasoning"] == ""


def test_itl_is_the_average_gap_after_the_first_token():
    s = MockServer(port=0, event_delay_ms=10)
    s.start()
    try:
        rec = send(url(s), "small", "x", max_tokens=12)[0]
        n = rec["completion_tokens"]
        expect = (rec["completion_ms"] - rec["first_content_ms"]) / (n - 1)
        assert rec["itl_ms"] == pytest.approx(expect, abs=0.01)
    finally:
        s.stop()
