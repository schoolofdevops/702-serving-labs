"""Tests for the streaming client. Written first (TDD)."""
import json

import pytest

from mock_server import MockServer
from stream_client import parse_sse_line, run_request, summarize


@pytest.fixture()
def server():
    s = MockServer(port=0, event_delay_ms=0)
    s.start()
    yield s
    s.stop()


def test_parse_sse_line():
    assert parse_sse_line("data: [DONE]") == "[DONE]"
    assert parse_sse_line("data: {\"a\": 1}") == {"a": 1}
    assert parse_sse_line(": keep-alive") is None
    assert parse_sse_line("") is None


def test_summarize_four_times_and_first_event_tokens():
    events = [
        {"t_ms": 5.0, "data": {"choices": [{"delta": {"role": "assistant", "content": ""}}]}},
        {"t_ms": 10.0, "data": {"choices": [{"delta": {"content": "a b"}, "logprobs": {"content": [{}, {}]}}]}},
        {"t_ms": 14.0, "data": {"choices": [{"delta": {"content": " c"}, "logprobs": {"content": [{}]}}]}},
        {"t_ms": 15.0, "data": {"choices": [{"delta": {}, "finish_reason": "stop"}]}},
        {"t_ms": 16.0, "data": {"choices": [], "usage": {"completion_tokens": 3}}},
    ]
    s = summarize(events, completion_ms=17.0)
    assert s["first_content_ms"] == 10.0
    assert s["last_content_ms"] == 14.0
    assert s["completion_ms"] == 17.0
    assert s["first_event_tokens"] == 2
    assert s["event_gaps_ms"] == [4.0]
    assert s["text"] == "a b c"
    assert s["finish_reason"] == "stop"
    assert s["usage"] == {"completion_tokens": 3}


def test_first_event_tokens_is_none_without_logprobs():
    events = [{"t_ms": 3.0, "data": {"choices": [{"delta": {"content": "x"}}]}}]
    assert summarize(events, completion_ms=4.0)["first_event_tokens"] is None


def test_summary_with_no_content():
    s = summarize([], completion_ms=2.0)
    assert s["first_content_ms"] is None and s["text"] == ""


def test_run_request_against_mock(server, tmp_path):
    out = tmp_path / "r.json"
    result = run_request(f"http://127.0.0.1:{server.port}", "small", "hello there",
                         max_tokens=5, logprobs=True, out=str(out))
    saved = json.loads(out.read_text())
    assert saved["summary"]["status"] == "ok"
    assert saved["summary"]["completion_tokens_reported"] == 5
    assert saved["summary"]["first_event_tokens"] == 1
    assert (saved["summary"]["first_content_ms"] <= saved["summary"]["last_content_ms"]
            <= saved["summary"]["completion_ms"])
    assert len(saved["events"]) >= 5
    assert result["summary"]["text"] == saved["summary"]["text"]


def test_run_request_records_http_error(tmp_path):
    s = MockServer(port=0, event_delay_ms=0, max_model_len=10)
    s.start()
    try:
        out = tmp_path / "e.json"
        r = run_request(f"http://127.0.0.1:{s.port}", "small", "hello there",
                        max_tokens=100000, out=str(out))
        assert r["summary"]["status"] == "http_400"
        assert json.loads(out.read_text())["summary"]["status"] == "http_400"
    finally:
        s.stop()


def test_connection_refused_is_recorded(tmp_path):
    r = run_request("http://127.0.0.1:9", "small", "hi", max_tokens=2,
                    out=str(tmp_path / "c.json"))
    assert r["summary"]["status"].startswith("error")
