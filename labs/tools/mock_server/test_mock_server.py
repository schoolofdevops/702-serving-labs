"""Tests for the mock streaming server. Written first (TDD)."""
import http.client
import json
import socket
import threading
import time

import pytest

from mock_server import MockServer, count_tokens


@pytest.fixture()
def server():
    s = MockServer(port=0, event_delay_ms=0)
    s.start()
    yield s
    s.stop()


def post(server, body, path="/v1/chat/completions"):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
    return c, c.getresponse()


def sse_events(resp):
    events = []
    for raw in resp.read().decode().split("\n\n"):
        raw = raw.strip()
        if raw.startswith("data: "):
            events.append(raw[6:])
    return events


BASE = {"model": "small", "messages": [{"role": "user", "content": "hello there"}]}


def test_binds_to_loopback_only(server):
    assert server.host == "127.0.0.1"


def test_health_and_models(server):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    c.request("GET", "/health")
    assert c.getresponse().status == 200
    c.request("GET", "/v1/models")
    data = json.loads(c.getresponse().read())
    assert data["data"][0]["id"] == "small"


def test_non_streaming_reply_has_usage(server):
    _, r = post(server, {**BASE, "max_tokens": 5})
    body = json.loads(r.read())
    assert r.status == 200
    assert body["choices"][0]["finish_reason"] == "length"
    assert body["usage"]["completion_tokens"] == 5
    assert body["usage"]["prompt_tokens"] == count_tokens("hello there")


def test_streaming_events_and_done(server):
    _, r = post(server, {**BASE, "stream": True, "max_tokens": 4,
                         "stream_options": {"include_usage": True}})
    assert r.status == 200
    assert r.getheader("Content-Type").startswith("text/event-stream")
    ev = sse_events(r)
    assert ev[-1] == "[DONE]"
    chunks = [json.loads(e) for e in ev[:-1]]
    assert chunks[0]["choices"][0]["delta"].get("role") == "assistant"
    content = [c["choices"][0]["delta"]["content"] for c in chunks
               if c["choices"] and c["choices"][0]["delta"].get("content")]
    assert len(content) == 4
    assert chunks[-1]["choices"] == []
    assert chunks[-1]["usage"]["completion_tokens"] == 4


def test_no_usage_block_unless_asked(server):
    _, r = post(server, {**BASE, "stream": True, "max_tokens": 2})
    chunks = [json.loads(e) for e in sse_events(r)[:-1]]
    assert all("usage" not in c or c["usage"] is None for c in chunks)


def test_deterministic(server):
    a = sse_events(post(server, {**BASE, "stream": True, "max_tokens": 6})[1])
    b = sse_events(post(server, {**BASE, "stream": True, "max_tokens": 6})[1])
    strip = lambda ev: [json.loads(e)["choices"] for e in ev[:-1]]
    assert strip(a) == strip(b)


def test_first_event_can_carry_several_tokens():
    s = MockServer(port=0, event_delay_ms=0, first_event_tokens=3)
    s.start()
    try:
        _, r = post(s, {**BASE, "stream": True, "max_tokens": 6, "logprobs": True})
        chunks = [json.loads(e) for e in sse_events(r)[:-1]]
        first = [c for c in chunks if c["choices"] and c["choices"][0]["delta"].get("content")][0]
        assert len(first["choices"][0]["logprobs"]["content"]) == 3
    finally:
        s.stop()


def test_request_over_model_length_is_rejected():
    s = MockServer(port=0, event_delay_ms=0, max_model_len=20)
    s.start()
    try:
        _, r = post(s, {**BASE, "max_tokens": 100000})
        assert r.status == 400
        assert "maximum context length" in json.loads(r.read())["error"]["message"]
    finally:
        s.stop()


def test_server_wide_output_cap():
    s = MockServer(port=0, event_delay_ms=0, max_output_tokens=3)
    s.start()
    try:
        _, r = post(s, {**BASE, "max_tokens": 50})
        assert json.loads(r.read())["usage"]["completion_tokens"] == 3
    finally:
        s.stop()


def test_bad_json_is_400(server):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    c.request("POST", "/v1/chat/completions", "{nope", {"Content-Type": "application/json"})
    assert c.getresponse().status == 400


def test_client_cancel_is_honoured():
    s = MockServer(port=0, event_delay_ms=30)
    s.start()
    try:
        sock = socket.create_connection(("127.0.0.1", s.port), timeout=5)
        body = json.dumps({**BASE, "stream": True, "max_tokens": 200}).encode()
        sock.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n"
                     b"Content-Type: application/json\r\nContent-Length: "
                     + str(len(body)).encode() + b"\r\n\r\n" + body)
        sock.recv(200)  # first bytes arrive
        sock.close()
        for _ in range(100):
            if s.stats()["cancelled"] >= 1:
                break
            time.sleep(0.05)
        st = s.stats()
        assert st["cancelled"] == 1
        assert st["running"] == 0
    finally:
        s.stop()


# ---- module 2 additions: completion format, reasoning, json_schema, faults, metrics ----

def chunks_of(resp):
    return [json.loads(e) for e in sse_events(resp) if e != "[DONE]"]


def test_error_body_has_the_four_fields():
    s = MockServer(port=0, event_delay_ms=0, max_model_len=20)
    s.start()
    try:
        _, r = post(s, {**BASE, "max_tokens": 100000})
        err = json.loads(r.read())["error"]
        assert set(err) == {"message", "type", "param", "code"}
        assert err["code"] == 400
    finally:
        s.stop()


def test_completion_format_non_streaming(server):
    _, r = post(server, {"model": "small", "prompt": "Say hello.", "max_tokens": 4}, "/v1/completions")
    body = json.loads(r.read())
    assert r.status == 200
    assert body["object"] == "text_completion"
    assert body["choices"][0]["text"].split()[0] == "This"
    assert body["usage"]["completion_tokens"] == 4


def test_completion_format_stream_has_text_and_no_role(server):
    _, r = post(server, {"model": "small", "prompt": "hi", "stream": True, "max_tokens": 3,
                         "stream_options": {"include_usage": True}}, "/v1/completions")
    ev = sse_events(r)
    assert ev[-1] == "[DONE]"
    cs = chunks_of_events(ev)
    assert all("delta" not in c["choices"][0] for c in cs if c["choices"])
    assert "".join(c["choices"][0]["text"] for c in cs if c["choices"]) == "This is a"
    assert cs[-1]["choices"] == [] and cs[-1]["usage"]["completion_tokens"] == 3


def chunks_of_events(ev):
    return [json.loads(e) for e in ev if e != "[DONE]"]


def test_completion_needs_a_prompt(server):
    _, r = post(server, {"model": "small"}, "/v1/completions")
    assert r.status == 400


def test_reasoning_comes_first_in_its_own_field():
    s = MockServer(port=0, event_delay_ms=0, reasoning_field="reasoning")
    s.start()
    try:
        _, r = post(s, {**BASE, "stream": True, "stream_options": {"include_usage": True}})
        cs = chunks_of(r)
        deltas = [c["choices"][0]["delta"] for c in cs if c["choices"]]
        kinds = ["r" if d.get("reasoning") else "c" for d in deltas if d.get("reasoning") or d.get("content")]
        assert kinds[0] == "r" and kinds[-1] == "c"
        assert kinds == sorted(kinds, key=lambda k: k == "c")  # all thinking, then all answer
        assert all("reasoning_content" not in d for d in deltas)
        assert cs[-1]["usage"]["completion_tokens"] == len(kinds)
    finally:
        s.stop()


def test_reasoning_field_can_be_renamed():
    s = MockServer(port=0, event_delay_ms=0, reasoning_field="reasoning_content")
    s.start()
    try:
        _, r = post(s, {**BASE, "stream": True})
        deltas = [c["choices"][0]["delta"] for c in chunks_of(r) if c["choices"]]
        assert any(d.get("reasoning_content") for d in deltas)
        assert not any("reasoning" in d for d in deltas)
    finally:
        s.stop()


def test_non_streaming_message_carries_reasoning_beside_content():
    s = MockServer(port=0, event_delay_ms=0, reasoning_field="reasoning")
    s.start()
    try:
        _, r = post(s, BASE)
        msg = json.loads(r.read())["choices"][0]["message"]
        assert msg["reasoning"] and msg["content"].startswith("This is")
    finally:
        s.stop()


def test_thinking_can_use_up_the_length_limit():
    s = MockServer(port=0, event_delay_ms=0, reasoning_field="reasoning")
    s.start()
    try:
        _, r = post(s, {**BASE, "stream": True, "max_tokens": 4})
        cs = chunks_of(r)
        deltas = [c["choices"][0]["delta"] for c in cs if c["choices"]]
        assert not any(d.get("content") for d in deltas)
        assert [c["choices"][0]["finish_reason"] for c in cs if c["choices"]][-1] == "length"
    finally:
        s.stop()


SCHEMA_REQ = {"type": "json_schema", "json_schema": {"name": "t", "schema": {"type": "object"}}}


def test_json_schema_reply_parses(server):
    _, r = post(server, {**BASE, "response_format": SCHEMA_REQ})
    content = json.loads(r.read())["choices"][0]["message"]["content"]
    assert json.loads(content) == {"category": "delivery", "urgent": True}


def test_json_schema_reply_is_cut_at_the_length_limit(server):
    _, r = post(server, {**BASE, "response_format": SCHEMA_REQ, "max_tokens": 3})
    body = json.loads(r.read())
    assert body["choices"][0]["finish_reason"] == "length"
    with pytest.raises(ValueError):
        json.loads(body["choices"][0]["message"]["content"])


def test_json_schema_type_without_schema_is_400(server):
    _, r = post(server, {**BASE, "response_format": {"type": "json_schema"}})
    assert r.status == 400


def post_fault(server, fault, extra=None):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    body = {**BASE, "stream": True, **(extra or {})}
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json", "X-Mock-Fault": fault})
    return c.getresponse()


def test_fault_bad_schema_gives_json_that_does_not_fit(server):
    r = post_fault(server, "bad-schema", {"response_format": SCHEMA_REQ, "stream": False})
    content = json.loads(r.read())["choices"][0]["message"]["content"]
    assert json.loads(content)["urgent"] == "yes"


def test_fault_http500_is_a_server_error_before_any_event(server):
    r = post_fault(server, "http500")
    assert r.status == 500
    assert set(json.loads(r.read())["error"]) == {"message", "type", "param", "code"}


def test_fault_midstream_error_is_an_event_then_the_stream_ends(server):
    r = post_fault(server, "midstream-error")
    assert r.status == 200
    ev = sse_events(r)
    assert "[DONE]" not in ev
    assert "error" in json.loads(ev[-1])
    assert server.stats()["failed"] == 1


def test_fault_stall_goes_quiet_after_the_first_content_event():
    s = MockServer(port=0, event_delay_ms=0, stall_ms=400)
    s.start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=0.15)
        c.request("POST", "/v1/chat/completions", json.dumps({**BASE, "stream": True}),
                  {"Content-Type": "application/json", "X-Mock-Fault": "stall"})
        r = c.getresponse()
        with pytest.raises(OSError):
            while r.readline():
                pass
    finally:
        s.stop()


def test_metrics_report_running_requests(server):
    c = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
    c.request("GET", "/metrics")
    text = c.getresponse().read().decode()
    assert 'vllm:num_requests_running{model_name="small"} 0' in text
