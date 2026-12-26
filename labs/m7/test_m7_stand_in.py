"""Tests for the module 7 stand-in server. Written first (TDD).

The stand-in plays two engines at once, one under /vllm and one under /sglang, with scripted replies.
It is a fixture for a laptop that has no GPU. It is not a recording of either engine."""
import json
import urllib.error
import urllib.request

import pytest

from api_client import validate
from engine_stand_in import HELLO, THINK, StandIn, build_reply

TOOL = {"type": "function", "function": {
    "name": "get_order_status", "description": "Look up one order.",
    "parameters": {"type": "object", "required": ["order_id"],
                   "properties": {"order_id": {"type": "integer"}}}}}


def chat(text="Say hello.", **extra):
    req = {"model": "small", "messages": [{"role": "user", "content": text}]}
    req.update(extra)
    return req


def message(status_body):
    status, body = status_body
    assert status == 200, body
    return body["choices"][0]["message"], body["choices"][0]["finish_reason"], body


# ---- the two field names ---------------------------------------------------------------

def test_vllm_puts_thinking_in_reasoning():
    msg, finish, _ = message(build_reply("vllm", chat()))
    assert msg["reasoning"] == " ".join(THINK)
    assert "reasoning_content" not in msg
    assert msg["content"] == " ".join(HELLO)
    assert finish == "stop"


def test_sglang_puts_thinking_in_reasoning_content():
    msg, _, _ = message(build_reply("sglang", chat()))
    assert msg["reasoning_content"] == " ".join(THINK)
    assert "reasoning" not in msg


def test_the_answer_never_holds_the_thinking():
    for engine in ("vllm", "sglang"):
        msg, _, _ = message(build_reply(engine, chat()))
        assert THINK[0] not in msg["content"]


def test_thinking_switch_off_removes_the_thinking_block():
    for engine in ("vllm", "sglang"):
        msg, finish, body = message(build_reply(
            engine, chat(chat_template_kwargs={"enable_thinking": False})))
        assert "reasoning" not in msg and "reasoning_content" not in msg
        assert msg["content"] == " ".join(HELLO)
        assert body["usage"]["completion_tokens"] == len(HELLO)


def test_usage_counts_thinking_and_answer():
    _, _, body = message(build_reply("vllm", chat()))
    assert body["usage"]["completion_tokens"] == len(THINK) + len(HELLO)


# ---- the token limit ---------------------------------------------------------------

def test_a_limit_inside_the_thinking_leaves_no_answer():
    for engine, field in (("vllm", "reasoning"), ("sglang", "reasoning_content")):
        msg, finish, body = message(build_reply(engine, chat(max_tokens=16)))
        assert finish == "length"
        assert msg["content"] is None
        assert len(msg[field].split()) == 16
        assert body["usage"]["completion_tokens"] == 16


def test_a_limit_inside_the_answer_cuts_the_answer():
    msg, finish, _ = message(build_reply("vllm", chat(max_tokens=len(THINK) + 3)))
    assert finish == "length"
    assert msg["content"] == " ".join(HELLO[:3])


def test_max_completion_tokens_is_accepted_too():
    _, finish, _ = message(build_reply("vllm", chat(max_completion_tokens=5)))
    assert finish == "length"


def test_a_bad_limit_is_a_400_with_four_fields():
    status, body = build_reply("vllm", chat(max_tokens=0))
    assert status == 400
    assert set(body["error"]) == {"message", "type", "param", "code"}


# ---- stop strings ----------------------------------------------------------------------------

def test_a_stop_string_ends_the_reply_before_the_string():
    for engine in ("vllm", "sglang"):
        msg, finish, _ = message(build_reply(
            engine, chat("Tell me the steps for my order.", stop=["on its way"])))
        assert finish == "stop"
        assert "on its way" not in msg["content"]
        assert msg["content"].startswith("Your order is packed.")


def test_a_stop_string_can_be_one_string():
    msg, _, _ = message(build_reply("vllm", chat("steps please", stop="packed")))
    assert "packed" not in msg["content"]


# ---- tool calls ---------------------------------------------------------------------------------

def test_a_tool_call_has_a_json_string_of_arguments():
    msg, finish, _ = message(build_reply("vllm", chat("Where is order 1042?", tools=[TOOL])))
    assert finish == "tool_calls"
    assert msg["content"] is None
    call = msg["tool_calls"][0]
    assert call["type"] == "function"
    assert call["function"]["name"] == "get_order_status"
    assert isinstance(call["function"]["arguments"], str)
    assert json.loads(call["function"]["arguments"]) == {"order_id": 1042}


def test_the_arguments_fit_the_tool_schema_even_when_the_value_is_wrong():
    status_body = build_reply("sglang", chat("Where is order 1042?", tools=[TOOL]))
    msg, _, _ = message(status_body)
    args = json.loads(msg["tool_calls"][0]["function"]["arguments"])
    assert validate(args, TOOL["function"]["parameters"]) == []


def test_sglang_sends_the_planted_wrong_order_number():
    msg, _, _ = message(build_reply("sglang", chat("Where is order 1042?", tools=[TOOL])))
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"order_id": 1024}


def test_the_planted_fault_can_be_switched_off():
    msg, _, _ = message(build_reply("sglang", chat("Where is order 1042?", tools=[TOOL]),
                                    planted_fault=False))
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"order_id": 1042}


def test_vllm_is_never_given_the_planted_fault():
    msg, _, _ = message(build_reply("vllm", chat("Where is order 1042?", tools=[TOOL])))
    assert json.loads(msg["tool_calls"][0]["function"]["arguments"]) == {"order_id": 1042}


def test_tool_choice_none_gives_text_not_a_call():
    msg, finish, _ = message(build_reply(
        "vllm", chat("Where is order 1042?", tools=[TOOL], tool_choice="none")))
    assert "tool_calls" not in msg and finish == "stop"


def test_a_tool_result_message_gets_a_final_answer():
    req = chat("Where is order 1042?", tools=[TOOL])
    req["messages"] += [
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call-1", "type": "function",
            "function": {"name": "get_order_status", "arguments": "{\"order_id\": 1042}"}}]},
        {"role": "tool", "tool_call_id": "call-1", "content": "order 1042: out for delivery"},
    ]
    msg, finish, _ = message(build_reply("vllm", req, ))
    assert finish == "stop" and "1042" in msg["content"]


def test_a_limit_inside_the_tool_call_gives_no_call():
    msg, finish, _ = message(build_reply(
        "vllm", chat("Where is order 1042?", tools=[TOOL], max_tokens=len(THINK) + 2)))
    assert finish == "length" and "tool_calls" not in msg


# ---- adapters ------------------------------------------------------------------------------------

def test_vllm_finds_an_adapter_by_its_name():
    msg, _, body = message(build_reply("vllm", chat(model="ticket-adapter")))
    assert msg["content"].startswith("[ticket adapter]")
    assert body["model"] == "ticket-adapter"


def test_sglang_finds_an_adapter_as_base_colon_name():
    msg, _, _ = message(build_reply("sglang", chat(model="small:ticket-adapter")))
    assert msg["content"].startswith("[ticket adapter]")


def test_each_engine_does_not_find_the_others_adapter_name():
    for engine, wrong in (("vllm", "small:ticket-adapter"), ("sglang", "ticket-adapter")):
        status, body = build_reply(engine, chat(model=wrong))
        assert status == 404
        assert set(body["error"]) == {"message", "type", "param", "code"}
        assert wrong in body["error"]["message"]


# ---- response_format -------------------------------------------------------------------------------

def test_a_json_schema_request_gets_an_answer_that_fits():
    schema = {"type": "object", "required": ["category", "urgent"], "additionalProperties": False,
              "properties": {"category": {"type": "string", "enum": ["delivery", "billing"]},
                             "urgent": {"type": "boolean"}}}
    rf = {"type": "json_schema", "json_schema": {"name": "ticket", "schema": schema}}
    msg, finish, _ = message(build_reply("vllm", chat("Where is my order?", response_format=rf)))
    assert finish == "stop"
    assert validate(json.loads(msg["content"]), schema) == []


# ---- the server ----------------------------------------------------------------------------------------

@pytest.fixture()
def server():
    s = StandIn(port=0)
    s.start()
    yield s
    s.stop()


def call(s, path, body=None):
    url = f"http://127.0.0.1:{s.port}{path}"
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def test_health_and_models_answer_for_each_engine(server):
    assert call(server, "/health")[0] == 200
    for engine in ("vllm", "sglang"):
        status, raw = call(server, f"/{engine}/v1/models")
        assert status == 200
        names = {m["id"] for m in json.loads(raw)["data"]}
        assert "small" in names


def test_each_engine_prefix_serves_its_own_field_name(server):
    _, raw = call(server, "/vllm/v1/chat/completions", chat())
    assert "reasoning" in json.loads(raw)["choices"][0]["message"]
    _, raw = call(server, "/sglang/v1/chat/completions", chat())
    assert "reasoning_content" in json.loads(raw)["choices"][0]["message"]


def test_an_unknown_prefix_or_path_is_a_404(server):
    assert call(server, "/other/v1/chat/completions", chat())[0] == 404
    assert call(server, "/vllm/v1/nothing", chat())[0] == 404


def test_a_body_that_is_not_json_is_a_400(server):
    req = urllib.request.Request(f"http://127.0.0.1:{server.port}/vllm/v1/chat/completions",
                                 data=b"not json", headers={"Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 400


def test_the_planted_fault_switch_reaches_the_server():
    s = StandIn(port=0, planted_fault=False)
    s.start()
    try:
        _, raw = call(s, "/sglang/v1/chat/completions", chat("Where is order 1042?", tools=[TOOL]))
        args = json.loads(json.loads(raw)["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"])
        assert args == {"order_id": 1042}
    finally:
        s.stop()
