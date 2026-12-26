"""Tests for the module 7 behaviour suite. Written first (TDD), run against the stand-in server."""
import json

import pytest

from behaviour_suite import (
    LEVELS, compare, evaluate, fill, format_run, load_cases, main, run_cases,
)
from engine_stand_in import StandIn

TOOL = {"type": "function", "function": {
    "name": "get_order_status", "description": "Look up one order.",
    "parameters": {"type": "object", "required": ["order_id"],
                   "properties": {"order_id": {"type": "integer"}}}}}


def reply(message=None, finish="stop", status=200):
    body = {"choices": [{"index": 0, "finish_reason": finish, "message": message or {}}]}
    return {"status": status, "body": body, "raw": json.dumps(body)}


def check(kind, rep, request=None, **params):
    case = {"id": "x", "request": request or {}, "checks": [{"kind": kind, **params}]}
    return evaluate(case, rep)[0]


# ---- the checks ---------------------------------------------------------------------------

def test_status_check():
    assert check("status", reply(), equals=200)["passed"]
    bad = check("status", {"status": 404, "body": {"error": {"message": "no such model"}}, "raw": ""}, equals=200)
    assert not bad["passed"] and "404" in bad["why"] and "no such model" in bad["why"]


def test_finish_reason_check():
    assert check("finish_reason", reply(finish="stop"), equals="stop")["passed"]
    bad = check("finish_reason", reply(finish="length"), equals="stop")
    assert not bad["passed"] and "length" in bad["why"]


def test_answer_not_empty_accepts_text_and_rejects_null_empty_and_missing():
    assert check("answer_not_empty", reply({"content": "hi"}))["passed"]
    for msg in ({"content": None}, {"content": ""}, {}):
        assert not check("answer_not_empty", reply(msg))["passed"]


def test_answer_not_empty_names_a_cut_off_in_the_thinking():
    for field in ("reasoning", "reasoning_content"):
        r = check("answer_not_empty", reply({"content": None, field: "I should check"}, finish="length"))
        assert not r["passed"]
        assert "cut off while thinking" in r["why"] and "length" in r["why"]


def test_answer_contains_and_not_contains():
    rep = reply({"content": "Your order is packed."})
    assert check("answer_contains", rep, text="packed")["passed"]
    assert not check("answer_contains", rep, text="shipped")["passed"]
    assert check("answer_not_contains", rep, text="shipped")["passed"]
    assert not check("answer_not_contains", rep, text="packed")["passed"]


def tool_reply(args, name="get_order_status"):
    return reply({"content": None, "tool_calls": [{"id": "c1", "type": "function",
                  "function": {"name": name, "arguments": args}}]}, finish="tool_calls")


def test_tool_call_name():
    assert check("tool_call_name", tool_reply("{}"), equals="get_order_status")["passed"]
    assert not check("tool_call_name", tool_reply("{}", name="other"), equals="get_order_status")["passed"]
    none = check("tool_call_name", reply({"content": "text"}), equals="get_order_status")
    assert not none["passed"] and "no tool call" in none["why"]


def test_tool_args_parse():
    assert check("tool_args_parse", tool_reply('{"order_id": 1}'))["passed"]
    bad = check("tool_args_parse", tool_reply('{"order_id": '))
    assert not bad["passed"] and "JSON" in bad["why"]
    obj = check("tool_args_parse", reply({"tool_calls": [{"function": {"name": "f", "arguments": {"a": 1}}}]}))
    assert not obj["passed"] and "string" in obj["why"]


def test_tool_args_schema_uses_the_tool_in_the_request():
    req = {"tools": [TOOL]}
    assert check("tool_args_schema", tool_reply('{"order_id": 1042}'), request=req)["passed"]
    bad = check("tool_args_schema", tool_reply('{"order_id": "1042"}'), request=req)
    assert not bad["passed"] and "$.order_id" in bad["why"]


def test_tool_arg_equals_catches_a_value_that_parses_and_fits():
    req = {"tools": [TOOL]}
    assert check("tool_arg_equals", tool_reply('{"order_id": 1042}'), request=req, name="order_id", value=1042)["passed"]
    bad = check("tool_arg_equals", tool_reply('{"order_id": 1024}'), request=req, name="order_id", value=1042)
    assert not bad["passed"] and "expected 1042, got 1024" in bad["why"]


def test_reasoning_field_filled_takes_one_name_or_a_list():
    msg = {"content": "Hello", "reasoning_content": "I should greet"}
    one = check("reasoning_field_filled", reply(msg), field="reasoning")
    assert not one["passed"]
    assert "reasoning" in one["why"] and "reasoning_content" in one["why"]    # names what the message has
    assert check("reasoning_field_filled", reply(msg), field=["reasoning", "reasoning_content"])["passed"]


def test_reasoning_field_filled_fails_when_the_answer_holds_the_thinking():
    msg = {"content": "I should greet. Hello", "reasoning": "I should greet."}
    r = check("reasoning_field_filled", reply(msg), field="reasoning")
    assert not r["passed"] and "answer" in r["why"]


def test_no_reasoning_checks_both_names():
    assert check("no_reasoning", reply({"content": "Hi"}))["passed"]
    assert not check("no_reasoning", reply({"content": "Hi", "reasoning_content": "x"}))["passed"]
    assert not check("no_reasoning", reply({"content": "Hi", "reasoning": "x"}))["passed"]


def test_answer_parses_and_fits():
    schema = {"type": "object", "required": ["urgent"], "properties": {"urgent": {"type": "boolean"}}}
    req = {"response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": schema}}}
    ok = reply({"content": '{"urgent": true}'})
    assert check("answer_parses", ok)["passed"] and check("answer_fits", ok, request=req)["passed"]
    assert not check("answer_parses", reply({"content": "{"}))["passed"]
    bad = check("answer_fits", reply({"content": '{"urgent": "yes"}'}), request=req)
    assert not bad["passed"] and "$.urgent" in bad["why"]


def test_unknown_check_kind_fails_with_a_clear_why():
    r = check("no_such_check", reply())
    assert not r["passed"] and "unknown check" in r["why"]


def test_every_check_has_one_of_the_four_levels():
    assert LEVELS == ("arrives", "parses", "fits", "right")
    for kind, level in (("status", "arrives"), ("tool_args_parse", "parses"),
                        ("tool_args_schema", "fits"), ("tool_arg_equals", "right")):
        rep = tool_reply('{"order_id": 1}')
        r = check(kind, rep, request={"tools": [TOOL]}, equals=200, name="order_id", value=1)
        assert r["level"] == level


def test_no_reply_at_all_fails_the_first_check():
    case = {"id": "x", "request": {}, "checks": [{"kind": "status", "equals": 200}]}
    r = evaluate(case, {"status": None, "body": None, "raw": "", "error": "connection refused"})[0]
    assert not r["passed"] and "connection refused" in r["why"]


# ---- the case files -------------------------------------------------------------------------

def test_fill_replaces_placeholders_in_nested_values():
    req = {"model": "{adapter_model}", "messages": [{"role": "user", "content": "hi"}]}
    assert fill(req, {"adapter_model": "small:a"})["model"] == "small:a"
    with pytest.raises(KeyError):
        fill(req, {})


def test_load_cases_reads_several_files_in_order(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"cases": [{"id": "one", "request": {}, "checks": []}]}))
    b.write_text(json.dumps({"cases": [{"id": "two", "request": {}, "checks": []}]}))
    assert [c["id"] for c in load_cases([a, b])] == ["one", "two"]


def test_load_cases_rejects_a_duplicate_id_and_a_missing_key(tmp_path):
    a = tmp_path / "a.json"
    a.write_text(json.dumps({"cases": [{"id": "one", "request": {}, "checks": []},
                                       {"id": "one", "request": {}, "checks": []}]}))
    with pytest.raises(ValueError, match="duplicate"):
        load_cases([a])
    a.write_text(json.dumps({"cases": [{"id": "one", "checks": []}]}))
    with pytest.raises(ValueError, match="request"):
        load_cases([a])


# ---- the shipped cases against the stand-in ----------------------------------------------------

@pytest.fixture(scope="module")
def server():
    s = StandIn(port=0)
    s.start()
    yield s
    s.stop()


def url(s, engine):
    return f"http://127.0.0.1:{s.port}/{engine}"


SHIPPED = None


def shipped():
    from pathlib import Path
    return load_cases([Path(__file__).parent / "cases.json"])


def test_the_shipped_cases_all_pass_on_vllm(server):
    res = run_cases(shipped(), url(server, "vllm"), "vllm")
    assert [c["id"] for c in res["cases"] if not c["passed"]] == []
    assert len(res["cases"]) == 5


def test_the_shipped_cases_have_one_difference_on_sglang_and_it_is_the_field_name(server):
    res = run_cases(shipped(), url(server, "sglang"), "sglang")
    failed = [c for c in res["cases"] if not c["passed"]]
    assert [c["id"] for c in failed] == ["thinking-split"]
    why = [k["why"] for k in failed[0]["checks"] if not k["passed"]][0]
    assert "reasoning_content" in why


def test_editing_the_field_to_a_list_fixes_sglang_and_keeps_vllm(server):
    cases = shipped()
    for c in cases:
        for k in c["checks"]:
            if k["kind"] == "reasoning_field_filled":
                k["field"] = ["reasoning", "reasoning_content"]
    for engine in ("vllm", "sglang"):
        res = run_cases(cases, url(server, engine), engine)
        assert all(c["passed"] for c in res["cases"]), engine


WRONG_ARG = {"id": "tool-call-right-order", "request": {
    "messages": [{"role": "user", "content": "Where is order 1042?"}], "tools": [TOOL]},
    "checks": [{"kind": "status", "equals": 200}, {"kind": "tool_args_parse"},
               {"kind": "tool_args_schema"},
               {"kind": "tool_arg_equals", "name": "order_id", "value": 1042}]}


def test_the_wrong_argument_case_passes_three_levels_and_fails_the_fourth_on_sglang(server):
    v = run_cases([WRONG_ARG], url(server, "vllm"), "vllm")["cases"][0]
    s = run_cases([WRONG_ARG], url(server, "sglang"), "sglang")["cases"][0]
    assert v["passed"] and not s["passed"]
    levels = {k["level"]: k["passed"] for k in s["checks"]}
    assert levels == {"arrives": True, "parses": True, "fits": True, "right": False}


EMPTY = {"id": "final-answer-not-cut-off", "request": {
    "messages": [{"role": "user", "content": "Say hello."}], "max_tokens": 16},
    "checks": [{"kind": "status", "equals": 200}, {"kind": "finish_reason", "equals": "stop"},
               {"kind": "answer_not_empty"}]}


def test_the_empty_answer_case_fails_on_both_engines_and_passes_with_a_larger_limit(server):
    for engine in ("vllm", "sglang"):
        r = run_cases([EMPTY], url(server, engine), engine)["cases"][0]
        assert not r["passed"]
        assert any("cut off while thinking" in k["why"] for k in r["checks"])
    bigger = json.loads(json.dumps(EMPTY))
    bigger["request"]["max_tokens"] = 200
    for engine in ("vllm", "sglang"):
        assert run_cases([bigger], url(server, engine), engine)["cases"][0]["passed"]


ADAPTER = {"id": "adapter-answers", "request": {"model": "{adapter_model}",
           "messages": [{"role": "user", "content": "Where is my order?"}]},
           "checks": [{"kind": "status", "equals": 200}, {"kind": "answer_contains", "text": "[ticket adapter]"}]}


def test_the_adapter_case_needs_each_engines_own_name(server):
    assert run_cases([ADAPTER], url(server, "vllm"), "vllm", {"adapter_model": "ticket-adapter"})["cases"][0]["passed"]
    assert run_cases([ADAPTER], url(server, "sglang"), "sglang", {"adapter_model": "small:ticket-adapter"})["cases"][0]["passed"]
    wrong = run_cases([ADAPTER], url(server, "sglang"), "sglang", {"adapter_model": "ticket-adapter"})["cases"][0]
    assert not wrong["passed"]
    assert "404" in wrong["checks"][0]["why"]


def test_an_unfilled_placeholder_fails_the_case_and_names_it(server):
    r = run_cases([ADAPTER], url(server, "vllm"), "vllm")["cases"][0]
    assert not r["passed"] and "{adapter_model}" in r["checks"][0]["why"]


def test_an_unreachable_endpoint_fails_the_case_without_a_crash():
    r = run_cases([WRONG_ARG], "http://127.0.0.1:9", "nowhere", timeout=2)["cases"][0]
    assert not r["passed"]
    assert "reach" in r["checks"][0]["why"]


# ---- what is printed ----------------------------------------------------------------------

def test_format_run_shows_the_four_levels_for_a_failing_case(server):
    res = run_cases([WRONG_ARG], url(server, "sglang"), "sglang")
    text = format_run(res)
    assert "FAIL  tool-call-right-order" in text
    for level in LEVELS:
        assert level in text
    assert "order_id: expected 1042, got 1024" in text
    assert "0 passed, 1 failed" in text


def test_format_run_prints_one_line_for_a_passing_case(server):
    text = format_run(run_cases([WRONG_ARG], url(server, "vllm"), "vllm"))
    assert "PASS  tool-call-right-order" in text and "1 passed, 0 failed" in text
    assert "arrives" not in text


def test_compare_lists_each_case_and_explains_each_difference(server):
    cases = [WRONG_ARG, EMPTY]
    a = run_cases(cases, url(server, "vllm"), "vllm")
    b = run_cases(cases, url(server, "sglang"), "sglang")
    text, differ = compare(a, b)
    assert differ == 1
    assert "tool-call-right-order" in text and "PASS" in text and "FAIL" in text
    assert "sglang: " in text and "order_id: expected 1042, got 1024" in text
    assert "1 of 2 cases differ" in text
    assert "fails on both" in text and "final-answer-not-cut-off" in text


def test_compare_of_identical_runs_says_so(server):
    a = run_cases([WRONG_ARG], url(server, "vllm"), "vllm")
    b = run_cases([WRONG_ARG], url(server, "vllm"), "again")
    text, differ = compare(a, b)
    assert differ == 0 and "no case differs" in text


# ---- the command line -----------------------------------------------------------------------

def test_main_run_writes_a_results_file_and_exits_by_result(server, tmp_path, capsys):
    out = tmp_path / "vllm.json"
    code = main(["run", "--base-url", url(server, "vllm"), "--label", "vllm", "--out", str(out)])
    assert code == 0
    assert json.loads(out.read_text())["label"] == "vllm"
    assert "5 passed, 0 failed" in capsys.readouterr().out
    out2 = tmp_path / "sglang.json"
    assert main(["run", "--base-url", url(server, "sglang"), "--label", "sglang", "--out", str(out2)]) == 1
    capsys.readouterr()
    assert main(["compare", str(out), str(out2)]) == 1
    assert "1 of 5 cases differ" in capsys.readouterr().out


def test_main_accepts_several_case_files_and_set(server, tmp_path, capsys):
    f = tmp_path / "adapter.json"
    f.write_text(json.dumps({"cases": [ADAPTER]}))
    out = tmp_path / "o.json"
    code = main(["run", "--base-url", url(server, "vllm"), "--label", "vllm", "--cases", str(f),
                 "--set", "adapter_model=ticket-adapter", "--out", str(out)])
    assert code == 0 and "1 passed, 0 failed" in capsys.readouterr().out


def test_main_reports_a_bad_cases_file_and_exits_2(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    code = main(["run", "--base-url", "http://127.0.0.1:9", "--label", "x", "--cases", str(bad),
                 "--out", str(tmp_path / "o.json")])
    assert code == 2 and "bad.json" in capsys.readouterr().err
