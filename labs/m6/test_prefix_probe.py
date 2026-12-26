"""Tests for the module 6 harness. Written first (TDD), run against the toy radix server."""
import json
import os

import pytest

import prefix_probe as pp
from toy_server import ToyServer


@pytest.fixture()
def server():
    s = ToyServer(port=0, prefill_ms_per_token=0.3, event_delay_ms=0, enable_cache_report=True)
    s.start()
    yield s
    s.stop()


def url(s):
    return f"http://127.0.0.1:{s.port}"


def test_the_three_prompts_are_built_from_locked_texts():
    k = pp.kind_messages()
    assert set(k) == {"cold", "identical", "partly", "unrelated"}
    sys_of = lambda name: k[name][0]["content"]
    assert sys_of("cold") == sys_of("identical") != sys_of("partly")
    assert sys_of("unrelated") != sys_of("cold")
    assert k["cold"][1]["content"] == k["partly"][1]["content"] == k["unrelated"][1]["content"]
    # partly shared: the same first rules, then different rules
    a, b = sys_of("cold").splitlines(), sys_of("partly").splitlines()
    assert a[:5] == b[:5] and a[-1] != b[-1]


def test_send_returns_reused_tokens_and_a_first_token_time(server):
    msgs = pp.kind_messages()["cold"]
    r1 = pp.send(url(server), "small", msgs)
    r2 = pp.send(url(server), "small", msgs)
    assert r1["cached_tokens"] == 0 and r1["status"] == "ok"
    assert r2["cached_tokens"] == r2["prompt_tokens"] - 1
    assert r2["ttft_ms"] < r1["ttft_ms"]


def test_send_reports_none_when_the_server_hides_the_field():
    s = ToyServer(port=0, prefill_ms_per_token=0, event_delay_ms=0, enable_cache_report=False)
    s.start()
    try:
        r = pp.send(url(s), "small", pp.kind_messages()["cold"])
        assert r["cached_tokens"] is None
    finally:
        s.stop()


def test_kinds_run_orders_the_three_by_reused_tokens(server, tmp_path):
    recs = pp.run_kinds(url(server), "small", reps=3, out=str(tmp_path / "k.jsonl"))
    med = pp.medians(recs, "cached_tokens")
    assert med["cold"] == 0
    assert med["identical"] > med["partly"] > med["unrelated"]
    ttft = pp.medians(recs, "ttft_ms")
    assert ttft["identical"] < ttft["partly"] < ttft["unrelated"]
    assert ttft["unrelated"] == pytest.approx(ttft["cold"], rel=0.5)
    share = med["partly"] / pp.medians(recs, "prompt_tokens")["partly"]
    assert 0.3 < share < 0.7  # about half of the prompt is shared


def test_kinds_run_writes_one_line_per_request(server, tmp_path):
    out = tmp_path / "k.jsonl"
    pp.run_kinds(url(server), "small", reps=2, out=str(out))
    lines = [json.loads(l) for l in out.read_text().splitlines()]
    assert len(lines) == 2 * 3 * 2  # per repetition: a primer and a probe for each of three kinds
    assert {l["kind"] for l in lines} == {"cold", "identical", "partly", "unrelated"}
    assert all("rep" in l for l in lines)


def test_kinds_order_alternates_between_repetitions():
    assert pp.kind_order(1) != pp.kind_order(2) != pp.kind_order(3)
    assert sorted(pp.kind_order(2)) == ["identical", "partly", "unrelated"]


def test_kinds_table_has_a_row_per_kind(server, tmp_path):
    recs = pp.run_kinds(url(server), "small", reps=2, out=str(tmp_path / "k.jsonl"))
    t = pp.kinds_table(recs)
    for name in ("cold", "identical", "partly shared", "unrelated"):
        assert name in t
    assert "reused" in t.splitlines()[0]


def test_classes_shared_prefix_raises_reuse_of_the_long_class_only(server):
    distinct = pp.run_classes(url(server), "small", prefix="distinct", n=8)
    shared = pp.run_classes(url(server), "small", prefix="shared", n=8)
    d = pp.class_summary(distinct)
    s = pp.class_summary(shared)
    assert s["long"]["reused_pct"] > d["long"]["reused_pct"] + 50
    assert s["long"]["ttft_ms"] < d["long"]["ttft_ms"]
    assert s["short"]["reused_pct"] < 50
    assert s["long"]["ok"] == s["long"]["n"]


def test_layout_field_last_keeps_reuse_and_field_first_loses_it(server, tmp_path):
    good = pp.run_layout(url(server), "small", template_path=os.path.join(pp.HERE, "template.txt"), sessions=6, seed=1)
    bad_t = tmp_path / "bad.txt"
    bad_t.write_text("Session id: {session}\n{policy}\nCustomer plan: {plan}\n")
    bad = pp.run_layout(url(server), "small", template_path=str(bad_t), sessions=6, seed=1)
    g, b = pp.layout_summary(good), pp.layout_summary(bad)
    assert g["reused_pct"] > 70
    assert b["reused_pct"] < 10
    assert g["ttft_ms"] < b["ttft_ms"]


def test_layout_seed_changes_the_session_mix():
    a = pp.session_mix(1, 6)
    b = pp.session_mix(2, 6)
    assert a != b and len(a) == len(b) == 6
    assert pp.session_mix(1, 6) == a


def test_json_run_reports_both_modes(server):
    recs = pp.run_json(url(server), "small", n=3)
    s = pp.json_summary(recs)
    assert set(s) == {"plain", "schema"}
    assert s["schema"]["parses"] == 3
    assert s["plain"]["n"] == s["schema"]["n"] == 3


def test_cli_kinds_prints_the_table(server, tmp_path, capsys):
    pp.main(["--base-url", url(server), "kinds", "--reps", "2", "--out", str(tmp_path / "k.jsonl")])
    out = capsys.readouterr().out
    assert "identical" in out and "unrelated" in out


def test_cli_send_prints_one_line(server, capsys):
    pp.main(["--base-url", url(server), "send", "--kind", "cold"])
    pp.main(["--base-url", url(server), "send", "--kind", "identical"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 2 and lines[1].split()[0] == "identical"


def test_layout_records_carry_the_first_line_of_the_template(server):
    recs = pp.run_layout(url(server), "small", template_path=os.path.join(pp.HERE, "template.txt"), sessions=2, seed=1)
    assert all(r["first_line"] == "{policy}" for r in recs)
    assert "first line: {policy}" in pp.layout_table(recs, os.path.join(pp.HERE, "template.txt"))
