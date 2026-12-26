import json

import tuning_report as tr


def rec(engine, ttft, note="", idx=1, failed=0):
    return {"engine": engine, "workload": "chat", "run_index": idx, "note": note, "settings_hash": "h",
            "summary": {"sent": 20, "ok": 20 - failed, "failed": failed, "wrong": 0, "ttft_p50_ms": ttft,
                        "itl_mean_ms": 10.0}}


def test_helped_and_did_not_help():
    runs = [rec("a", 100), rec("a", 70, "slots=8", 2), rec("a", 99, "slots=16", 3),
            rec("b", 100), rec("b", 98, "slots=8", 2), rec("b", 120, "slots=16", 3)]
    rows = tr.report(runs)
    by = {(r["engine"], r["note"]): r for r in rows["rows"]}
    assert by[("a", "slots=8")]["verdict"] == "helped"
    assert by[("a", "slots=16")]["verdict"] == "did not help"
    assert by[("b", "slots=16")]["verdict"] == "did not help"
    assert rows["equal_tries"] is True


def test_the_baseline_is_the_median_of_the_baseline_runs():
    runs = [rec("a", 100), rec("a", 140, idx=2), rec("a", 102, idx=3), rec("a", 60, "x", 4)]
    assert tr.report(runs)["rows"][0]["baseline_ms"] == 102


def test_unequal_tries_are_flagged():
    runs = [rec("a", 100), rec("a", 70, "x", 2), rec("a", 60, "y", 3), rec("b", 100), rec("b", 70, "x", 2)]
    r = tr.report(runs)
    assert r["equal_tries"] is False and r["tries"] == {"a": 2, "b": 1}


def test_a_try_with_failures_is_not_counted_as_help():
    runs = [rec("a", 100), rec("a", 50, "x", 2, failed=3)]
    assert tr.report(runs)["rows"][0]["verdict"] == "not comparable"
