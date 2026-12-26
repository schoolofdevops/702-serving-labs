import json

import read_runs as rr


def rec(engine, workload, ttft, idx=1, failed=0, wrong=0, sh="h1", mode="concurrency=4", note="", itl=10.0, cpu=10.0, lag=1.0):
    return {"engine": engine, "workload": workload, "run_index": idx, "settings_hash": sh, "mode": mode,
            "note": note, "workload_sha256": "w" * 64,
            "summary": {"sent": 20, "ok": 20 - failed - wrong, "failed": failed, "wrong": wrong,
                        "ttft_p50_ms": ttft, "ttft_p95_ms": ttft * 1.5, "itl_mean_ms": itl,
                        "client_cpu_pct": cpu, "send_lag_max_ms": lag}}


def dump(tmp_path, recs):
    d = tmp_path / "runs"
    d.mkdir(exist_ok=True)
    for r in recs:
        (d / f"{r['engine']}-{r['workload']}-{r['run_index']}-{r['note'] or 'x'}.json").write_text(json.dumps(r))
    return d


def test_one_run_each_says_there_is_no_spread_and_no_claim(tmp_path):
    d = dump(tmp_path, [rec("a", "chat", 100), rec("b", "chat", 80)])
    v = rr.verdicts(rr.load_runs(d))["chat"]
    assert v["status"] == "no-claim" and "one run" in v["text"]


def test_overlapping_spreads_are_inconclusive(tmp_path):
    runs = [rec("a", "chat", t, i + 1) for i, t in enumerate((100, 110, 120))] + \
           [rec("b", "chat", t, i + 1) for i, t in enumerate((105, 115, 125))]
    v = rr.verdicts(rr.load_runs(dump(tmp_path, runs)))["chat"]
    assert v["status"] == "inconclusive" and "overlap" in v["text"]


def test_separated_spreads_name_the_lower_engine_and_the_level(tmp_path):
    runs = [rec("a", "chat", t, i + 1) for i, t in enumerate((100, 102, 104))] + \
           [rec("b", "chat", t, i + 1) for i, t in enumerate((60, 62, 64))]
    v = rr.verdicts(rr.load_runs(dump(tmp_path, runs)))["chat"]
    assert v["status"] == "separated" and v["lower"] == "b" and "level 2" in v["text"]


def test_a_run_with_wrong_or_failed_answers_is_not_comparable(tmp_path):
    runs = [rec("a", "chat", 100), rec("b", "chat", 80, wrong=4)]
    v = rr.verdicts(rr.load_runs(dump(tmp_path, runs)))["chat"]
    assert v["status"] == "not-comparable" and "4 wrong" in v["text"]


def test_different_settings_are_not_comparable(tmp_path):
    runs = [rec("a", "chat", 100), rec("b", "chat", 80, sh="h2")]
    v = rr.verdicts(rr.load_runs(dump(tmp_path, runs)))["chat"]
    assert v["status"] == "not-comparable" and "settings differ" in v["text"]


def test_a_client_that_could_not_keep_up_is_not_comparable(tmp_path):
    runs = [rec("a", "chat", 100), rec("b", "chat", 80, lag=900.0)]
    v = rr.verdicts(rr.load_runs(dump(tmp_path, runs)))["chat"]
    assert v["status"] == "not-comparable" and "client" in v["text"]


def test_tuning_notes_are_left_out_of_the_comparison(tmp_path):
    runs = [rec("a", "chat", 100), rec("b", "chat", 80), rec("a", "chat", 5, 2, note="slots=16")]
    loaded = rr.load_runs(dump(tmp_path, runs))
    assert len(rr.verdicts(loaded)["chat"]["runs"]["a"]) == 1


def test_matrix_reading_inside_and_outside_the_band(tmp_path):
    m = tmp_path / "m.json"
    m.write_text(json.dumps({"runs": [{"engine": "a", "workload": "chat", "ttft_p50_ms": v} for v in (90, 100, 110)]}))
    inside = rr.read_matrix(m, "a", "chat", 105)
    outside = rr.read_matrix(m, "a", "chat", 150)
    assert "inside" in inside and "outside" in outside and "your own setup" in outside
    assert "not published" in rr.read_matrix(tmp_path / "none.json", "a", "chat", 1)


def test_table_has_a_row_per_workload_and_blanks_for_the_decision(tmp_path):
    runs = [rec("a", "chat", 100), rec("b", "chat", 80)]
    t = rr.evidence_table(rr.verdicts(rr.load_runs(dump(tmp_path, runs))), matrix=None)
    assert "| chat |" in t and "evidence level" in t.lower() and "____" in t


def test_files_and_folders_can_be_mixed(tmp_path):
    d = dump(tmp_path, [rec("a", "chat", 100)])
    other = tmp_path / "other"
    other.mkdir()
    f = other / "b.json"
    f.write_text(json.dumps(rec("b", "chat", 80, wrong=4)))
    runs = rr.load_runs([str(d), str(f)])
    assert {r["engine"] for r in runs} == {"a", "b"}
    assert rr.verdicts(runs)["chat"]["status"] == "not-comparable"
