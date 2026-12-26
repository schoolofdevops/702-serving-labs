import configparser
import pathlib

import pytest

from check_sheet import check

TEMPLATE = pathlib.Path(__file__).parent / "traffic-sheet.template.ini"


def filled(tmp_path, core=True, optional=True, **override):
    cp = configparser.ConfigParser()
    cp.read(TEMPLATE)
    if core:
        for run, vals in {"run_a": (60, 25, 15, 74240), "run_b": (30, 55, 15, 131840)}.items():
            for k, v in zip(("requests_a", "requests_b", "requests_c", "total_input_tokens"), vals):
                cp[run][k] = str(v)
        cp["prediction"].update(metric_that_moves="ttft", direction="up",
                                reason="more prompt tokens to prefill per request")
    if optional:
        cp["run_a"]["input_tokens_per_second"] = "1484.8"
        cp["run_b"]["input_tokens_per_second"] = "2636.8"
        cp["check"].update(percent_change_input_rate="77.6", prediction_held="unclear",
                           what_i_would_measure_next="queue depth")
    for k, v in override.items():
        sec, key = k.split("__")
        cp[sec][key] = v
    p = tmp_path / "sheet.ini"
    with open(p, "w") as f:
        cp.write(f)
    return str(p)


def test_template_is_unfilled_for_core():
    assert check(str(TEMPLATE), "core")


def test_filled_core_passes(tmp_path):
    assert check(filled(tmp_path, optional=False), "core") == []


def test_wrong_total_is_reported(tmp_path):
    problems = check(filled(tmp_path, run_b__total_input_tokens="130000"), "core")
    assert any("run_b" in p and "total_input_tokens" in p for p in problems)


def test_prediction_vocabulary(tmp_path):
    problems = check(filled(tmp_path, prediction__direction="sideways"), "core")
    assert any("direction" in p for p in problems)


def test_optional_needs_rates(tmp_path):
    assert check(filled(tmp_path, optional=False), "optional")
    assert check(filled(tmp_path), "optional") == []


def test_optional_wrong_percent(tmp_path):
    problems = check(filled(tmp_path, check__percent_change_input_rate="50"), "optional")
    assert any("percent_change_input_rate" in p for p in problems)
