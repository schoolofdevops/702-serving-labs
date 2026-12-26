"""Tests for the record table. Written first (TDD)."""
import json

from show_records import render


def row(**kw):
    r = {"request_id": "r1", "attempt": 1, "format": "chat", "status": "ok", "failure": None,
         "finish_reason": "stop", "first_content_ms": 12.3456, "last_content_ms": 40.0,
         "completion_ms": 41.5, "first_event_tokens": 3}
    r.update(kw)
    return r


def test_table_has_one_line_per_record_and_a_header():
    text = render([row(), row(request_id="r2", status="failed", failure="length_cut", first_event_tokens=None)])
    lines = text.splitlines()
    assert lines[0].split()[:3] == ["id", "try", "result"]
    assert len(lines) == 4  # header, two rows, summary
    assert "length_cut" in lines[2]
    assert "-" in lines[2].split()  # a missing value prints as a dash


def test_summary_counts_by_result():
    text = render([row(), row(status="cancelled"), row(status="failed", failure="timeout")])
    assert "3 records: 1 ok, 1 cancelled, 1 failed" in text.splitlines()[-1]


def test_numbers_are_rounded_to_one_decimal():
    assert "12.3" in render([row()]) and "12.3456" not in render([row()])
