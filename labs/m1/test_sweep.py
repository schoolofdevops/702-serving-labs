import csv

import pytest

from mock_server import MockServer
from sweep import percentile, sweep, write_csv


def test_percentile_small_samples():
    assert percentile([10, 20, 30], 50) == 20
    assert percentile([5], 50) == 5
    assert percentile([1, 2, 3, 4], 100) == 4


@pytest.fixture()
def server():
    s = MockServer(port=0, event_delay_ms=0)
    s.start()
    yield s
    s.stop()


def test_sweep_rows_and_csv(server, tmp_path):
    rows = sweep(f"http://127.0.0.1:{server.port}", "small", "hello", [1, 3], per_client=2, max_tokens=4)
    assert [r["clients"] for r in rows] == [1, 3]
    assert rows[0]["requests"] == 2 and rows[1]["requests"] == 6
    assert all(r["ok"] == r["requests"] for r in rows)
    out = tmp_path / "curve.csv"
    write_csv(rows, str(out))
    read = list(csv.DictReader(open(out)))
    assert read[0]["clients"] == "1"
    assert "ttft_p50_ms" in read[0] and "completion_max_ms" in read[0]
