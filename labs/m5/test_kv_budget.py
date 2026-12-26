"""Tests for the KV memory budget calculator. Written first (TDD)."""
import json

import kv_budget as kb


def test_bytes_per_token_is_key_and_value_for_every_layer_and_kv_head():
    assert kb.bytes_per_token(layers=24, kv_heads=2, head_dim=64, bytes_per_number=4) == 24576
    assert kb.bytes_per_token(layers=24, kv_heads=2, head_dim=64, bytes_per_number=2) == 12288
    assert kb.bytes_per_token(layers=4, kv_heads=4, head_dim=16, bytes_per_number=2) == 1024


def test_budget_rounds_blocks_up_and_multiplies_by_concurrency():
    b = kb.budget(bytes_per_token=12288, context=4096, concurrency=8, block_size=16)
    assert b["bytes_per_request"] == 12288 * 4096
    assert b["blocks_per_request"] == 256 and b["blocks_total"] == 2048
    b = kb.budget(bytes_per_token=1000, context=10, concurrency=3, block_size=4)
    assert b["blocks_per_request"] == 3 and b["blocks_total"] == 9


def test_budget_bytes_are_whole_blocks_not_tokens():
    b = kb.budget(bytes_per_token=1000, context=10, concurrency=3, block_size=4)
    assert b["bytes_total_in_blocks"] == 9 * 4 * 1000     # the last block of each request is held whole


def test_pool_fit_counts_whole_requests():
    assert kb.requests_that_fit(blocks=256, block_size=4, context=512) == 2
    assert kb.requests_that_fit(blocks=256, block_size=4, context=1024) == 1
    assert kb.requests_that_fit(blocks=256, block_size=4, context=4096) == 0


def test_block_upper_bound_uses_only_what_is_left_after_weights_and_overhead():
    gib = 1024 ** 3
    n = kb.blocks_upper_bound(gpu_gib=24, fraction=0.9, weights_gib=2, overhead_gib=3,
                              bytes_per_token=12288, block_size=16)
    expected = int((24 * 0.9 - 2 - 3) * gib // (12288 * 16))
    assert n == expected


def test_a_higher_fraction_gives_more_blocks_in_proportion_to_the_extra_memory():
    a = kb.blocks_upper_bound(24, 0.80, 2, 3, 12288, 16)
    b = kb.blocks_upper_bound(24, 0.90, 2, 3, 12288, 16)
    assert b > a and abs((b - a) - int(24 * 0.10 * 1024 ** 3 // (12288 * 16))) <= 1


def test_the_cli_writes_the_budget_file(tmp_path, capsys):
    out = tmp_path / "kv.json"
    kb.main(["budget", "--layers", "24", "--kv-heads", "2", "--head-dim", "64", "--bytes-per-number", "2",
             "--context", "4096", "--concurrency", "8", "--block-size", "16", "--out", str(out)])
    text = capsys.readouterr().out
    assert "12,288" in text
    saved = json.loads(out.read_text())
    assert saved["bytes_per_token"] == 12288 and saved["blocks_total"] == 2048


def test_the_cli_pool_reports_how_many_requests_fit(capsys):
    kb.main(["pool", "--blocks", "256", "--block-size", "4", "--context", "512"])
    text = capsys.readouterr().out
    assert "1,024 tokens" in text and "2 requests of 512 tokens" in text
