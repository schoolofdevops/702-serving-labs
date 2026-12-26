"""Tests for the scenario printer. Written first (TDD). They run against the allocator file in use."""
import toy


def run(name, capsys):
    toy.SCENARIOS[name]()
    return capsys.readouterr().out


def test_exhaust_makes_c_wait_then_gives_it_scattered_blocks(capsys):
    out = run("exhaust", capsys)
    assert "C must wait" in out
    assert "C -> 7 2 1" in out


def test_exhaust_reports_internal_waste_per_request(capsys):
    out = run("exhaust", capsys)
    assert "B: 4 blocks, 16 places held, 13 used, 3 empty" in out
    assert "C: 3 blocks, 12 places held, 9 used, 3 empty" in out


def test_reuse_second_prompt_finds_two_blocks_and_a_full_match_is_capped(capsys):
    out = run("reuse", capsys)
    assert "B: 14 prompt tokens, 8 found cached" in out
    assert "C: 8 prompt tokens, 4 found cached" in out


def test_cow_gives_a_its_own_copy_and_b_writes_in_place(capsys):
    out = run("cow", capsys)
    assert "A -> 0 2   B -> 0 1" in out
    assert "a5 a6 NEW" in out and "a5 a6 OTHER" in out


def test_evict_names_the_block_that_lost_its_name_and_the_shared_start_survives(capsys):
    out = run("evict", capsys)
    assert "evicted: block 2 lost its name" in out
    assert "A2: 13 prompt tokens, 8 found cached" in out
