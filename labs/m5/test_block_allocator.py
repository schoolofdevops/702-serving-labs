"""Tests for the toy block allocator you complete in module 5. Written first (TDD).

They run against m5/block_allocator.py (your file). Test names say which part of the lab they belong to:
pool, table, free, prefix, cow, evict. Run one group with `-k`, for example `pytest -q m5/test_block_allocator.py -k pool`.
"""
import pytest

from allocator_loader import load_allocator

M = load_allocator()
Alloc, OutOfBlocks = M.BlockAllocator, M.OutOfBlocks


def words(prefix, n):
    return [f"{prefix}{i}" for i in range(1, n + 1)]


def alloc(num_blocks=8, block_size=4):
    return Alloc(num_blocks, block_size)


# ---- part B: the pool and the block table (TODO 1, TODO 2) ----

def test_pool_starts_with_all_blocks_unused_and_numbered_in_order():
    a = alloc()
    assert a.num_free() == 8
    assert [b.id for b in a.free_queue] == list(range(8))


def test_pool_take_block_gives_the_front_block_and_marks_it_used():
    a = alloc()
    b = a.take_block()
    assert b.id == 0 and b.ref_cnt == 1 and b.tokens == []
    assert a.num_free() == 7


def test_pool_take_block_from_an_empty_pool_raises():
    a = alloc(1)
    a.take_block()
    with pytest.raises(OutOfBlocks):
        a.take_block()


def test_table_ten_tokens_hold_three_blocks_the_last_half_full():
    a = alloc()
    table = a.allocate("A", words("a", 10))
    assert len(table) == 3
    assert [len(b.tokens) for b in table] == [4, 4, 2]
    assert a.num_free() == 5


def test_table_blocks_are_numbered_in_the_order_they_were_taken():
    a = alloc()
    a.allocate("A", words("a", 10))
    assert [b.id for b in a.tables["A"]] == [0, 1, 2]


def test_table_exact_multiple_of_block_size_has_no_partial_block():
    a = alloc()
    table = a.allocate("A", words("a", 8))
    assert [len(b.tokens) for b in table] == [4, 4]


def test_pool_a_request_that_does_not_fit_raises_and_changes_nothing():
    a = alloc()
    a.allocate("A", words("a", 10))
    a.allocate("B", words("b", 13))
    assert a.num_free() == 1
    with pytest.raises(OutOfBlocks):
        a.allocate("C", words("c", 9))
    assert a.num_free() == 1 and "C" not in a.tables


def test_pool_a_request_that_fits_exactly_takes_the_last_blocks():
    a = alloc(3)
    a.allocate("A", words("a", 12))
    assert a.num_free() == 0
    assert a.used_fraction() == 1.0


def test_table_append_takes_a_new_block_only_when_the_last_is_full():
    a = alloc()
    a.allocate("A", words("a", 6))          # blocks hold 4 and 2
    a.append("A", "x")
    a.append("A", "y")                       # last block now full
    assert len(a.tables["A"]) == 2
    a.append("A", "z")                       # needs a third block
    assert len(a.tables["A"]) == 3
    assert [len(b.tokens) for b in a.tables["A"]] == [4, 4, 1]


# ---- part B: free a request (TODO 3) ----

def test_free_gives_every_block_back_and_removes_the_request():
    a = alloc()
    a.allocate("A", words("a", 10))
    a.free("A")
    assert a.num_free() == 8 and "A" not in a.tables


def test_free_puts_the_blocks_back_last_block_first():
    a = alloc()
    a.allocate("A", words("a", 10))          # blocks 0, 1, 2
    a.free("A")
    assert [b.id for b in a.free_queue][-3:] == [2, 1, 0]


def test_free_lets_a_waiting_request_take_the_freed_blocks_scattered():
    a = alloc()
    a.allocate("A", words("a", 10))          # 0 1 2
    a.allocate("B", words("b", 13))          # 3 4 5 6
    a.free("A")                              # queue: 7 2 1 0
    table = a.allocate("C", words("c", 9))
    assert [b.id for b in table] == [7, 2, 1]


def test_free_keeps_a_block_that_another_request_still_uses():
    a = alloc()
    a.allocate("A", words("a", 6))
    a.fork("A", "B")
    a.free("A")
    assert all(b.ref_cnt == 1 for b in a.tables["B"])
    assert a.num_free() == 6


# ---- part C: prefix reuse (TODO 4) ----

SYS = "you are a helpful assistant answer in short".split()          # 8 tokens: two full blocks
P1 = SYS + "lines where is my refund".split()                         # 13 tokens
P2 = SYS + "lines can I cancel my plan".split()                       # 14 tokens


def test_prefix_the_name_of_a_block_depends_on_the_block_before_it():
    n0 = Alloc.block_name(None, ["a", "b"])
    assert Alloc.block_name(None, ["a", "b"]) == n0
    assert Alloc.block_name("x", ["a", "b"]) != n0


def test_prefix_nothing_is_cached_on_the_first_request():
    a = alloc()
    a.allocate("A", P1)
    assert (a.queries, a.hits) == (13, 0)


def test_prefix_only_full_blocks_get_a_name():
    a = alloc()
    a.allocate("A", P1)                      # 3 full blocks and one token
    assert len(a.cached) == 3
    assert a.tables["A"][-1].name is None


def test_prefix_a_new_request_reuses_the_matching_start_and_stops_at_the_first_difference():
    a = alloc()
    a.allocate("A", P1)
    a.free("A")
    table = a.allocate("B", P2)
    first_two = [b.id for b in table[:2]]
    assert first_two == [0, 1]               # the very same blocks A used
    assert table[2].id not in (0, 1, 2)      # the third block differs, so it is new
    assert (a.queries, a.hits) == (13 + 14, 8)


def test_prefix_reuse_is_pointing_and_does_not_copy():
    a = alloc()
    a.allocate("A", P1)
    a.allocate("B", P2)                      # A still running
    assert a.tables["B"][0] is a.tables["A"][0]
    assert a.tables["A"][0].ref_cnt == 2


def test_prefix_reused_blocks_leave_the_queue_of_unused_blocks():
    a = alloc()
    a.allocate("A", P1)
    a.free("A")
    a.allocate("B", P2)                      # 2 reused, 2 new (14 tokens = 4 blocks)
    assert all(b.id not in (0, 1) for b in a.free_queue)
    assert a.num_free() == 8 - 4


def test_prefix_a_full_match_is_capped_one_token_short():
    a = alloc()
    a.allocate("A", SYS)                     # 8 tokens, two full blocks, both cached
    a.free("A")
    table = a.allocate("B", SYS)
    assert (a.queries, a.hits) == (16, 4)    # only the first block is reused
    assert [b.id for b in table] == [0, 2]   # the second block is read again, in a new block


def test_prefix_a_different_first_block_matches_nothing_even_if_later_words_repeat():
    a = alloc()
    a.allocate("A", P1)
    a.free("A")
    a.allocate("B", ["hello"] + P1[1:])
    assert a.hits == 0


def test_prefix_reuse_counts_blocks_that_were_revived_when_checking_for_room():
    a = alloc(4)
    a.allocate("A", P1)                      # 4 blocks: whole pool
    a.free("A")
    a.allocate("B", P1)                      # 3 reused + 1 new = 4 blocks, all 4 free blocks
    assert a.num_free() == 0


# ---- part D: copy on write (TODO 5) ----

def test_cow_a_shared_block_is_copied_before_a_write():
    a = alloc()
    a.allocate("A", words("a", 6))           # blocks 0 (full) and 1 (two tokens)
    a.fork("A", "B")
    shared = a.tables["A"][1]
    assert shared.ref_cnt == 2
    a.append("A", "NEW")
    assert a.tables["A"][1] is not shared
    assert a.tables["A"][1].tokens == ["a5", "a6", "NEW"]
    assert shared.tokens == ["a5", "a6"]     # B's notes are untouched
    assert a.tables["B"][1] is shared and shared.ref_cnt == 1


def test_cow_the_first_block_stays_shared():
    a = alloc()
    a.allocate("A", words("a", 6))
    a.fork("A", "B")
    a.append("A", "NEW")
    assert a.tables["A"][0] is a.tables["B"][0] and a.tables["A"][0].ref_cnt == 2


def test_cow_a_block_with_one_user_is_written_in_place():
    a = alloc()
    a.allocate("A", words("a", 6))
    last = a.tables["A"][1]
    a.append("A", "NEW")
    assert a.tables["A"][1] is last
    assert a.num_free() == 6


def test_cow_after_the_copy_the_other_request_writes_in_place():
    a = alloc()
    a.allocate("A", words("a", 6))
    a.fork("A", "B")
    a.append("A", "NEW")
    old = a.tables["B"][1]
    a.append("B", "OTHER")
    assert a.tables["B"][1] is old and old.tokens == ["a5", "a6", "OTHER"]


def test_cow_copy_before_write_returns_the_block_the_request_now_holds():
    a = alloc()
    a.allocate("A", words("a", 6))
    a.fork("A", "B")
    got = a.copy_before_write("A", 1)
    assert got is a.tables["A"][1] and got.tokens == ["a5", "a6"] and got.ref_cnt == 1


# ---- part E: eviction (TODO 6) ----

def filled_and_freed():
    a = alloc()
    a.allocate("A", words("a", 12))          # blocks 0 1 2, all full and named
    a.free("A")
    a.allocate("B", words("b", 12))          # blocks 3 4 5
    a.free("B")                              # queue: 6 7 2 1 0 5 4 3
    return a


def test_evict_unused_blocks_keep_their_names_until_they_are_reused():
    a = filled_and_freed()
    assert len(a.cached) == 6 and a.num_free() == 8


def test_evict_never_used_blocks_go_first_and_evict_nothing():
    a = filled_and_freed()
    a.allocate("D", words("d", 8))           # takes 6 and 7
    assert len(a.cached) == 8                # nothing was evicted: D's two names are new
    assert all(a.blocks[i].name is not None for i in range(6))


def test_evict_the_oldest_cached_block_loses_its_name_first():
    a = filled_and_freed()
    old_name = a.blocks[2].name              # block 2 is A's last block
    a.allocate("D", words("d", 12))          # takes 6, 7, 2
    assert old_name not in a.cached
    assert a.blocks[2].tokens == ["d9", "d10", "d11", "d12"] and a.blocks[2].ref_cnt == 1


def test_evict_the_shared_start_of_a_finished_request_survives_longest():
    a = filled_and_freed()
    a.allocate("D", words("d", 12))          # evicts A's last block (2)
    a.free("D")
    table = a.allocate("A2", words("a", 13))
    # blocks 0 and 1 (A's first two) still match; the evicted third block is read again
    assert a.hits == 8 and [b.id for b in table[:2]] == [0, 1]


def test_evict_a_block_in_use_is_never_taken():
    a = alloc(3)
    a.allocate("A", words("a", 12))          # whole pool, all in use
    with pytest.raises(OutOfBlocks):
        a.allocate("B", words("b", 4))
    assert all(b.ref_cnt == 1 for b in a.tables["A"])


def test_evict_a_name_can_no_longer_be_matched_after_eviction():
    a = alloc(4)
    a.allocate("A", words("a", 13))          # blocks 0 1 2 named, block 3 partial
    a.free("A")                              # queue 3 2 1 0
    a.allocate("B", words("b", 8))           # takes 3 (no name) and 2 (A's last full block: evicted)
    a.free("B")
    a.allocate("A2", words("a", 13))
    assert a.hits == 8                       # not 12: the third block's name is gone
