import json
from pathlib import Path

import pytest

from toy_scheduler import Request, Scheduler, load_workload, replay

WORKLOAD = Path(__file__).resolve().parent / "workload.json"


def workload():
    return load_workload(json.load(open(WORKLOAD)))


def firsts(s):
    return {r.id: r.first_token_round for r in s.requests.values()}


# ---- the two modes on one long and six short requests ----
def test_static_holds_seats_until_the_longest_is_done():
    s, rounds = replay(workload(), seats=3, mode="static")
    assert len(rounds) == 16
    assert firsts(s) == {"L": 1, "S1": 1, "S2": 1, "S3": 11, "S4": 11, "S5": 11, "S6": 14}


def test_static_marks_idle_seats():
    s, rounds = replay(workload(), seats=3, mode="static")
    assert rounds[3].marks["S1"] == "_" and rounds[3].marks["S2"] == "_"


def test_continuous_rebuilds_the_group_every_round():
    s, rounds = replay(workload(), seats=3, mode="continuous")
    assert len(rounds) == 10
    assert firsts(s) == {"L": 1, "S1": 1, "S2": 1, "S3": 4, "S4": 4, "S5": 7, "S6": 7}
    assert s.requests["L"].finish_round == 10


def test_continuous_never_idles_a_seat_it_could_fill():
    s, rounds = replay(workload(), seats=3, mode="continuous")
    assert [len(r.emitted) for r in rounds] == [3] * 9 + [1]   # a free seat is filled at once


# ---- the token budget and chunked prefill ----
def test_a_long_prompt_is_read_in_chunks_with_what_the_budget_leaves():
    s = Scheduler(seats=3, token_budget=8, mode="continuous")
    s.add(Request("A", prompt_len=20, output_len=2))
    r1, r2, r3 = s.step(), s.step(), s.step()
    assert [r.batch for r in (r1, r2, r3)] == [[("A", 8)], [("A", 8)], [("A", 4)]]
    assert s.requests["A"].first_token_round == 3


def test_running_requests_are_served_before_waiting_ones():
    s = Scheduler(seats=4, token_budget=6, mode="continuous")
    for i in range(3):
        s.add(Request(f"D{i}", prompt_len=2, output_len=9))
    s.step()  # the three read 2 tokens each: budget 6 is used up
    s.add(Request("P", prompt_len=30, output_len=2))
    rnd = s.step()
    batch = dict(rnd.batch)
    assert [batch["D0"], batch["D1"], batch["D2"]] == [1, 1, 1]   # one token each, first
    assert batch["P"] == 3                                          # the rest of the budget


def test_without_chunking_a_long_prompt_goes_in_one_pass():
    s = Scheduler(seats=2, token_budget=8, mode="continuous", chunked=False)
    s.add(Request("A", prompt_len=20, output_len=2))
    assert s.step().batch == [("A", 20)]


def test_seats_limit_the_requests_running_together():
    s = Scheduler(seats=2, token_budget=100)
    for i in range(5):
        s.add(Request(f"R{i}", prompt_len=4, output_len=5))
    s.step()
    assert len(s.running) == 2 and len(s.waiting) == 3


# ---- preemption ----
def tight():
    s = Scheduler(seats=3, token_budget=64, kv_blocks=6, block_size=4)
    for i in "ABC":
        s.add(Request(i, prompt_len=7, output_len=6))
    return s


def test_the_last_request_to_get_a_seat_is_sent_back():
    s = tight()
    sent = []
    for _ in range(20):
        sent += s.step().preempted
        if s.idle():
            break
    assert sent and sent[0] == "C"
    assert s.preemptions == len(sent)


def test_a_sent_back_request_loses_its_notes_and_goes_to_the_front():
    s = Scheduler(seats=3, kv_blocks=100)
    for i in "AB":
        s.add(Request(i, prompt_len=4, output_len=9))
    s.step()
    s.add(Request("W", prompt_len=4, output_len=2))
    s.waiting[0].arrival = 1
    victim = s.preempt_last()
    assert victim.id == "B"
    assert (victim.computed, victim.blocks, victim.status) == (0, 0, "waiting")
    assert s.waiting[0] is victim and victim.preemptions == 1 and s.preemptions == 1
    assert [r.id for r in s.running] == ["A"]


def test_a_sent_back_request_reads_its_prompt_and_its_answer_so_far_again():
    s = Scheduler(seats=2, kv_blocks=100)
    s.add(Request("A", prompt_len=5, output_len=9))
    s.step(); s.step(); s.step()                     # prompt read, then two more tokens
    assert s.requests["A"].generated == 3
    s.preempt_last()
    rnd = s.step()
    assert rnd.batch == [("A", 5 + 3)]


@pytest.mark.parametrize("blocks", [6, 8, 10, 12, 30])
def test_every_request_finishes_and_memory_never_overflows(blocks):
    s = Scheduler(seats=3, kv_blocks=blocks, block_size=4)
    for r in workload():
        s.add(r)
    for _ in range(500):
        s.step()
        assert s.blocks_used <= blocks
        if s.idle():
            break
    assert all(r.status == "finished" and r.generated == r.output_len for r in s.requests.values())


# ---- prefix cache ----
def test_a_shared_start_is_read_once():
    head = tuple(f"h{i}" for i in range(8))
    a = Request("A", 12, 2, prompt=head + ("a1", "a2", "a3", "a4"))
    b = Request("B", 12, 2, prompt=head + ("b1", "b2", "b3", "b4"))
    s = Scheduler(seats=1, token_budget=64)
    s.add(a); s.step(); s.step()                     # A reads its prompt and finishes
    s.add(b)
    rnd = s.step()
    assert s.prefix_queries == 24 and s.prefix_hits == 8
    assert rnd.batch == [("B", 4)]                   # only the tokens after the shared start


def test_a_prompt_is_never_fully_cached():
    p = tuple(f"h{i}" for i in range(8))
    s = Scheduler(seats=1)
    s.add(Request("A", 8, 1, prompt=p)); s.step()
    s.add(Request("B", 8, 1, prompt=p))
    assert s.step().batch == [("B", 4)]              # the last block is read again
