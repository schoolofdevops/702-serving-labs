"""Tests for the request script. Written first (TDD)."""
from pathlib import Path

import send


def test_the_prompt_is_the_standing_instruction_then_the_question():
    p = send.build_prompt("Where is my refund?")
    text = (Path(send.__file__).parent / "standing-instruction.txt").read_text().strip()
    assert p.startswith(text) and p.endswith("Where is my refund?")


def test_two_questions_share_the_whole_instruction_as_a_beginning():
    a, b = send.build_prompt("Where is my refund?").split(), send.build_prompt("Can I cancel my plan?").split()
    n = 0
    while a[n] == b[n]:
        n += 1
    assert n >= 80          # at least eighty shared words, twenty blocks of four


def test_the_instruction_has_no_trailing_text_that_would_shift_the_blocks():
    assert send.build_prompt("x").count("Customer question follows after this line.") == 1
