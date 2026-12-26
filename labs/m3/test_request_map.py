"""Tests for the request map tool. Written first (TDD). They use a tiny fake source tree, never the real one."""
import json

import pytest

from request_map import (Missing, add_note, load_map, render_list, render_notes, render_show,
                         resolve, check_all)

MAP = {"entries": [
    {"id": "scheduler", "kind": "stop", "name": "Scheduler", "process": "engine core",
     "look": "Which list does a new request go into?",
     "anchors": [{"file": "sched.py", "pattern": r"def add_request", "before": 1, "after": 2}]},
    {"id": "waiting", "kind": "place", "name": "Waiting request", "process": "engine core",
     "look": "Where is the queue made?",
     "anchors": [{"file": "sched.py", "pattern": r"self\.waiting = ", "before": 0, "after": 0}]},
]}


@pytest.fixture
def tree(tmp_path):
    (tmp_path / "sched.py").write_text("a = 1\nself.waiting = Q()\n\ndef add_request(self):\n    x = 1\n    y = 2\n    z = 3\n")
    return tmp_path


def test_resolve_finds_the_first_matching_line_number(tree):
    hits = resolve(MAP["entries"][0], tree)
    assert hits == [("sched.py", 4)]


def test_resolve_raises_when_the_pattern_is_missing(tree):
    entry = {"id": "x", "anchors": [{"file": "sched.py", "pattern": "nothing_here"}]}
    with pytest.raises(Missing) as e:
        resolve(entry, tree)
    assert "nothing_here" in str(e.value)


def test_resolve_raises_when_the_file_is_missing(tree):
    entry = {"id": "x", "anchors": [{"file": "gone.py", "pattern": "a"}]}
    with pytest.raises(Missing):
        resolve(entry, tree)


def test_list_has_one_line_per_entry_and_marks_places(tree):
    text = render_list(MAP, tree)
    lines = text.splitlines()
    assert lines[0].split()[:2] == ["id", "kind"]
    assert any(l.startswith("scheduler") and "sched.py:4" in l for l in lines)
    assert any(l.startswith("waiting") and "place" in l for l in lines)


def test_show_prints_numbered_lines_around_the_anchor_and_the_question(tree):
    text = render_show(MAP["entries"][0], tree)
    assert "sched.py:4" in text
    assert "   3 | " in text and "   4 | def add_request(self):" in text and "   6 | " in text
    assert "   7 |" not in text
    assert "Look for: Which list does a new request go into?" in text


def test_check_all_returns_a_problem_per_missing_anchor(tree):
    bad = {"entries": MAP["entries"] + [{"id": "lost", "anchors": [{"file": "sched.py", "pattern": "zzz"}]}]}
    problems = check_all(bad, tree)
    assert len(problems) == 1 and "lost" in problems[0]
    assert check_all(MAP, tree) == []


def test_notes_are_appended_and_the_last_note_per_id_wins(tmp_path):
    path = tmp_path / "notes.jsonl"
    add_note(path, "scheduler", "first")
    add_note(path, "waiting", "queue made in init")
    add_note(path, "scheduler", "second")
    text = render_notes(MAP, path)
    assert "second" in text and "first" not in text
    assert "queue made in init" in text
    assert len(path.read_text().splitlines()) == 3


def test_notes_table_marks_entries_with_no_note(tmp_path):
    path = tmp_path / "notes.jsonl"
    add_note(path, "scheduler", "x")
    lines = render_notes(MAP, path).splitlines()
    waiting = [l for l in lines if l.startswith("waiting")][0]
    assert waiting.rstrip().endswith("-")
    assert "1 of 2 noted" in lines[-1]


def test_note_for_an_unknown_id_is_refused(tmp_path):
    from request_map import add_checked_note
    with pytest.raises(KeyError):
        add_checked_note(MAP, tmp_path / "n.jsonl", "nope", "text")


def test_load_map_reads_the_supplied_file(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps(MAP))
    assert load_map(p)["entries"][0]["id"] == "scheduler"


def _cli_tree(tmp_path):
    tree = tmp_path / "tree"
    (tree / "vllm").mkdir(parents=True)
    (tree / "sched.py").write_text("self.waiting = Q()\n\ndef add_request(self):\n    pass\n")
    m = tmp_path / "map.json"
    m.write_text(json.dumps(MAP))
    return tree, m


def test_cli_check_exits_one_when_an_anchor_has_moved(tmp_path, capsys):
    from request_map import main
    tree, m = _cli_tree(tmp_path)
    assert main(["--tree", str(tree), "--map", str(m), "check"]) == 0
    (tree / "sched.py").write_text("nothing\n")
    assert main(["--tree", str(tree), "--map", str(m), "check"]) == 1
    assert "MISSING" in capsys.readouterr().out


def test_cli_note_then_notes_round_trip(tmp_path, capsys):
    from request_map import main
    tree, m = _cli_tree(tmp_path)
    n = tmp_path / "n.jsonl"
    assert main(["--tree", str(tree), "--map", str(m), "--notes", str(n), "note", "waiting", "queue"]) == 0
    assert main(["--tree", str(tree), "--map", str(m), "--notes", str(n), "notes"]) == 0
    assert "1 of 2 noted" in capsys.readouterr().out


def test_cli_without_a_tree_says_how_to_fetch_it(tmp_path, capsys):
    from request_map import main
    _, m = _cli_tree(tmp_path)
    assert main(["--tree", str(tmp_path / "none"), "--map", str(m)]) == 2
    assert "fetch-source.sh" in capsys.readouterr().err


def test_the_supplied_map_has_seven_stops_and_three_places():
    m = load_map()
    kinds = [e["kind"] for e in m["entries"]]
    assert kinds.count("stop") == 7 and kinds.count("place") == 3
    assert all(e["anchors"] and e["look"] for e in m["entries"])
