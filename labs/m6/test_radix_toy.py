"""Tests for the toy radix cache. Written first (TDD). The rules follow SGLang's radix_cache.py at the pinned tag."""
from radix_toy import RadixCache


def toks(s):
    return s.split()


def test_empty_tree_matches_nothing():
    c = RadixCache()
    n, _ = c.match(toks("a b c"))
    assert n == 0


def test_insert_then_match_the_whole_sequence():
    c = RadixCache()
    c.insert(toks("a b c d"))
    n, _ = c.match(toks("a b c d"))
    assert n == 4
    assert c.size == 4


def test_match_stops_at_the_first_token_that_differs():
    c = RadixCache()
    c.insert(toks("a b c d"))
    n, _ = c.match(toks("a b x y"))
    assert n == 2


def test_max_len_caps_the_match():
    c = RadixCache()
    c.insert(toks("a b c d"))
    n, _ = c.match(toks("a b c d"), max_len=3)
    assert n == 3


def test_partial_match_splits_a_node_in_two():
    c = RadixCache()
    c.insert(toks("a b c d"))
    c.match(toks("a b x y"))
    # one node "a b" with one child "c d"
    root = c.root
    (first,) = root.children.values()
    assert first.key == ["a", "b"]
    (second,) = first.children.values()
    assert second.key == ["c", "d"]
    assert c.size == 4


def test_insert_after_split_adds_a_second_branch_without_storing_the_shared_part_twice():
    c = RadixCache()
    c.insert(toks("a b c d"))
    c.insert(toks("a b x y"))
    assert c.size == 6  # a b + c d + x y
    assert sorted(len(n.key) for n in c.nodes()) == [2, 2, 2]


def test_unrelated_sequence_makes_a_second_branch_from_the_root():
    c = RadixCache()
    c.insert(toks("a b"))
    c.insert(toks("x y"))
    assert len(c.root.children) == 2


def test_insert_returns_how_many_tokens_were_new():
    c = RadixCache()
    assert c.insert(toks("a b c")) == 3
    assert c.insert(toks("a b c")) == 0
    assert c.insert(toks("a b c d e")) == 2


def test_evict_takes_the_least_recently_used_leaf_first():
    c = RadixCache()
    c.insert(toks("a 1 1"))
    c.insert(toks("b 2 2"))
    c.match(toks("a 1 1"))  # touch the first branch: now the second is older
    freed = c.evict(1)
    assert freed == 3
    assert c.match(toks("a 1 1"))[0] == 3
    assert c.match(toks("b 2 2"))[0] == 0


def test_only_leaves_are_evicted_and_a_shared_start_goes_last():
    c = RadixCache()
    c.insert(toks("s s c d"))
    c.insert(toks("s s x y"))  # shared start "s s", two leaves
    c.evict(1)  # one leaf goes, the shared start stays
    assert c.match(toks("s s"))[0] == 2
    c.evict(1)  # the other leaf goes; now the shared start is a leaf
    assert c.size == 2
    c.evict(1)
    assert c.size == 0


def test_a_locked_branch_is_never_evicted():
    c = RadixCache()
    c.insert(toks("a 1 1"))
    _, node = c.match(toks("a 1 1"))
    c.lock(node)
    c.insert(toks("b 2 2"))
    freed = c.evict(10)
    assert freed == 3  # only the unlocked branch
    assert c.size == 3
    c.unlock(node)
    assert c.evict(10) == 3


def test_capacity_evicts_old_branches_to_make_room():
    c = RadixCache(capacity=6)
    c.insert(toks("a 1 1"))
    c.insert(toks("b 2 2"))
    c.insert(toks("c 3 3"))
    assert c.size <= 6
    assert c.match(toks("a 1 1"))[0] == 0  # oldest went
    assert c.match(toks("c 3 3"))[0] == 3


def test_flush_empties_the_tree():
    c = RadixCache()
    c.insert(toks("a b c"))
    c.flush()
    assert c.size == 0
    assert c.match(toks("a b c"))[0] == 0


def test_render_shows_run_lengths_and_the_tree_shape():
    c = RadixCache()
    c.insert(toks("a b c d"))
    c.insert(toks("a b x y"))
    out = c.render()
    assert out.splitlines()[0] == "(root)"
    assert "[2 tokens] a b" in out
    assert "[2 tokens] c d" in out
    assert "[2 tokens] x y" in out
