"""Run the four scenarios of module 5 on your block allocator and print the pool after each step.

  uv run python m5/toy.py exhaust    use up the pool, make a request wait, free one
  uv run python m5/toy.py reuse      send prompts that share a beginning
  uv run python m5/toy.py cow        two requests share a partly filled block, then one writes
  uv run python m5/toy.py evict      fill the pool with cached blocks, then take the oldest

It loads the allocator from m5/block_allocator.py (set M5_ALLOCATOR_FILE to use another copy).
"""
import sys

from allocator_loader import load_allocator

M = load_allocator()
Alloc, OutOfBlocks = M.BlockAllocator, M.OutOfBlocks


def words(prefix, n):
    return [f"{prefix}{i}" for i in range(1, n + 1)]


def show(a, note=""):
    free = a.num_free()
    print(f"pool: {len(a.blocks)} blocks of {a.block_size} places, {free} free{note}")
    for b in a.blocks:
        places = "#" * len(b.tokens) + "." * (a.block_size - len(b.tokens))
        state = f"ref {b.ref_cnt}" if b.ref_cnt else "free "
        name = f"name {b.name}" if b.name else "name -   "
        text = " ".join(b.tokens[:6])
        print(f"  {b.id}  [{places}]  {state}  {name}  {text}")
    print("  free queue, front first:", " ".join(str(b.id) for b in a.free_queue) or "(empty)")
    tables = "   ".join(f"{r} -> {' '.join(str(b.id) for b in t)}" for r, t in a.tables.items())
    print("  block tables:", tables or "(none)")
    print()


def exhaust():
    a = Alloc(8, 4)
    print("A arrives with 10 tokens")
    a.allocate("A", words("a", 10))
    print("B arrives with 13 tokens")
    a.allocate("B", words("b", 13))
    show(a)
    print("C arrives with 9 tokens and needs 3 blocks")
    try:
        a.allocate("C", words("c", 9))
    except OutOfBlocks as e:
        print(f"C must wait: {e}\n")
    print("A finishes and gives its blocks back")
    a.free("A")
    show(a)
    print("C tries again")
    a.allocate("C", words("c", 9))
    show(a)
    for r, t in a.tables.items():
        held = len(t) * a.block_size
        used = sum(len(b.tokens) for b in t)
        print(f"{r}: {len(t)} blocks, {held} places held, {used} used, {held - used} empty")


SYS = "you are a helpful assistant answer in short".split()
P1 = SYS + "lines where is my refund".split()
P2 = SYS + "lines can I cancel my plan".split()


def evicted_since(a, before):
    for b in a.blocks:
        if before[b.id] and b.name != before[b.id]:
            print(f"evicted: block {b.id} lost its name {before[b.id]}")


def request(a, req_id, tokens):
    h0 = a.hits
    before = {b.id: b.name for b in a.blocks}
    table = a.allocate(req_id, tokens)
    reused = a.hits - h0
    ids = " ".join(str(b.id) for b in table)
    print(f"{req_id}: {len(tokens)} prompt tokens, {reused} found cached, table {ids}, "
          f"blocks reused {reused // a.block_size}")
    print(f"   running total: queries {a.queries}, hits {a.hits}")
    evicted_since(a, before)


def reuse():
    a = Alloc(8, 4)
    print("A sends a 13-token prompt and finishes. Its full blocks keep their names.")
    request(a, "A", P1)
    a.free("A")
    show(a)
    print("B sends a new prompt that begins the same way and ends differently")
    request(a, "B", P2)
    show(a)
    print("C sends the first 8 tokens of A's prompt again (both blocks are cached)")
    request(a, "C", SYS)
    show(a)


def cow():
    a = Alloc(8, 4)
    print("A has 6 tokens: one full block and one block with two places filled")
    a.allocate("A", words("a", 6))
    print("B starts from the same blocks (its table points at the same two blocks)")
    a.fork("A", "B")
    show(a)
    print("A writes its next token")
    a.append("A", "NEW")
    show(a, "   <- A got its own copy of the second block")
    print("B writes its next token")
    a.append("B", "OTHER")
    show(a, "   <- B's block had one user left, so it was written in place")


def evict():
    a = Alloc(8, 4)
    print("A (12 tokens) finishes, then B (12 tokens) finishes. All six full blocks keep their names.")
    a.allocate("A", words("a", 12))
    a.free("A")
    a.allocate("B", words("b", 12))
    a.free("B")
    show(a)
    print("D arrives with 12 tokens and needs 3 blocks")
    before = {b.id: b.name for b in a.blocks}
    a.allocate("D", words("d", 12))
    evicted_since(a, before)
    show(a)
    print("D finishes. A comes back with 13 tokens, the same 12 words plus one")
    a.free("D")
    request(a, "A2", words("a", 13))
    show(a)


SCENARIOS = {"exhaust": exhaust, "reuse": reuse, "cow": cow, "evict": evict}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in SCENARIOS:
        print(__doc__)
        sys.exit(2)
    SCENARIOS[sys.argv[1]]()
