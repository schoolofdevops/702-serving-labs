"""A toy paged KV cache: a pool of equal blocks, a block table for every request, blocks that carry a name
so a new request can reuse a beginning, a copy before a write into a shared block, and eviction of the
oldest free block. Tokens are plain words. Nothing here touches a GPU.

You complete six small pieces, marked TODO 1 to TODO 6. Each has a test group: run
`uv run pytest -q m5/test_block_allocator.py -k pool` (and table, free, prefix, cow, evict).
"""
import hashlib
from collections import deque
from dataclasses import dataclass, field


class OutOfBlocks(Exception):
    """The pool cannot give the request the blocks it needs."""


@dataclass
class Block:
    id: int
    tokens: list = field(default_factory=list)   # the tokens whose notes this block holds
    ref_cnt: int = 0                              # how many requests use this block right now
    name: str | None = None                       # set only when the block is full and cached


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int = 4):
        self.block_size = block_size
        self.blocks = [Block(i) for i in range(num_blocks)]
        self.free_queue = deque(self.blocks)      # front = the block used longest ago
        self.cached = {}                          # name -> block, for blocks that hold a full, named start
        self.tables = {}                          # request id -> its blocks, in order (the block table)
        self.queries = 0                          # prompt tokens looked up in the cache
        self.hits = 0                             # of those, the tokens that were already cached

    # ---- given: small helpers ----

    def blocks_needed(self, num_tokens: int) -> int:
        return -(-num_tokens // self.block_size)  # round up

    def num_free(self) -> int:
        return len(self.free_queue)

    def used_fraction(self) -> float:
        return (len(self.blocks) - len(self.free_queue)) / len(self.blocks)

    @staticmethod
    def block_name(parent: str | None, tokens: list) -> str:
        """The name of a full block: a short code made from the name before it and its own tokens."""
        text = (parent or "") + "|" + " ".join(tokens)
        return hashlib.sha256(text.encode()).hexdigest()[:4]

    def touch(self, block: Block) -> None:
        """One more request uses this block. A block that sat in the free queue leaves it."""
        if block.ref_cnt == 0:
            self.free_queue.remove(block)
        block.ref_cnt += 1

    def cache_full_blocks(self, req_id: str) -> None:
        """Give a name to every full block of the request, in order, and remember it."""
        parent = None
        for block in self.tables[req_id]:
            if len(block.tokens) < self.block_size:
                break
            name = self.block_name(parent, block.tokens)
            if block.name is None and name not in self.cached:
                block.name = name
                self.cached[name] = block
            parent = name

    # ---- TODO 1 and TODO 6: take a block from the pool ----

    def take_block(self) -> Block:
        """Take the block at the front of the free queue, ready for a new request to fill."""
        # TODO 1: if the queue is empty, raise OutOfBlocks. Otherwise take the block at the FRONT (the one used
        # longest ago), empty its tokens, set its ref_cnt to 1 and return it.
        #
        # TODO 6 (Part E, later): a block that still carries a name is cached. Before you hand it out, remove its
        # name from self.cached and set block.name to None. That is eviction.
        raise NotImplementedError("TODO 1: take a block from the pool")

    # ---- TODO 2: hand out the blocks of a new request ----

    def allocate(self, req_id: str, tokens: list) -> list:
        """Give a new request the blocks for its prompt and return its block table."""
        matched = self.find_longest_match(tokens)
        revived = sum(1 for b in matched if b.ref_cnt == 0)   # matched blocks that sit in the free queue
        # TODO 2: work out `needed`, the number of NEW blocks (the prompt's blocks less the matched ones). If the
        # pool cannot give that many (free blocks, less `revived`), raise OutOfBlocks BEFORE changing anything.
        needed = 0
        # ---- given from here ----
        for block in matched:
            self.touch(block)
        new_blocks = [self.take_block() for _ in range(needed)]
        rest = tokens[len(matched) * self.block_size:]
        for i, block in enumerate(new_blocks):
            block.tokens = list(rest[i * self.block_size:(i + 1) * self.block_size])
        self.tables[req_id] = list(matched) + new_blocks
        self.queries += len(tokens)
        self.hits += len(matched) * self.block_size
        self.cache_full_blocks(req_id)
        return self.tables[req_id]

    # ---- TODO 3: give the blocks back ----

    def free(self, req_id: str) -> None:
        """A request is finished: give its blocks back, last block first."""
        # TODO 3: remove the request's table. Go through its blocks from the LAST to the first. Take one off each
        # block's ref_cnt, and when it reaches 0 put the block at the BACK of self.free_queue.
        raise NotImplementedError("TODO 3: give the blocks back")

    # ---- TODO 4: find the longest cached start ----

    def find_longest_match(self, tokens: list) -> list:
        """The cached blocks that already hold the beginning of this prompt, in order."""
        # TODO 4 (Part C): this stub says "no match". Replace it.
        # Walk the prompt one block of tokens at a time, from the start. For each chunk work out its name with
        # self.block_name(parent, chunk), where parent is the name of the block before it (None for the first),
        # and look it up in self.cached. Stop at the first chunk that is not there. Never look at more than
        # (len(tokens) - 1) // block_size blocks: the last prompt token is always read again.
        return []

    # ---- TODO 5: copy before a write ----

    def copy_before_write(self, req_id: str, index: int) -> Block:
        """Return the block the request may write into at this place of its table."""
        # TODO 5 (Part D): this stub always says "write in place". Replace it.
        # If only this request uses the block (ref_cnt is 1), return it. Otherwise take a new block, give it a copy
        # of the old block's tokens, take one off the old block's ref_cnt, point the request's table at the copy,
        # and return the copy.
        return self.tables[req_id][index]

    # ---- given: writing and sharing ----

    def append(self, req_id: str, token: str) -> None:
        """The request writes one more token. A new block is taken only when the last one is full."""
        table = self.tables[req_id]
        if not table or len(table[-1].tokens) == self.block_size:
            table.append(self.take_block())
        else:
            self.copy_before_write(req_id, len(table) - 1)
        table[-1].tokens.append(token)
        self.cache_full_blocks(req_id)

    def fork(self, src_id: str, dst_id: str) -> None:
        """Make a second request that shares every block of the first, partly filled one included."""
        self.tables[dst_id] = list(self.tables[src_id])
        for block in self.tables[dst_id]:
            block.ref_cnt += 1
