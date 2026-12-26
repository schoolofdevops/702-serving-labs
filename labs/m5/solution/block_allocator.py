"""A toy paged KV cache: a pool of equal blocks, a block table for every request, blocks that carry a name
so a new request can reuse a beginning, a copy before a write into a shared block, and eviction of the
oldest free block. Tokens are plain words. Nothing here touches a GPU.

This is the finished version (the answer to the module 5 lab). Try the lab first.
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
        if not self.free_queue:
            raise OutOfBlocks("the pool has no free block")
        block = self.free_queue.popleft()
        if block.name is not None:                # TODO 6: a cached block loses its name when it is reused
            del self.cached[block.name]
            block.name = None
        block.tokens = []
        block.ref_cnt = 1
        return block

    # ---- TODO 2: hand out the blocks of a new request ----

    def allocate(self, req_id: str, tokens: list) -> list:
        """Give a new request the blocks for its prompt and return its block table."""
        matched = self.find_longest_match(tokens)
        revived = sum(1 for b in matched if b.ref_cnt == 0)   # matched blocks that sit in the free queue
        needed = self.blocks_needed(len(tokens)) - len(matched)
        if needed > self.num_free() - revived:
            raise OutOfBlocks(f"{req_id} needs {needed} new blocks, the pool has {self.num_free() - revived} free")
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
        table = self.tables.pop(req_id)
        for block in reversed(table):
            block.ref_cnt -= 1
            if block.ref_cnt == 0:
                self.free_queue.append(block)

    # ---- TODO 4: find the longest cached start ----

    def find_longest_match(self, tokens: list) -> list:
        """The cached blocks that already hold the beginning of this prompt, in order."""
        matched = []
        parent = None
        limit = (len(tokens) - 1) // self.block_size   # the last prompt token is always read again
        for i in range(limit):
            chunk = tokens[i * self.block_size:(i + 1) * self.block_size]
            name = self.block_name(parent, chunk)
            block = self.cached.get(name)
            if block is None:
                break
            matched.append(block)
            parent = name
        return matched

    # ---- TODO 5: copy before a write ----

    def copy_before_write(self, req_id: str, index: int) -> Block:
        """Return the block the request may write into at this place of its table."""
        table = self.tables[req_id]
        block = table[index]
        if block.ref_cnt == 1:
            return block
        copy = self.take_block()
        copy.tokens = list(block.tokens)
        block.ref_cnt -= 1
        table[index] = copy
        return copy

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
