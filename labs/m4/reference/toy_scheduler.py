"""A toy scheduler for continuous batching. CPU only, standard library only.

One call to step() is one round: every request in the round gets its next piece of work.
Tokens here are made-up counts, not measurements. The model is a reduced form of what
vLLM's scheduler does (see the lesson): running requests first, then waiting ones in
arrival order, within a token budget, a seat limit and a pool of KV blocks.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class Request:
    id: str
    prompt_len: int
    output_len: int
    arrival: int = 1
    prompt: tuple = ()          # prompt tokens, only used by the prefix cache
    # state, owned by the scheduler
    computed: int = 0           # tokens whose notes (KV) exist
    generated: int = 0          # answer tokens produced so far
    blocks: int = 0             # KV blocks held right now
    status: str = "new"         # new, waiting, running, finished
    claimed: bool = False
    first_token_round: int | None = None
    finish_round: int | None = None
    preemptions: int = 0

    def __post_init__(self):
        if not self.prompt:
            self.prompt = tuple(f"{self.id}-{i}" for i in range(self.prompt_len))

    @property
    def total(self) -> int:
        """Tokens that must have notes before the next answer token can be made."""
        return self.prompt_len + self.generated


@dataclass
class Round:
    number: int
    batch: list = field(default_factory=list)      # (request id, tokens processed)
    tokens: int = 0
    emitted: list = field(default_factory=list)    # ids that produced an answer token
    preempted: list = field(default_factory=list)  # ids sent back this round
    marks: dict = field(default_factory=dict)      # id -> one character for the grid


class Scheduler:
    def __init__(self, seats=3, token_budget=64, kv_blocks=1000, block_size=4,
                 mode="continuous", chunked=True):
        self.seats, self.token_budget = seats, token_budget
        self.kv_blocks, self.block_size = kv_blocks, block_size
        self.mode, self.chunked = mode, chunked
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []      # in the order the requests got their seats
        self.group: list[Request] = []        # static mode only: the fixed group
        self.requests: dict[str, Request] = {}
        self.round_no = 0
        self.preemptions = 0
        self.prefix_queries = 0
        self.prefix_hits = 0
        self._cache: set = set()

    # ---- memory ----
    def blocks_for(self, tokens: int) -> int:
        return math.ceil(tokens / self.block_size)

    @property
    def blocks_used(self) -> int:
        return sum(r.blocks for r in self.requests.values() if r.status == "running" or r in self.group)

    def fits(self, req: Request, n: int) -> bool:
        """Is there room for req to hold notes for n more tokens?"""
        extra = self.blocks_for(req.computed + n) - req.blocks
        return self.blocks_used + extra <= self.kv_blocks

    def reserve(self, req: Request, n: int) -> None:
        req.blocks = self.blocks_for(req.computed + n)

    # ---- prefix cache ----
    def claim_prefix(self, req: Request) -> None:
        """Count the prefix lookup once, and skip reading the part of the prompt that is cached."""
        if req.claimed:
            return
        req.claimed = True
        self.prefix_queries += req.prompt_len
        hit = 0
        while (hit + 1) * self.block_size <= req.prompt_len - 1 and \
                tuple(req.prompt[:(hit + 1) * self.block_size]) in self._cache:
            hit += 1
        req.computed = hit * self.block_size
        self.prefix_hits += req.computed

    def _publish_prefix(self, req: Request) -> None:
        for i in range(min(req.computed, req.prompt_len) // self.block_size):
            self._cache.add(tuple(req.prompt[:(i + 1) * self.block_size]))

    # ---- queues ----
    def add(self, req: Request) -> None:
        req.status = "waiting"
        self.requests[req.id] = req
        self.waiting.append(req)

    def idle(self) -> bool:
        return not self.waiting and not any(r.status == "running" for r in self.requests.values())

    # ---- the two parts you write ----
    def admit_waiting(self, batch: list, budget: int) -> int:
        """Admit waiting requests, in arrival order, while a seat, budget and memory are left."""
        while self.waiting and len(self.running) < self.seats and budget > 0:
            req = self.waiting[0]
            self.claim_prefix(req)
            n = req.total - req.computed
            if n > budget and self.chunked:
                n = budget
            if not self.fits(req, n):
                break
            self.waiting.popleft()
            req.status = "running"
            self.running.append(req)
            self.reserve(req, n)
            batch.append((req, n))
            budget -= n
        return budget

    def preempt_last(self) -> Request:
        """Memory is full: send back the request that got its seat last."""
        victim = self.running.pop()
        victim.status = "waiting"
        victim.computed = 0
        victim.blocks = 0
        victim.preemptions += 1
        self.preemptions += 1
        self.waiting.appendleft(victim)
        return victim

    # ---- one round ----
    def _schedule_running(self, batch: list, budget: int, rnd: Round) -> int:
        for req in list(self.running):
            if req.status != "running":
                continue                                  # sent back earlier in this loop
            n = req.total - req.computed
            if self.chunked:
                n = min(n, budget)
            if n <= 0:
                continue
            while not self.fits(req, n):
                victim = self.preempt_last()
                rnd.preempted.append(victim.id)
                for r, k in [b for b in batch if b[0] is victim]:
                    batch.remove((r, k))
                    budget += k
                if victim is req:
                    n = 0
                    break
            if n > 0:
                self.reserve(req, n)
                batch.append((req, n))
                budget -= n
        return budget

    def _schedule_static(self, batch: list) -> None:
        if all(r.status == "finished" for r in self.group):
            self.group = []
            while self.waiting and len(self.group) < self.seats:
                req = self.waiting.popleft()
                req.status = "running"
                self.group.append(req)
        for req in self.group:
            if req.status == "running":
                n = req.total - req.computed
                self.reserve(req, n)
                batch.append((req, n))

    def step(self) -> Round:
        self.round_no += 1
        rnd = Round(self.round_no)
        batch: list = []
        if self.mode == "static":
            self._schedule_static(batch)
        else:
            budget = self._schedule_running(batch, self.token_budget, rnd)
            self.admit_waiting(batch, budget)
        for req, n in batch:
            req.computed += n
            rnd.tokens += n
            rnd.batch.append((req.id, n))
            self._publish_prefix(req)
            if req.computed >= req.total:                 # caught up: make one answer token
                req.generated += 1
                rnd.emitted.append(req.id)
                if req.first_token_round is None:
                    req.first_token_round = self.round_no
                if req.generated >= req.output_len:
                    req.status = "finished"
                    req.finish_round = self.round_no
                    req.blocks = 0
                    if req in self.running:
                        self.running.remove(req)
        for req in self.requests.values():
            if req.id in rnd.emitted:
                rnd.marks[req.id] = "#"
            elif req.id in rnd.preempted:
                rnd.marks[req.id] = "x"
            elif req.id in dict(rnd.batch):
                rnd.marks[req.id] = "p"
            elif req.status == "waiting":
                rnd.marks[req.id] = "w"
            elif req in self.group and req.status == "finished":
                rnd.marks[req.id] = "_"
            else:
                rnd.marks[req.id] = "."
        return rnd


def load_workload(data: dict) -> list[Request]:
    out = []
    for r in data["requests"]:
        pre = r.get("prefix_len", 0)
        prompt = tuple(f"{r.get('prefix', 'h')}{i}" for i in range(pre)) + \
            tuple(f"{r['id']}-{i}" for i in range(r["prompt_len"] - pre))
        out.append(Request(r["id"], r["prompt_len"], r["output_len"], r.get("arrival", 1), prompt))
    return out


def replay(requests: list[Request], **kw) -> tuple[Scheduler, list[Round]]:
    """Run every request to the end. Requests join the waiting line in the round they arrive."""
    s = Scheduler(**kw)
    pending = sorted(requests, key=lambda r: r.arrival)
    rounds: list[Round] = []
    while pending or not s.idle() or any(r.status != "finished" for r in s.group):
        # a request that arrives in round k is in the line when round k is built
        nxt = s.round_no + 1
        while pending and pending[0].arrival <= nxt:
            s.add(pending.pop(0))
        if s.idle() and not pending and not any(r.status != "finished" for r in s.group):
            break
        rounds.append(s.step())
        if s.round_no > 10000:
            raise RuntimeError("replay did not finish")
    return s, rounds
