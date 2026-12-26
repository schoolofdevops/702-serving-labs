"""A toy radix cache for the module 6 lab. It is NOT SGLang: it keeps token sequences, not KV tensors.
It follows the rules of SGLang's radix_cache.py at the pinned tag:
  - a node holds a whole run of tokens; children are keyed by the first token of their run;
  - a lookup that matches only part of a node splits it in two;
  - eviction takes only leaves, least recently used first, never a node a running request holds;
    once a leaf goes, its parent may become a leaf;
  - the root is never evicted.
Recency is a counter, not a clock, so runs are repeatable."""


class Node:
    def __init__(self, key=None, parent=None):
        self.key = list(key or [])
        self.parent = parent
        self.children = {}
        self.last_access = 0
        self.lock = 0


class RadixCache:
    def __init__(self, capacity=None):
        self.capacity = capacity
        self.root = Node()
        self.size = 0
        self._clock = 0

    # -- helpers
    def _tick(self):
        self._clock += 1
        return self._clock

    def nodes(self):
        stack = list(self.root.children.values())
        while stack:
            n = stack.pop()
            yield n
            stack.extend(n.children.values())

    def _split(self, child, at):
        """Cut `child` after `at` tokens. The shared run becomes a node of its own above it."""
        top = Node(child.key[:at], child.parent)
        top.last_access = child.last_access
        top.lock = child.lock
        child.parent.children[top.key[0]] = top
        child.key = child.key[at:]
        child.parent = top
        top.children[child.key[0]] = child
        return top

    # -- the three operations a request needs
    def match(self, tokens, max_len=None):
        """Walk down from the root as far as `tokens` agree. Returns (matched length, last node)."""
        if max_len is not None:
            tokens = tokens[:max_len]
        now = self._tick()
        node, matched = self.root, 0
        while matched < len(tokens) and tokens[matched] in node.children:
            child = node.children[tokens[matched]]
            child.last_access = now
            k = 0
            while k < len(child.key) and matched + k < len(tokens) and child.key[k] == tokens[matched + k]:
                k += 1
            if k < len(child.key):
                child = self._split(child, k)
            matched += k
            node = child
            if k < len(node.key):
                break
        return matched, node

    def insert(self, tokens):
        """Store the whole sequence. Returns how many tokens were new."""
        matched, node = self.match(tokens)
        new = len(tokens) - matched
        if new <= 0:
            return 0
        if self.capacity is not None and self.size + new > self.capacity:
            protect = node  # the branch we are about to grow must survive
            self.lock(protect)
            self.evict(self.size + new - self.capacity)
            self.unlock(protect)
        leaf = Node(tokens[matched:], node)
        leaf.last_access = self._tick()
        node.children[leaf.key[0]] = leaf
        self.size += new
        return new

    def lock(self, node):
        while node is not None and node is not self.root:
            node.lock += 1
            node = node.parent

    def unlock(self, node):
        while node is not None and node is not self.root:
            node.lock -= 1
            node = node.parent

    def evict(self, n_tokens):
        """Free at least `n_tokens`, leaves only, least recently used first. Returns tokens freed."""
        freed = 0
        while freed < n_tokens:
            leaves = [n for n in self.nodes() if not n.children and n.lock == 0]
            if not leaves:
                break
            victim = min(leaves, key=lambda n: n.last_access)
            del victim.parent.children[victim.key[0]]
            freed += len(victim.key)
            self.size -= len(victim.key)
        return freed

    def flush(self):
        self.root = Node()
        self.size = 0

    def render(self, width=6):
        """The tree as text: every node is one card, with its run length and its first tokens."""
        lines = ["(root)"]

        def walk(node, prefix):
            kids = sorted(node.children.values(), key=lambda n: n.last_access)
            for i, k in enumerate(kids):
                last = i == len(kids) - 1
                words = " ".join(k.key[:width]) + (" ..." if len(k.key) > width else "")
                lock = "  (locked)" if k.lock else ""
                lines.append(f"{prefix}{'└─' if last else '├─'} [{len(k.key)} {'token' if len(k.key) == 1 else 'tokens'}] {words}{lock}")
                walk(k, prefix + ("   " if last else "│  "))

        walk(self.root, "")
        return "\n".join(lines)
