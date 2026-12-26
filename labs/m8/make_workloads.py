#!/usr/bin/env python3
"""Write the two workloads of the comparison, the same way every time.

  chat              20 different short support questions: little shared start
  repeated-prefix   20 questions that all begin with the same long policy text

Each prompt carries a ticket code. The question asks the model to repeat the code first and
then keep writing, so one check ("is the code in the answer?") works on any engine and a fixed
answer length (max_tokens with ignore_eos) is the same on both. A seed fixes every word, and the
file's sha256 goes on the freeze sheet. Python standard library only.
"""
import argparse
import hashlib
import json
import os
import random

MAX_TOKENS = 48
SEED = 1
TOPICS = ["parcel", "refund", "invoice", "delivery slot", "damaged item", "address change", "password reset",
          "warranty", "return label", "payment retry", "missing item", "late delivery"]
FILLER = ("order customer package courier warehouse depot sorting route driver doorstep signature notice "
          "carton label scan status update window address phone email account invoice receipt coupon "
          "voucher payment card bank refund policy ticket agent queue priority").split()
POLICY_SENTENCES = [
    "Every request is answered in the order it arrives unless the customer marks it urgent.",
    "A refund is approved when the item is returned within the stated window and the label is scanned.",
    "A replacement is sent only after the courier confirms that the first parcel is lost or damaged.",
    "The agent never asks for a full card number and never reads one back to the customer.",
    "Delivery windows are shown in local time and can be changed once without a fee.",
    "A ticket stays open until the customer confirms the problem is solved or seven days have passed.",
]


def _code(rng, used):
    while True:
        c = "%s%s-%03d" % (rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ"), rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ"),
                           rng.randrange(100, 1000))
        if c not in used:
            used.add(c)
            return c


def _policy(rng, words):
    out = []
    while len(out) < words:
        s = rng.choice(POLICY_SENTENCES).split()
        out += s
    return " ".join(out[:words])


def build(kind, seed=SEED, n=20, input_words=60, policy_words=400, warmup=False):
    """Return a list of {id, prompt, expect, max_tokens}. Same arguments, same list."""
    rng = random.Random(f"{kind}-{seed}-{'w' if warmup else 'm'}")
    policy = _policy(random.Random(f"policy-{seed}"), policy_words) if kind == "repeated-prefix" else ""
    used, items = set(), []
    for i in range(1, n + 1):
        code = _code(rng, used)
        topic = rng.choice(TOPICS)
        pad = " ".join(rng.choice(FILLER) for _ in range(max(0, input_words - 22)))
        ask = (f"Customer question about a {topic}, reference {pad}. The ticket code is {code}. "
               f"Repeat the ticket code first, then keep describing the delivery steps.")
        prompt = f"{policy} {ask}".strip() if policy else ask
        items.append({"id": f"{'warmup' if warmup else kind}-{i}", "prompt": prompt, "expect": code,
                      "max_tokens": MAX_TOKENS})
    if not warmup:
        for k, it in enumerate(items, 1):
            it["id"] = f"{kind}-{k}"
    return items


def sha256_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_all(out_dir, seed=SEED, n=20, warmup_n=3):
    """Write <kind>.jsonl and <kind>.warmup.jsonl for both workloads. Returns {kind: path}."""
    os.makedirs(out_dir, exist_ok=True)
    paths = {}
    for kind in ("chat", "repeated-prefix"):
        for warm in (False, True):
            name = f"{kind}.warmup.jsonl" if warm else f"{kind}.jsonl"
            path = os.path.join(out_dir, name)
            items = build(kind, seed=seed, n=warmup_n if warm else n, warmup=warm)
            with open(path, "w") as f:
                for it in items:
                    f.write(json.dumps(it) + "\n")
            if not warm:
                paths[kind] = path
    return paths


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="m8/out/workloads")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--input-words", type=int, help="write an extra chat-long workload with longer questions")
    a = ap.parse_args()
    paths = write_all(a.out, a.seed)
    if a.input_words:
        path = os.path.join(a.out, "chat-long.jsonl")
        with open(path, "w") as f:
            for it in build("chat", seed=a.seed, input_words=a.input_words):
                f.write(json.dumps(dict(it, id=it["id"].replace("chat", "chat-long"))) + "\n")
        with open(os.path.join(a.out, "chat-long.warmup.jsonl"), "w") as f:
            for it in build("chat", seed=a.seed, n=3, input_words=a.input_words, warmup=True):
                f.write(json.dumps(it) + "\n")
        paths["chat-long"] = path
    for kind, path in paths.items():
        n = sum(1 for _ in open(path))
        words = [len(json.loads(l)["prompt"].split()) for l in open(path)]
        print(f"{kind:<16} {n} prompts, {sum(words) // n} words each, sha256 {sha256_file(path)[:16]}...")
    print(f"written to {a.out}")


if __name__ == "__main__":
    main()
