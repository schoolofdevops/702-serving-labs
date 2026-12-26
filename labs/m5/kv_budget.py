"""A small calculator for the memory the KV cache needs, and for how many blocks a pool holds.

  uv run python m5/kv_budget.py per-token --layers 24 --kv-heads 2 --head-dim 64 --bytes-per-number 2
  uv run python m5/kv_budget.py budget --layers 24 --kv-heads 2 --head-dim 64 --bytes-per-number 2 \\
      --context 4096 --concurrency 8 --block-size 16 --out m5/out/kv-budget.json
  uv run python m5/kv_budget.py pool --blocks 256 --block-size 4 --context 512
  uv run python m5/kv_budget.py pool --gpu-gib 24 --fraction 0.9 --weights-gib 2 --overhead-gib 3 \\
      --bytes-per-token 12288 --block-size 16 --context 4096

The pool estimate with --gpu-gib is an upper bound: the engine measures what its first pass needs
and keeps that too, so the number it reports is lower. Read the real figure from the server.
"""
import argparse
import json
import math
from pathlib import Path

GIB = 1024 ** 3
MIB = 1024 ** 2


def bytes_per_token(layers: int, kv_heads: int, head_dim: int, bytes_per_number: int) -> int:
    """A key and a value (2) for every layer, each kv head, each of the head's numbers."""
    return 2 * layers * kv_heads * head_dim * bytes_per_number


def budget(bytes_per_token: int, context: int, concurrency: int, block_size: int) -> dict:
    blocks_per_request = math.ceil(context / block_size)
    return {
        "bytes_per_token": bytes_per_token,
        "context": context,
        "concurrency": concurrency,
        "block_size": block_size,
        "bytes_per_request": bytes_per_token * context,
        "blocks_per_request": blocks_per_request,
        "blocks_total": blocks_per_request * concurrency,
        "bytes_total_in_blocks": blocks_per_request * concurrency * block_size * bytes_per_token,
    }


def requests_that_fit(blocks: int, block_size: int, context: int) -> int:
    return blocks // math.ceil(context / block_size)


def blocks_upper_bound(gpu_gib: float, fraction: float, weights_gib: float, overhead_gib: float,
                       bytes_per_token: int, block_size: int) -> int:
    room = gpu_gib * fraction - weights_gib - overhead_gib
    return max(0, int(room * GIB // (bytes_per_token * block_size)))


def mib(n: int) -> str:
    return f"{n / MIB:,.1f} MiB"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    model_args = argparse.ArgumentParser(add_help=False)
    model_args.add_argument("--layers", type=int, required=True)
    model_args.add_argument("--kv-heads", type=int, required=True)
    model_args.add_argument("--head-dim", type=int, required=True)
    model_args.add_argument("--bytes-per-number", type=int, required=True)
    sub.add_parser("per-token", parents=[model_args])
    b = sub.add_parser("budget", parents=[model_args])
    b.add_argument("--context", type=int, required=True)
    b.add_argument("--concurrency", type=int, required=True)
    b.add_argument("--block-size", type=int, required=True)
    b.add_argument("--out")
    q = sub.add_parser("pool")
    q.add_argument("--blocks", type=int)
    q.add_argument("--gpu-gib", type=float)
    q.add_argument("--fraction", type=float)
    q.add_argument("--weights-gib", type=float)
    q.add_argument("--overhead-gib", type=float, default=0.0)
    q.add_argument("--bytes-per-token", type=int)
    q.add_argument("--block-size", type=int, required=True)
    q.add_argument("--context", type=int, required=True)
    a = p.parse_args(argv)

    if a.cmd in ("per-token", "budget"):
        t = bytes_per_token(a.layers, a.kv_heads, a.head_dim, a.bytes_per_number)
        print(f"bytes per token = 2 x {a.layers} layers x ({a.kv_heads} kv heads x {a.head_dim} head dim) "
              f"x {a.bytes_per_number} bytes = {t:,}")
    if a.cmd == "budget":
        r = budget(t, a.context, a.concurrency, a.block_size)
        print(f"one request of {a.context:,} tokens: {r['bytes_per_request']:,} bytes ({mib(r['bytes_per_request'])}) "
              f"in {r['blocks_per_request']:,} blocks of {a.block_size}")
        print(f"{a.concurrency} requests at once: {r['blocks_total']:,} blocks, "
              f"{r['bytes_total_in_blocks']:,} bytes ({mib(r['bytes_total_in_blocks'])})")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(r, indent=2) + "\n")
            print(f"written to {a.out}")
    if a.cmd == "pool":
        if a.blocks is not None:
            blocks, how = a.blocks, "given"
        else:
            need = ("gpu_gib", "fraction", "weights_gib", "bytes_per_token")
            if any(getattr(a, n) is None for n in need):
                p.error("pool needs --blocks, or --gpu-gib --fraction --weights-gib --bytes-per-token")
            blocks = blocks_upper_bound(a.gpu_gib, a.fraction, a.weights_gib, a.overhead_gib,
                                        a.bytes_per_token, a.block_size)
            how = "upper bound from memory"
        fit = requests_that_fit(blocks, a.block_size, a.context)
        print(f"pool: {blocks:,} blocks ({how}) of {a.block_size} = {blocks * a.block_size:,} tokens")
        print(f"room for {fit} requests of {a.context:,} tokens at once "
              f"({math.ceil(a.context / a.block_size):,} blocks each)")


if __name__ == "__main__":
    main()
