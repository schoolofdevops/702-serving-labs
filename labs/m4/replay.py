"""Replay a workload through the toy scheduler and print who waited and when.

  uv run python m4/replay.py --mode static
  uv run python m4/replay.py --mode continuous
"""
import argparse
import json
import sys
from pathlib import Path

from toy_scheduler import Scheduler, load_workload, replay

HERE = Path(__file__).resolve().parent
ROUND_BASE_MS = 10   # made-up cost model: a round costs a fixed part plus one unit per token
PER_TOKEN_MS = 1


def round_times(rounds):
    """End time of each round in made-up milliseconds."""
    t, out = 0, []
    for r in rounds:
        t += ROUND_BASE_MS + PER_TOKEN_MS * r.tokens
        out.append(t)
    return out


def summarise(s, rounds, requests):
    ends = round_times(rounds)
    seat_rounds = s.seats * len(rounds)
    work = sum(len(r.emitted) for r in rounds)
    rows = []
    for req in requests:
        gaps = []
        prev = None
        for r, end in zip(rounds, ends):
            if req.id in r.emitted:
                if prev is not None:
                    gaps.append(end - prev)
                prev = end
        rows.append({
            "id": req.id, "arrival": req.arrival,
            "first_token_round": req.first_token_round, "finish_round": req.finish_round,
            "waited_rounds": req.first_token_round - req.arrival,
            "preemptions": req.preemptions, "longest_gap_ms": max(gaps) if gaps else 0,
        })
    return {"mode": s.mode, "rounds": len(rounds), "seat_use": round(work / seat_rounds, 3),
            "tokens_made": work, "seat_rounds": seat_rounds, "preemptions": s.preemptions,
            "requests": rows}


def grid(rounds, requests):
    n = len(rounds)
    lines = ["round  " + " ".join(f"{i + 1:>2}" for i in range(n))]
    for req in requests:
        cells = [r.marks.get(req.id, ".") for r in rounds]
        lines.append(f"{req.id:<6} " + " ".join(f"{c:>2}" for c in cells))
    return "\n".join(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", default=str(HERE / "workload.json"))
    ap.add_argument("--mode", choices=["static", "continuous"], default="continuous")
    ap.add_argument("--seats", type=int, default=3)
    ap.add_argument("--budget", type=int, default=64, help="token budget of one round")
    ap.add_argument("--kv-blocks", type=int, default=1000)
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--no-chunked", action="store_true", help="read a long prompt in one pass")
    ap.add_argument("--show-workload", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    data = json.load(open(a.workload))
    reqs = load_workload(data)
    if a.show_workload:
        print(f"{'id':<4} {'arrives':>8} {'prompt':>7} {'answer':>7}")
        for r in reqs:
            print(f"{r.id:<4} {r.arrival:>8} {r.prompt_len:>7} {r.output_len:>7}")
        return 0
    s, rounds = replay(reqs, seats=a.seats, token_budget=a.budget, kv_blocks=a.kv_blocks,
                       block_size=a.block_size, mode=a.mode, chunked=not a.no_chunked)
    sm = summarise(s, rounds, reqs)
    if a.json:
        print(json.dumps(sm))
        return 0
    print(f"mode {a.mode}   seats {a.seats}   token budget {a.budget}   kv blocks {a.kv_blocks}")
    print("# made a token   p read part of the prompt   w waiting   _ seat held, idle   x sent back")
    print(grid(rounds, reqs))
    print()
    print(f"{'id':<4} {'first token':>11} {'finished':>9} {'waited':>7} {'sent back':>9} {'longest gap':>12}")
    for r in sm["requests"]:
        print(f"{r['id']:<4} {r['first_token_round']:>11} {r['finish_round']:>9} {r['waited_rounds']:>7} "
              f"{r['preemptions']:>9} {r['longest_gap_ms']:>9} ms")
    print()
    print(f"{sm['rounds']} rounds; seat use {sm['seat_use'] * 100:.0f}% "
          f"({sm['tokens_made']} of {sm['seat_rounds']} seat-rounds made a token); sent back {sm['preemptions']} times")
    return 0


if __name__ == "__main__":
    sys.exit(main())
