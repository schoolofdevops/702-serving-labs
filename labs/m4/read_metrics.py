"""Print the five numbers that explain the scheduler, from the engine's metrics page.

  uv run python m4/read_metrics.py
"""
import argparse
import os
import sys

from metrics_page import fetch, snapshot


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default=f"http://127.0.0.1:{os.environ.get('PORT', '8000')}")
    a = ap.parse_args(argv)
    s = snapshot(fetch(a.url))
    print(f"requests running    {s['running']:.0f}")
    print(f"requests waiting    {s['waiting']:.0f}")
    print(f"KV cache use        {s['kv_use'] * 100:.0f} %")
    print(f"preemptions         {s['preemptions']:.0f}   (a running total since start)")
    print(f"prefix hit rate     {s['hit_rate'] * 100:.0f} %   ({s['prefix_hits']:.0f} hit tokens of {s['prefix_queries']:.0f} queried)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
