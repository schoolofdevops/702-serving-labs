#!/usr/bin/env python3
"""Write the freeze sheet before the run, and check later that a second setup matches it.

The sheet records what a second engineer needs to run the same comparison again:
  the model and its revision, the image of each engine (by digest), the flags of each engine,
  the sampling settings and the hash of each workload.
A value that is not pinned yet is written as it is (TBD-after-S0) and marked pinned: false.
It is never filled in with a guess. Python standard library only.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE_PIN = {"vllm": ("VLLM_IMAGE", "VLLM_IMAGE_DIGEST", "VLLM_VERSION"),
              "sglang": ("SGLANG_IMAGE", "SGLANG_IMAGE_DIGEST", "SGLANG_VERSION")}


def read_pins(path):
    pins = {}
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            pins[k] = v
    return pins


def _pin(pins, key):
    v = pins.get(key, "TBD-after-S0")
    return {"value": v, "pinned": not v.startswith("TBD")}


def read_flags(path):
    if not os.path.exists(path):
        return []
    return [l.strip() for l in open(path) if l.strip() and not l.strip().startswith("#")]


def _sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def build_sheet(pins_path, flags_dir, workloads_dir, engines, track="small"):
    pins = read_pins(pins_path)
    prefix = "SMALL_MODEL" if track == "small" else "REAL_MODEL"
    sheet = {"track": track,
             "model": {"name": _pin(pins, prefix), "revision": _pin(pins, prefix + "_REVISION")},
             "images": {}, "flags": {}, "flags_sha256": {}, "engines": list(engines)}
    for e in engines:
        if e in ENGINE_PIN:
            img, dig, ver = ENGINE_PIN[e]
            sheet["images"][e] = {"image": pins.get(img, "TBD-after-S0"), "version": pins.get(ver, "TBD-after-S0"),
                                  "digest": _pin(pins, dig)}
        else:
            sheet["images"][e] = {"image": "none (stand-in engine)", "version": "none", "digest": {"value": "none", "pinned": True}}
        sheet["flags"][e] = read_flags(os.path.join(flags_dir, f"{e}.flags"))
        sheet["flags_sha256"][e] = hashlib.sha256("\n".join(sheet["flags"][e]).encode()).hexdigest()
    sheet["sampling"] = {"temperature": 0, "seed": 0, "ignore_eos": True, "max_tokens": 48,
                         "prefix_cache": "on in both engines, cleared before each measured run",
                         "stream": True}
    sheet["workloads"] = {}
    for f in sorted(os.listdir(workloads_dir)) if os.path.isdir(workloads_dir) else []:
        if f.endswith(".jsonl") and not f.endswith(".warmup.jsonl"):
            p = os.path.join(workloads_dir, f)
            sheet["workloads"][f[:-6]] = {"sha256": _sha(p), "prompts": sum(1 for _ in open(p))}
    sheet["load_client"] = {"name": "m8/paired_run.py", "sha256": _sha(os.path.join(HERE, "paired_run.py")),
                            "pinned_real_track_client": "AIPerf " + pins.get("AIPERF_VERSION", "TBD-after-S0")}
    return sheet


def write_sheet(sheet, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(sheet, f, indent=2)
        f.write("\n")


def verify_sheet(path, pins_path, flags_dir, workloads_dir):
    """Rebuild the sheet from the files on this machine and name every difference."""
    old = json.load(open(path))
    new = build_sheet(pins_path, flags_dir, workloads_dir, old["engines"], old.get("track", "small"))
    problems = []
    for sec in ("model", "images", "sampling"):
        if old[sec] != new[sec]:
            problems.append(f"{sec} differ from the sheet")
    for e in old["engines"]:
        if old["flags"][e] != new["flags"][e]:
            problems.append(f"{e}: flags differ from the sheet")
    for name, w in old["workloads"].items():
        if name not in new["workloads"]:
            problems.append(f"workload {name} is missing")
        elif new["workloads"][name]["sha256"] != w["sha256"]:
            problems.append(f"workload {name}: hash differs from the sheet")
    if old["load_client"]["sha256"] != new["load_client"]["sha256"]:
        problems.append("the load client (m8/paired_run.py) differs from the sheet")
    return problems


def describe(sheet, path):
    def pv(p):
        return p["value"] if p["pinned"] else "not pinned yet"
    print(f"freeze sheet written to {path}")
    print(f"  track            {sheet['track']}")
    print(f"  model            {pv(sheet['model']['name'])}")
    print(f"  model revision   {pv(sheet['model']['revision'])}")
    for e, i in sheet["images"].items():
        print(f"  image {e:<8}   {i['image']}  digest {pv(i['digest'])}")
    for e, fl in sheet["flags"].items():
        print(f"  flags {e:<8}   {' '.join(fl)}")
    s = sheet["sampling"]
    print(f"  sampling         temperature {s['temperature']}, seed {s['seed']}, ignore_eos {str(s['ignore_eos']).lower()}, "
          f"max_tokens {s['max_tokens']}")
    for n, w in sheet["workloads"].items():
        print(f"  workload {n:<16} {w['prompts']} prompts, sha256 {w['sha256'][:16]}...")
    print(f"  load client      {sheet['load_client']['name']}, sha256 {sheet['load_client']['sha256'][:16]}...")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("action", choices=["write", "verify"])
    ap.add_argument("--engines", nargs="+", default=["vllm", "sglang"])
    ap.add_argument("--track", choices=["small", "real"], default="small")
    ap.add_argument("--sheet", default="m8/out/freeze-sheet.json")
    ap.add_argument("--pins", default=os.path.join(HERE, "..", "pins.env"))
    ap.add_argument("--flags-dir", default=os.path.join(HERE, "flags"))
    ap.add_argument("--workloads-dir", default="m8/out/workloads")
    a = ap.parse_args()
    if a.action == "write":
        s = build_sheet(a.pins, a.flags_dir, a.workloads_dir, a.engines, a.track)
        write_sheet(s, a.sheet)
        describe(s, a.sheet)
        return
    problems = verify_sheet(a.sheet, a.pins, a.flags_dir, a.workloads_dir)
    if problems:
        print("the setup does not match the freeze sheet:")
        for p in problems:
            print(f"  - {p}")
        sys.exit(1)
    print(f"the setup matches {a.sheet}: model, images, flags, sampling, workload hashes and load client")


if __name__ == "__main__":
    main()
