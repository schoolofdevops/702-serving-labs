#!/usr/bin/env python3
"""Unattended runner for the GPU-route blocks of the lab pages (see README.md).

  ./run.sh [m2 m3 ...]        run the modules (default: all, in order)
  ./run.sh --check            verify the plan against the pages and the pins; start nothing
  ./run.sh --sync             refresh blocks.tsv line numbers and extracted/*.json from the pages (run on the laptop)
  ./run.sh prefetch           docker pull the pinned images (run once, before the timed pass)

Environment (all optional):
  GPU_RUN_DRY=mock            laptop rehearsal: engine starts are swapped for the page's own laptop route
  FORCE=1                     run blocks again even when their .rc says OK
  GPU_RUN_TIERS=core,opt      which tiers to run (default both; core,opt = core sections and optional sections)
  GPU_RUN_TIMEOUT=900         default per-block timeout in seconds (blocks.tsv can override per row)
  GPU_RUN_HEALTH_TIMEOUT=1500 seconds to wait for /health after an engine start
  GPU_RUN_SNAPSHOT=1          read extracted/*.json even when the pages are present (what the GPU host does: it has no site/ or video/)
  GPU_RUN_OUT=out/gpu-run     result folder (relative to labs/)
  GPU_RUN_PASS_ENV="HF_HOME HF_TOKEN ..."   names of environment variables handed to blocks (everything else is scrubbed)

Python standard library only. Never uses pkill/killall: it stops only what it started, by PID (its own process
group) or by the container id it saw appear after its own `docker run`.
"""
import glob
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABS = HERE.parents[1]
REPO = LABS.parent
sys.path.insert(0, str(HERE))
import extract  # noqa: E402

DRY = os.environ.get("GPU_RUN_DRY", "") == "mock"
FORCE = os.environ.get("FORCE", "") == "1"
TIERS = set(os.environ.get("GPU_RUN_TIERS", "core,opt").replace(" ", "").split(","))
DEFAULT_TIMEOUT = int(os.environ.get("GPU_RUN_TIMEOUT", "900"))
HEALTH_TIMEOUT = int(os.environ.get("GPU_RUN_HEALTH_TIMEOUT", "1500"))
OUT = Path(os.environ.get("GPU_RUN_OUT") or ("out/gpu-run-dry" if DRY else "out/gpu-run"))
if not OUT.is_absolute():
    OUT = LABS / OUT
PASS_ENV = os.environ.get("GPU_RUN_PASS_ENV", "HF_HOME HF_TOKEN HUGGING_FACE_HUB_TOKEN UV_CACHE_DIR UV_PROJECT_ENVIRONMENT").split()
HEAD_LINES = 80
BG_LEAD = 1.5       # seconds a background block runs alone before the next block starts beside it
READY_RE = re.compile(r"(startup complete|Uvicorn running|ready to roll|fired up|listening on|on http://)", re.I)
PORT = 8000

# pins every module needs before its first engine start (README lists the same)
ENGINE_PINS = ["SMALL_MODEL", "SMALL_MODEL_REVISION"]
MODULE_PINS = {
    "m1": ["VLLM_IMAGE"] + ENGINE_PINS,
    "m2": ["VLLM_IMAGE"] + ENGINE_PINS + ["REASONING_PARSER"],
    "m3": ["VLLM_IMAGE"] + ENGINE_PINS,
    "m4": ["VLLM_IMAGE"] + ENGINE_PINS,
    "m5": ["VLLM_IMAGE"] + ENGINE_PINS,
    "m6": ["SGLANG_IMAGE"] + ENGINE_PINS,
    "m7": ["VLLM_IMAGE", "SGLANG_IMAGE"] + ENGINE_PINS + ["REASONING_PARSER", "TOOL_CALL_PARSER_VLLM",
                                                           "REASONING_PARSER_SGLANG", "TOOL_CALL_PARSER_SGLANG"],
    "m8": ["VLLM_IMAGE", "VLLM_IMAGE_DIGEST", "SGLANG_IMAGE", "SGLANG_IMAGE_DIGEST"] + ENGINE_PINS,
}
MODULES = list(MODULE_PINS)
COLS = ["module", "block_id", "lab_line", "purpose", "needs_engine", "model", "role", "mode", "marker", "ok_rc",
        "timeout", "dry", "rewrite", "tier", "delay"]

_log_fh = None


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    if _log_fh:
        _log_fh.write(line + "\n")
        _log_fh.flush()


# ---------------------------------------------------------------- the plan

def read_tsv():
    path = HERE / "blocks.tsv"
    rows, expect, header = [], {}, None
    for n, raw in enumerate(path.read_text().splitlines(), 1):
        if raw.startswith("#expect"):
            for kv in raw.split("\t")[1:]:
                k, v = kv.split("=")
                expect[k] = int(v)
            continue
        if not raw.strip() or raw.startswith("#"):
            continue
        cells = raw.split("\t")
        if header is None:
            header = cells
            if header != COLS:
                sys.exit(f"blocks.tsv: header is {header}, expected {COLS}")
            continue
        cells += [""] * (len(COLS) - len(cells))
        r = dict(zip(COLS, cells))
        r["_n"] = n
        rows.append(r)
    return rows, expect


def prose_cmds(m, page):
    """For rows whose id is NAME=prose:<needle>: the command in backticks on the page line that holds <needle>.
    Used where the page gives a GPU command in a sentence and no GPU route marker line follows it."""
    rows, _ = read_tsv()
    found = {}
    lines = Path(page).read_text().splitlines()
    for r in rows:
        s = split_id(r["block_id"])
        if r["module"] != m or s[0] != "prose":
            continue
        for i, line in enumerate(lines, 1):
            spans = [x for x in re.findall(r"`([^`]+)`", line) if s[2] in x and re.match(r"(uv run|\./|curl|docker|python)", x)]
            if spans:
                found[s[2]] = {"line": i, "cmd": spans[-1]}
                break
    return found


def page_of(m):
    hits = sorted(glob.glob(str(REPO / "site" / "docs" / f"{m}-*" / "lab.md")))
    return hits[0] if hits else None


def load_module(m):
    """The page extraction: live when the page and video/pipeline exist, else the committed snapshot."""
    page = page_of(m)
    snap = HERE / "extracted" / f"{m}.json"
    if page and (REPO / "video" / "pipeline" / "lab.py").exists() and not os.environ.get("GPU_RUN_SNAPSHOT"):
        res = extract.extract(page)
        res["inline"] = {i + 1: extract.inline(page, mk["marker_line"]) for i, mk in enumerate(res["markers"])
                         if _has_inline(page, mk["marker_line"])}
        res["prose"] = prose_cmds(m, page)
        res["source"] = "page"
        return res
    if snap.exists():
        res = json.loads(snap.read_text())
        res["inline"] = {int(k): v for k, v in res["inline"].items()}
        res.setdefault("prose", {})
        res["source"] = "snapshot (no site/ and video/ here: pages not re-read)"
        return res
    sys.exit(f"{m}: neither the page nor extracted/{m}.json exists; run ./run.sh --sync on the laptop")


def _has_inline(page, line):
    try:
        extract.inline(page, line)
        return True
    except SystemExit:
        return False


def split_id(block_id):
    """('page', id) | ('inline', name, ordinal) | ('edit', name) | ('stop',)"""
    if block_id == "stop":
        return ("stop",)
    if block_id.startswith("edit:"):
        return ("edit", block_id[5:])
    m = re.fullmatch(r"(.+)=inline@(\d+)", block_id)
    if m:
        return ("inline", m.group(1), int(m.group(2)))
    m = re.fullmatch(r"(.+)=prose:(.+)", block_id)
    if m:
        return ("prose", m.group(1), m.group(2))
    return ("page", block_id)


def file_base(block_id):
    s = split_id(block_id)
    return {"page": lambda: s[1], "inline": lambda: s[1], "prose": lambda: s[1], "edit": lambda: "edit-" + s[1],
            "stop": lambda: "stop"}[s[0]]()


def check_plan(m, rows, expect, res):
    """Fail loudly when the page and the plan disagree. Returns a list of problems."""
    bad = []
    n = len(res["markers"])
    if m not in expect:
        bad.append(f"{m}: no #expect count in blocks.tsv")
    elif n != expect[m]:
        bad.append(f"{m}: the page has {n} GPU route marker lines, blocks.tsv expects {expect[m]}. "
                   f"Read the page, update blocks.tsv, then ./run.sh --sync")
    claimed = set()
    for r in rows:
        for x in filter(None, r["marker"].split(",")):
            claimed.add(int(x))
    if claimed != set(range(1, n + 1)):
        bad.append(f"{m}: markers claimed by blocks.tsv {sorted(claimed)} differ from the page's 1..{n}")
    for r in rows:
        s = split_id(r["block_id"])
        if s[0] == "page" and s[1] not in res["blocks"]:
            bad.append(f"{m}: block {s[1]} (blocks.tsv line {r['_n']}) is not on the page")
        if s[0] == "inline" and s[2] not in res["inline"]:
            bad.append(f"{m}: no command in backticks above marker {s[2]} (blocks.tsv line {r['_n']})")
        if s[0] == "prose" and s[2] not in res.get("prose", {}):
            bad.append(f"{m}: no page line with a command in backticks that contains '{s[2]}' (blocks.tsv line {r['_n']})")
        if r["dry"] not in ("", "-") and r["dry"] not in res["blocks"]:
            bad.append(f"{m}: dry block {r['dry']} (blocks.tsv line {r['_n']}) is not on the page")
    return bad


def sync():
    rows, expect = read_tsv()
    (HERE / "extracted").mkdir(exist_ok=True)
    lines_by_mod = {}
    for m in MODULES:
        if not page_of(m):
            sys.exit(f"--sync needs site/docs/{m}-*/lab.md")
        res = extract.extract(page_of(m))
        res["inline"] = {i + 1: extract.inline(page_of(m), mk["marker_line"]) for i, mk in enumerate(res["markers"])
                         if _has_inline(page_of(m), mk["marker_line"])}
        res["prose"] = prose_cmds(m, page_of(m))
        mrows = [r for r in rows if r["module"] == m]
        bad = check_plan(m, mrows, expect, res)
        if bad:
            sys.exit("\n".join(bad))
        snap = {"blocks": res["blocks"], "order": res["order"], "markers": res["markers"], "files": res["files"],
                "inline": {str(k): v for k, v in res["inline"].items()}, "prose": res["prose"]}
        (HERE / "extracted" / f"{m}.json").write_text(json.dumps(snap, indent=1, ensure_ascii=False) + "\n")
        lines_by_mod[m] = res
    out = []
    for raw in (HERE / "blocks.tsv").read_text().splitlines():
        cells = raw.split("\t")
        if raw.startswith("#") or not raw.strip() or cells == COLS:
            out.append(raw)
            continue
        cells += [""] * (len(COLS) - len(cells))
        r = dict(zip(COLS, cells))
        res = lines_by_mod[r["module"]]
        s = split_id(r["block_id"])
        ln = {"page": lambda: res["blocks"][s[1]]["line"], "inline": lambda: res["markers"][s[2] - 1]["marker_line"],
              "prose": lambda: res["prose"][s[2]]["line"],
              "edit": lambda: 0, "stop": lambda: 0}[s[0]]()
        r["lab_line"] = str(ln)
        out.append("\t".join(r[c] for c in COLS))
    (HERE / "blocks.tsv").write_text("\n".join(out) + "\n")
    print(f"synced {len(rows)} rows and {len(MODULES)} snapshots")


# ---------------------------------------------------------------- pins, tools

def read_pins():
    pins = {}
    for line in (LABS / "pins.env").read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            pins[k.strip()] = v.strip().strip('"').strip("'")
    return pins


def missing_pins(names, pins):
    return [n for n in names if not pins.get(n) or pins[n].startswith("TBD")]


def missing_flags():
    bad = []
    for e in ("vllm", "sglang"):
        f = LABS / "m8" / "flags" / f"{e}.flags"
        for ln, raw in enumerate(f.read_text().splitlines(), 1):
            if "TBD" in raw and not raw.strip().startswith("#"):
                bad.append(f"m8/flags/{e}.flags:{ln}: {raw.strip()}")
    return bad


def module_missing(m, pins):
    miss = missing_pins(MODULE_PINS[m], pins)
    if m == "m8":
        miss += missing_flags()
    return miss


def preflight():
    need = ["uv", "curl", "jq", "python3", "bash"]
    if not DRY:
        need += ["docker", "nvidia-smi"]
    bad = [t for t in need if not shutil.which(t)]
    notes = []
    if not DRY and not bad:
        for cmd in (["docker", "info", "--format", "{{.ServerVersion}}"], ["nvidia-smi", "-L"]):
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            notes.append(f"$ {' '.join(cmd)} -> rc {p.returncode}: {(p.stdout or p.stderr).strip().splitlines()[:2]}")
            if p.returncode:
                bad.append(" ".join(cmd))
        p = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True, timeout=60)
        if "nvidia" not in p.stdout:
            notes.append("warning: docker reports no 'nvidia' runtime (--gpus all may still work with CDI)")
    return bad, notes


# ---------------------------------------------------------------- process helpers

def block_env():
    env = {"HOME": os.environ.get("HOME", "/root"), "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
           "TERM": "dumb", "LANG": "C.UTF-8"}
    for k in PASS_ENV:
        if k in os.environ:
            env[k] = os.environ[k]
    if DRY and (LABS / "m5" / "solution" / "block_allocator.py").exists():
        env["M5_ALLOCATOR_FILE"] = "m5/solution/block_allocator.py"     # the toy server needs a finished allocator
    if PORT != 8000:
        env["PORT"] = str(PORT)
        env["SERVING_LAB_PORT"] = str(PORT)
        env["M6_BASE_URL"] = f"http://127.0.0.1:{PORT}"
    return env


def kill_group(p, grace=15):
    """Stop a process this runner started, together with the children in its own session. By PID, never by name."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            return
        try:
            p.wait(timeout=wait)
            return
        except subprocess.TimeoutExpired:
            continue


def port_in_use(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def health_ok(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def docker_ids():
    if (DRY and not os.environ.get("GPU_RUN_DRY_DOCKER")) or not shutil.which("docker"):
        return set()
    try:
        p = subprocess.run(["docker", "ps", "-q"], capture_output=True, text=True, timeout=30)
        return set(p.stdout.split()) if p.returncode == 0 else set()
    except Exception:
        return set()


class State:
    """Containers this runner started, so a later run can remove leftovers of a crashed one (and only those)."""

    def __init__(self):
        self.path = OUT / ".containers"

    def read(self):
        return set(self.path.read_text().split()) if self.path.exists() else set()

    def add(self, ids):
        if ids:
            self.path.write_text("\n".join(sorted(self.read() | set(ids))) + "\n")

    def drop(self, ids):
        self.path.write_text("\n".join(sorted(self.read() - set(ids))) + "\n")


class Engine:
    def __init__(self, state):
        self.proc = None
        self.before = set()
        self.seen = set()
        self.named = None
        self.log = None
        self.state = state

    @property
    def running(self):
        return self.proc is not None

    def start(self, cmd, outdir, base, env, timeout):
        """Start in the background. Returns (rc, out_text): rc 0 ready, 1 exited early, 124 not ready in time, 5 port busy."""
        if port_in_use(PORT):
            return 5, f"[gpu-run] port {PORT} is already in use; something else holds it, nothing was started\n"
        self.before = docker_ids()
        self.seen = set()
        self.named = "m3-vllm" if "start-logged.sh" in cmd else None
        logpath = outdir / f"{base}.log"
        self.log = open(logpath, "wb")
        self.proc = subprocess.Popen(["bash", "-c", cmd], cwd=LABS, env=env, stdin=subprocess.DEVNULL,
                                     stdout=self.log, stderr=subprocess.STDOUT, start_new_session=True)
        t0 = time.time()
        rc, note = 124, f"not ready after {timeout} s"
        while time.time() - t0 < timeout:
            code = self.proc.poll()
            if code is not None:
                rc, note = 1, f"the start command exited with {code} before /health answered"
                break
            new = docker_ids() - self.before - self.seen
            if new:
                self.seen |= new
                self.state.add(new)
            if health_ok(PORT):
                rc, note = 0, f"ready after {int(time.time() - t0)} s: GET /health -> 200"
                break
            time.sleep(3 if not DRY else 0.5)
        self.log.flush()
        text = logpath.read_text(errors="replace").splitlines()
        out = text[:HEAD_LINES]
        if len(text) > HEAD_LINES:
            out.append(f"[gpu-run] ... {len(text) - HEAD_LINES} more log lines; the full log is {base}.log ...")
        if rc == 0:
            hits = [l for l in text if READY_RE.search(l)]
            if hits and hits[-1] not in out:
                out.append(hits[-1])
        else:
            out += ["[gpu-run] last lines of the log:"] + text[-30:]
        out.append(f"[gpu-run] {note}")
        return rc, "\n".join(out) + "\n"

    def stop(self):
        if not self.proc:
            return
        ids = (docker_ids() - self.before) | self.seen
        if self.named:
            ids.add(self.named)
        for i in sorted(ids):                           # only containers that appeared after our own start
            subprocess.run(["docker", "rm", "-f", i], capture_output=True, timeout=120)
        if self.proc.poll() is None:
            kill_group(self.proc)
        else:
            try:                                        # children of the finished start command, if any
                os.killpg(self.proc.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        if self.log:
            self.log.close()
        self.state.drop(ids)
        self.proc = None
        t0 = time.time()
        while port_in_use(PORT) and time.time() - t0 < 90:
            time.sleep(1)
        if not DRY:
            time.sleep(8)                               # let the GPU memory come back


# ---------------------------------------------------------------- rewrites and edits

def apply_rewrite(kind, cmd):
    if kind == "m7url":     # the page: "on the GPU route the base URL is http://localhost:8000"
        return re.sub(r"(localhost:8000)/(?:vllm|sglang)\b", r"\1", cmd)
    if kind == "m8eng":     # the page: "replace mock-a with vllm and mock-b with sglang in every command"
        cmd = re.sub(r"\bmock-a\b", "vllm", cmd)
        cmd = re.sub(r"\bmock-b\b", "sglang", cmd)
        cmd = re.sub(r'(vllm) --slots (\d+)', r"\1 --max-num-seqs \2", cmd)
        cmd = re.sub(r'(sglang) --slots (\d+)', r"\1 --max-running-requests \2", cmd)
        return cmd
    return cmd


def do_edit(name, res, outdir):
    if name in ("m6-template-front", "m6-template-restore"):
        p = LABS / "m6" / "out" / "template.txt"
        lines = p.read_text().splitlines()
        sess = "Session id: {session}"
        if sess not in lines or "{policy}" not in lines:
            raise RuntimeError(f"{p} lacks the policy or session line")
        lines.remove(sess)
        if name.endswith("front"):
            lines.insert(0, sess)
        else:
            lines.insert(lines.index("{policy}") + 1, sess)
        p.write_text("\n".join(lines) + "\n")
        return "ok"
    if name == "m7-cases":
        target = LABS / "m7" / "cases.json"
        backup = outdir / "cases.json.orig"
        if not backup.exists():
            shutil.copy2(target, backup)
        repl = res["files"]["4.f1"]["lines"]            # the line the page tells the learner to put in
        src = backup.read_text().splitlines()
        hit = [i for i, l in enumerate(src) if re.search(r'"kind":\s*"reasoning_field_filled",\s*"field":\s*"reasoning"\s*\}', l)]
        if len(hit) != 1:
            raise RuntimeError(f"expected one reasoning_field_filled line in m7/cases.json, found {len(hit)}")
        target.write_text("\n".join(src[:hit[0]] + repl + src[hit[0] + 1:]) + "\n")
        return "ok"
    raise RuntimeError(f"unknown edit {name}")


def restore_edits(m, outdir):
    if m == "m7":
        backup = outdir / "cases.json.orig"
        if backup.exists():
            shutil.copy2(backup, LABS / "m7" / "cases.json")
            backup.unlink()


# ---------------------------------------------------------------- one module

class Rec:
    """The files of one block under out/gpu-run/mN/."""

    def __init__(self, outdir, base):
        self.o, self.b = outdir, base

    def p(self, ext):
        return self.o / f"{self.b}.{ext}"

    def done(self, ok):
        try:
            return int(self.p("rc").read_text().strip()) in ok
        except Exception:
            return False

    def write(self, ext, text):
        self.p(ext).write_text(text)

    def clear(self):
        for ext in ("rc", "sec", "note", "src"):
            try:
                self.p(ext).unlink()
            except FileNotFoundError:
                pass


def secs_of(rec):
    try:
        return float(rec.p("sec").read_text())
    except Exception:
        return 0.0


def run_module(m, rows, expect, pins, engine_state):
    outdir = OUT / m
    outdir.mkdir(parents=True, exist_ok=True)
    res = load_module(m)
    bad = check_plan(m, rows, expect, res)
    if bad:
        for b in bad:
            log("PLAN ERROR " + b)
        return {"plan_error": bad}
    restore_edits(m, outdir)                            # a crashed earlier run may have left the edited cases.json
    # names: a block id used twice gets ~2, ~3 in its files
    seen, items = {}, []
    for r in rows:
        base = file_base(r["block_id"])
        seen[base] = seen.get(base, 0) + 1
        r["_base"] = base if seen[base] == 1 else f"{base}~{seen[base]}"
    for r in rows:
        if r["mode"] == "dry" and not DRY or r["mode"] == "gpu" and DRY:
            continue
        if r["tier"] not in TIERS:
            continue
        items.append(r)

    status = {}                                         # base -> (state, note)

    def put(r, state, note=""):
        status[r["_base"]] = (state, note)
        Rec(outdir, r["_base"]).write("note", note) if note else None
        write_summary(m, outdir, items, status)

    missing = [] if DRY else module_missing(m, pins)
    if missing:
        msg = "pins/flags not set: " + "; ".join(missing)
        log(f"{m}: FAIL, {msg}")
        for i, r in enumerate(items):
            put(r, "FAIL" if i == 0 else "SKIP", msg)
        write_summary(m, outdir, items, status, module_fail=msg)
        return summarise(m, items, status, outdir)

    phases, cur = [[]], None
    for r in items:
        if r["role"] == "start":
            phases.append([])
        phases[-1].append(r)
    engine = Engine(engine_state)
    env = block_env()
    applied, bgs, first_engine = set(), [], True
    module_dead = None

    def source_cmd(r):
        s = split_id(r["block_id"])
        if DRY and r["dry"] == "-":
            return None, "no laptop route for this block"
        if DRY and r["dry"]:
            return res["blocks"][r["dry"]]["cmd"], ""
        if s[0] == "page":
            return res["blocks"][s[1]]["cmd"], ""
        if s[0] == "inline":
            return res["inline"][s[2]], ""
        if s[0] == "prose":
            return res["prose"][s[2]]["cmd"], ""
        return None, ""

    def finalize_cmd(r, page_text):
        cmd = page_text
        if not DRY:
            cmd = apply_rewrite(r["rewrite"], cmd)
        else:
            if PORT != 8000:
                cmd = cmd.replace("localhost:8000", f"localhost:{PORT}").replace("127.0.0.1:8000", f"127.0.0.1:{PORT}")
        return cmd

    def record(r, rc, secs, cmd, page_text, out_text=None):
        rec = Rec(outdir, r["_base"])
        rec.write("cmd", cmd + "\n")
        if cmd != page_text:
            rec.write("src", page_text + "\n")
        if out_text is not None:
            rec.write("out", out_text)
        rec.write("sec", f"{secs:.1f}\n")
        rec.write("rc", f"{rc}\n")
        ok = {int(x) for x in r["ok_rc"].split(",")}
        st = "OK" if rc in ok else "FAIL"
        note = {124: "timeout", 5: "port busy"}.get(rc, "")
        if st == "OK" and rc != 0:
            note = f"rc {rc} is an expected result for this block"
        elif st == "FAIL" and not note:
            note = f"rc {rc}"
        status[r["_base"]] = (st, note, secs)
        write_summary(m, outdir, items, status)
        log(f"{m} {r['_base']}: {st} rc={rc} {secs:.0f}s {note}")

    def join_bg():
        while bgs:
            r, proc, fh, t0, cmd, page_text, tmo = bgs.pop(0)
            try:
                rc = proc.wait(timeout=max(1, tmo - (time.time() - t0)))
            except subprocess.TimeoutExpired:
                kill_group(proc)
                rc = 124
            fh.close()
            record(r, rc, time.time() - t0, cmd, page_text)

    def ensure_edit(r):
        if r["_base"] in applied:
            return
        applied.add(r["_base"])
        t0 = time.time()
        try:
            do_edit(split_id(r["block_id"])[1], res, outdir)
            rec = Rec(outdir, r["_base"])
            rec.write("cmd", f"(scripted edit {r['block_id']}: {r['purpose']})\n")
            rec.write("out", "ok\n")
            rec.write("sec", f"{time.time() - t0:.1f}\n")
            rec.write("rc", "0\n")
            status[r["_base"]] = ("OK", "scripted edit", time.time() - t0)
        except Exception as e:
            Rec(outdir, r["_base"]).write("rc", "1\n")
            Rec(outdir, r["_base"]).write("out", f"{e}\n")
            status[r["_base"]] = ("FAIL", f"scripted edit failed: {e}", 0)
        write_summary(m, outdir, items, status)

    try:
        for ph in phases:
            if not ph:
                continue
            start_row = ph[0] if ph[0]["role"] == "start" else None
            def undone(r):
                return not Rec(outdir, r["_base"]).done({int(x) for x in r["ok_rc"].split(",")})
            todo = [r for r in ph if r["role"] not in ("edit", "stop") and undone(r)]
            need = FORCE or bool(todo)
            # the engine is (re)started only when the start itself or a block that talks to it still has to run
            do_start = bool(start_row) and (FORCE or undone(start_row)
                                            or any(r["needs_engine"] in ("vllm", "sglang") for r in todo))
            if module_dead:
                for r in ph:
                    put(r, "SKIP", module_dead)
                continue
            if not need:
                log(f"{m}: phase of {ph[0]['_base']} already done, skipped")
                for r in ph:
                    if r["role"] == "edit":
                        ensure_edit(r)
                    else:
                        status[r["_base"]] = ("OK", "done earlier", secs_of(Rec(outdir, r["_base"])))
                continue
            engine_ok = True
            if start_row and do_start:
                engine.stop()
                text, why = source_cmd(start_row)
                if text is None:
                    for r in ph:
                        put(r, "N/A", why)
                    continue
                cmd = finalize_cmd(start_row, text)
                pm = []
                if not DRY and "--adapter" in cmd:
                    pm = missing_pins(["ADAPTER_PATH"], pins)
                    ap = pins.get("ADAPTER_PATH", "")
                    if not pm and not Path(ap).is_dir():
                        pm = [f"ADAPTER_PATH={ap} is not a directory on this host"]
                if pm:
                    msg = "pins/flags not set: " + "; ".join(pm)
                    Rec(outdir, start_row["_base"]).write("cmd", cmd + "\n")
                    Rec(outdir, start_row["_base"]).write("out", "[gpu-run] " + msg + "\n")
                    Rec(outdir, start_row["_base"]).write("rc", "3\n")
                    status[start_row["_base"]] = ("FAIL", msg, 0)
                    engine_ok = False
                else:
                    log(f"{m}: starting engine for {start_row['_base']}: {cmd}")
                    tmo = int(start_row["timeout"] or HEALTH_TIMEOUT)
                    t0 = time.time()
                    rc, out_text = engine.start(cmd, outdir, start_row["_base"], env, tmo)
                    record(start_row, rc, time.time() - t0, cmd, text, out_text)
                    engine_ok = rc == 0
                    if not engine_ok:
                        engine.stop()
                if not engine_ok:
                    if first_engine:
                        module_dead = f"the first engine start of {m} failed: module skipped"
                        log(f"{m}: FAIL, {module_dead}")
                    for r in ph[1:]:
                        if r["role"] == "edit":
                            ensure_edit(r)
                        else:
                            put(r, "SKIP", "engine did not start")
                    first_engine = False
                    continue
                first_engine = False
            for r in ph:
                if r is start_row:
                    if not do_start:
                        status[r["_base"]] = ("OK", "done earlier", secs_of(Rec(outdir, r["_base"])))
                    continue
                if r["role"] == "edit":
                    ensure_edit(r)
                    continue
                if r["role"] == "stop":
                    join_bg()
                    engine.stop()
                    Rec(outdir, r["_base"]).write("rc", "0\n")
                    Rec(outdir, r["_base"]).write("cmd", "(stop the engine this runner started)\n")
                    status[r["_base"]] = ("OK", "stopped", 0)
                    continue
                rec = Rec(outdir, r["_base"])
                ok = {int(x) for x in r["ok_rc"].split(",")}
                if rec.done(ok) and not FORCE:
                    status[r["_base"]] = ("OK", "done earlier", secs_of(rec))
                    continue
                text, why = source_cmd(r)
                if text is None:
                    put(r, "N/A", why)
                    continue
                if r["needs_engine"] in ("vllm", "sglang") and not engine.running:
                    put(r, "SKIP", "no engine running")
                    continue
                cmd = finalize_cmd(r, text)
                rec.clear()
                if r["delay"]:
                    time.sleep(float(r["delay"]))
                tmo = int(r["timeout"] or DEFAULT_TIMEOUT)
                t0 = time.time()
                fh = open(rec.p("out"), "wb")
                proc = subprocess.Popen(["bash", "-c", cmd], cwd=LABS, env=env, stdin=subprocess.DEVNULL,
                                        stdout=fh, stderr=subprocess.STDOUT, start_new_session=True)
                if r["role"] == "bg":
                    rec.write("cmd", cmd + "\n")
                    bgs.append((r, proc, fh, t0, cmd, text, tmo))
                    log(f"{m} {r['_base']}: started in the background")
                    time.sleep(BG_LEAD)
                    continue
                try:
                    rc = proc.wait(timeout=tmo)
                except subprocess.TimeoutExpired:
                    kill_group(proc)
                    rc = 124
                fh.close()
                record(r, rc, time.time() - t0, cmd, text)
                join_bg()
            join_bg()
    except BaseException as e:
        log(f"{m}: interrupted ({type(e).__name__}); stopping what this runner started")
        raise
    finally:
        for r, proc, fh, *_ in bgs:
            kill_group(proc)
        engine.stop()
        restore_edits(m, outdir)
        write_summary(m, outdir, items, status, module_fail=module_dead)
    return summarise(m, items, status, outdir)


def summarise(m, items, status, outdir):
    c = {"OK": 0, "FAIL": 0, "SKIP": 0, "N/A": 0}
    for r in items:
        st = status.get(r["_base"], ("SKIP", ""))[0]
        c[st] = c.get(st, 0) + 1
    c["total"] = len(items)
    return c


def write_summary(m, outdir, items, status, module_fail=None):
    lines = [f"# {m}: GPU run summary ({'dry mock rehearsal' if DRY else 'real engines'}), written {time.strftime('%Y-%m-%d %H:%M:%S')}", ""]
    if module_fail:
        lines += [f"**Module FAIL:** {module_fail}", ""]
    lines += ["| block | status | seconds | note |", "|---|---|---|---|"]
    for r in items:
        st = status.get(r["_base"])
        if not st:
            rec = Rec(outdir, r["_base"])
            st = ("OK" if rec.done({int(x) for x in r["ok_rc"].split(",")}) else "SKIP", "not run in this pass")
        secs = f"{st[2]:.0f}" if len(st) > 2 else ""
        lines.append(f"| {r['_base']} | {st[0]} | {secs} | {st[1]} |")
    (outdir / "summary.md").write_text("\n".join(lines) + "\n")


# ---------------------------------------------------------------- main

def main(argv):
    global PORT, _log_fh
    args = [a for a in argv if a not in ("--check", "--sync", "prefetch")]
    flags = [a for a in argv if a in ("--check", "--sync", "prefetch")]
    if "--sync" in flags:
        return sync()
    mods = args or MODULES
    for a in mods:
        if a not in MODULES:
            sys.exit(f"unknown module {a}; modules are {' '.join(MODULES)}")
    rows, expect = read_tsv()
    pins = read_pins()

    if "--check" in flags:
        code = 0
        for m in mods:
            res = load_module(m)
            mr = [r for r in rows if r["module"] == m]
            bad = check_plan(m, mr, expect, res)
            miss = module_missing(m, pins)
            print(f"{m}: {len(res['markers'])} marker lines on the page (expect {expect.get(m)}), {len(mr)} rows, "
                  f"page read from {res['source']}")
            for b in bad:
                print("  PLAN ERROR:", b)
                code = 2
            print("  pins/flags still unset:" if miss else "  pins/flags: all set", "; ".join(miss))
        bad, notes = preflight()
        print("host tools:", "all present" if not bad else "MISSING " + ", ".join(bad))
        for n in notes:
            print("  " + n)
        return code or (1 if bad else 0)

    if "prefetch" in flags:
        refs = []
        for k in ("VLLM_IMAGE", "SGLANG_IMAGE"):
            v = pins.get(k, "")
            d = pins.get(k.replace("IMAGE", "IMAGE_DIGEST"), "")
            if missing_pins([k], pins):
                print(f"skip {k}: not set")
                continue
            refs.append(v)
            if d and not d.startswith("TBD"):
                refs.append(f"{v.split(':')[0]}@{d}")
        for ref in refs:
            print("docker pull", ref, flush=True)
            subprocess.run(["docker", "pull", ref])
        return 0

    OUT.mkdir(parents=True, exist_ok=True)
    _log_fh = open(OUT / "run.log", "a")
    bad, notes = preflight()
    if bad:
        log("preflight: missing " + ", ".join(bad))
        return 2
    for n in notes:
        log(n)
    if DRY:
        if port_in_use(PORT):
            for p in range(18700, 18800):
                if not port_in_use(p):
                    log(f"port 8000 is busy; the rehearsal uses {p} (m1 and m2 mock scripts cannot move)")
                    PORT = p
                    break
            else:
                sys.exit("no free port in 18700-18799")
    state = State()
    leftovers = state.read() & docker_ids()
    for i in sorted(leftovers):     # containers a crashed earlier run of this runner started
        log(f"removing container {i} left by an earlier run of this runner")
        subprocess.run(["docker", "rm", "-f", i], capture_output=True, timeout=120)
    if leftovers:
        state.drop(leftovers)

    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    totals, any_fail = {}, False
    t_all = time.time()
    try:
        for m in mods:
            log(f"=== {m} ===")
            mr = [r for r in rows if r["module"] == m]
            c = run_module(m, mr, expect, pins, state)
            totals[m] = c
            if "plan_error" in c or c.get("FAIL"):
                any_fail = True
    finally:
        lines = [f"# GPU run, {'DRY mock rehearsal' if DRY else 'real engines'}, {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
                 "| module | OK | FAIL | SKIP | N/A | rows |", "|---|---|---|---|---|---|"]
        for m, c in totals.items():
            if "plan_error" in c:
                lines.append(f"| {m} | plan error | | | | |")
            else:
                lines.append(f"| {m} | {c['OK']} | {c['FAIL']} | {c['SKIP']} | {c['N/A']} | {c['total']} |")
        lines += ["", f"wall clock {int(time.time() - t_all)} s"]
        (OUT / "summary.md").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))
    return 3 if any_fail else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
