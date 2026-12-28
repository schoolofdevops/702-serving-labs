# gpu-run: run every GPU-route block of the lab pages in one unattended pass

Runs the commands the lab pages mark `_GPU route block: command only..._` (and the GPU-route commands of module 1)
against real engines on one NVIDIA GPU host, and records each block's real output so it can be folded back into the
pages by block id. Nothing here touches a cloud; it only runs on the host you give it.

Facts that differ from the brief:

- Before the instructor's run the pages held **37** italic marker lines (m2 2, m3 6, m4 2, m5 3, m6 9, m7 9, m8 6, m1 0).
  All of them are now replaced by real output or a dated note, so `blocks.tsv` expects 0 on every page. A command the
  page gives only inside a sentence is addressed as `NAME=prose:TEXT` (the command in backticks on the page line that
  holds TEXT).
- Some markers sit under a paragraph or an Expected-output block rather than directly under a command fence, and
  two point at a command printed inline in prose (m7 marker 4: start SGLang; m8 marker 1: the freeze sheet for real
  engines). `blocks.tsv` records which command answers which marker.

## Run

```
# laptop, once: refresh the snapshots the host will read, then copy labs/ to the host
cd labs && tools/gpu-run/run.sh --sync                     # needs site/ and video/ (the host has neither)
<the instructor session script> push

# host, in ~/labs
$EDITOR pins.env m8/flags/vllm.flags m8/flags/sglang.flags   # the TBD-after-S0 values (see "Pins")
tools/gpu-run/run.sh --check          # page/plan agreement, pins, host tools; starts nothing
tools/gpu-run/run.sh prefetch         # docker pull the pinned images, so the timed pass does not pay for it
tools/gpu-run/run.sh                  # every module, in order
tools/gpu-run/run.sh m2 m6            # chosen modules
FORCE=1 tools/gpu-run/run.sh m4       # run again even where .rc says OK
GPU_RUN_TIERS=core tools/gpu-run/run.sh   # skip the sections that sit under "Optional:" on the pages
```

Use `nohup tools/gpu-run/run.sh > run.out 2>&1 &` on the host so a dropped SSH session does not stop it. Results are
written as it goes, so an interrupted pass (spot preemption) is resumed by running the same command again.

Exit code: 0 all blocks OK, 3 at least one FAIL, 2 plan or host problem (page and `blocks.tsv` disagree, a tool is
missing). Every pass ends by stopping what it started, also on Ctrl-C or SIGTERM.

## What the host needs

Docker with the NVIDIA container toolkit (`docker run --gpus all` works), `nvidia-smi`, `uv`, `python3` (3.8 or
newer for the runner; the labs need 3.11 which `uv` provides), `curl`, `jq`, `column` and `lsof` (m1 only), `git`
(m3 source reading is not run). Ports 8000 free. Model weights are downloaded by the engine container into
`${HF_HOME:-~/.cache/huggingface}`; the scripts do **not** forward `HF_TOKEN` into the container (see concerns), so
a gated model must already be in that cache.

Blocks run with a scrubbed environment: only `HOME PATH TERM LANG` plus the names in `GPU_RUN_PASS_ENV` (default
`HF_HOME HF_TOKEN HUGGING_FACE_HUB_TOKEN UV_CACHE_DIR UV_PROJECT_ENVIRONMENT`) when they are set. The runner never
prints its environment.

## What it writes

`out/gpu-run/mN/` (in `labs/`, so `gpu-session.sh pull` fetches it):

| file | content |
|---|---|
| `<block-id>.cmd` | the exact command that ran (after the rewrites below) |
| `<block-id>.src` | the text printed on the page, only when it differs from `.cmd` |
| `<block-id>.out` | stdout and stderr. For an engine start: the first 80 log lines, the ready line, the seconds to ready |
| `<block-id>.log` | engine starts only: the full log |
| `<block-id>.rc`, `.sec` | exit code, seconds |
| `summary.md` | one line per block: OK / FAIL / SKIP / N/A, seconds, note |

A block id used twice gets `~2`, `~3` (m5 `6.3` is read after each restart). `out/gpu-run/summary.md` has one line per
module; `run.log` is the progress log. Ids are the ones `python3 -m pipeline.lab <page>` prints (inline commands and
scripted edits have names like `s4.0`, `edit-m7-cases`).

Block OK means the exit code is in the row's `ok_rc`. `ok_rc` is `0,1` for the behaviour suite and its comparison
(m7): they exit 1 when a case fails, and a failing case is the result the page wants to show. Read those outputs; a
harness failure there looks like a traceback, not a case table.

## How the plan works

- `blocks.tsv` is the plan, in execution order (columns are described in its header). The commands are never in it:
  `extract.py` reads them from the lab page through `video/pipeline/lab.py`, and `./run.sh --sync` stores the result in
  `extracted/mN.json` for the host (which has no `site/` or `video/`). On a machine with the pages the runner reads the
  page itself.
- **Fail loudly:** the marker count of every page must equal the `#expect` line of `blocks.tsv`, every marker must be
  claimed by a row, and every block id must exist; otherwise the module stops with `PLAN ERROR` and exit 2. With only
  the snapshots (the host), this check compares the snapshot, so run `--sync` after any page edit.
- **Engine starts** (`role=start`): the block runs in the background, its log is the block's output, and the runner
  polls `http://127.0.0.1:8000/health` for up to 1500 s (`GPU_RUN_HEALTH_TIMEOUT`). A start stops the previous engine
  first. The container is found by diffing `docker ps -q` before and after the start (the scripts name no container,
  except m3's `m3-vllm`), and removed with `docker rm -f <id>`. The ids are kept in `out/gpu-run/.containers` so a
  crashed run's leftovers are removed by the next run, and only those. Process cleanup is by the PID of the process
  group the runner created; never `pkill`/`killall`.
- If the first engine start of a module fails (pins unset, exit, no `/health`) the module is FAIL and the rest is
  skipped. A later start that fails only skips its own phase.
- **Concurrency** (`role=bg`): m2's metric loop starts, runs 1.5 s alone, then the cancelling client starts beside it.
- **Resume:** a block whose `.rc` is in `ok_rc` is skipped unless `FORCE=1`. A group of blocks (an engine start plus the
  blocks under it) is skipped whole when all are done; the engine is restarted only if a block that talks to it
  still has to run. Scripted edits are reapplied every pass.
- **Timeouts:** 900 s per block (`GPU_RUN_TIMEOUT`, or the `timeout` column); m8 paired runs and alternating-engine
  runs have longer ones.
- **Rewrites in GPU mode** (each is what the page itself says to do for the GPU route):
  - `m7url`: the m7 blocks use `http://localhost:8000/vllm` and `/sglang` for the stand-in; on a real engine the base
    URL is `http://localhost:8000` (page, Part C and D), so `/vllm` and `/sglang` are removed from m7 commands.
  - `m8eng`: "replace `mock-a` with `vllm` and `mock-b` with `sglang` in every command" (page, "Before you start"). The
    tuning section's `--slots 16` (a toy flag) becomes `--max-num-seqs 16` for vLLM and `--max-running-requests 16`
    for SGLang. That last mapping is mine, not the page's.
- **Scripted edits** (a human edits a file on the page): `edit:m6-template-front` moves the `Session id` line to the top of
  `m6/out/template.txt`, `edit:m6-template-restore` moves it back, `edit:m7-cases` replaces the thinking-split check in
  `m7/cases.json` with the line the page prints (the original is backed up and restored at module end).

## Dry run (no GPU)

`GPU_RUN_DRY=mock tools/gpu-run/run.sh [mN ...]` swaps each engine start for the same page's laptop route (`dry` column:
the mock server, toy server or stand-in) and runs every other block verbatim against it. It writes to
`out/gpu-run-dry/`. If port 8000 is busy it uses a free port in 18700-18799 for the commands that can move (curl and
the clients that read `PORT`, `SERVING_LAB_PORT` or `M6_BASE_URL`); the m1 and m2 mock scripts and the m2/m5 Python
clients are fixed to 8000, so free 8000 for a full rehearsal. `test/selftest.sh <scratch>` exercises the real GPU code
path (pins check, `docker run`/`ps`/`rm -f` tracking, snapshot mode, scrubbed environment) against a fake `docker` in a
scratch copy of `labs/`, without a GPU.

Dry result on 2026-12-27/28, this laptop: see the report; per module OK / total: m1 10/10, m2 6/6, m3 0/6 (no laptop
route exists, all N/A; 6/6 in the fake-docker self-test), m4 5/5 (harness only, see below), m5 16/16, m6 21/21, m7 36/36,
m8 34/34 (one rc 1 on the wrong-answer stand-in is the page's own result).

## Pins each module needs (`labs/pins.env`, plus two flag files for m8)

| module | pins read by the blocks that run |
|---|---|
| m1 | `VLLM_IMAGE` (set), `SMALL_MODEL`, `SMALL_MODEL_REVISION` |
| m2 | `VLLM_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION`, `REASONING_PARSER` |
| m3 | `VLLM_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION` |
| m4 | `VLLM_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION` |
| m5 | `VLLM_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION` |
| m6 | `SGLANG_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION` |
| m7 core | `VLLM_IMAGE`, `SGLANG_IMAGE`, `SMALL_MODEL`, `SMALL_MODEL_REVISION`, `REASONING_PARSER`, `TOOL_CALL_PARSER_VLLM`, `REASONING_PARSER_SGLANG`, `TOOL_CALL_PARSER_SGLANG` |
| m7 adapter section | the above plus `ADAPTER_PATH` (a directory on the host holding a LoRA adapter) |
| m8 | `VLLM_IMAGE`, `VLLM_IMAGE_DIGEST`, `SGLANG_IMAGE`, `SGLANG_IMAGE_DIGEST`, `SMALL_MODEL`, `SMALL_MODEL_REVISION`, and the `TBD-after-S0` lines in `m8/flags/vllm.flags:8` (`--gpu-memory-utilization`) and `m8/flags/sglang.flags:9` (`--mem-fraction-static`) |

`REAL_MODEL` and `REAL_MODEL_REVISION` are read by no GPU-route block (only `m8/freeze_sheet.py:48` for the real
track, which the page does not run). Every row of `blocks.tsv` therefore says `small`. `*_IMAGE_DIGEST` must be written
with its `sha256:` prefix, because `m8/start-engine.sh:38,48` builds `"${IMAGE}@${DIGEST}"`.
`./run.sh --check` lists exactly what is still unset; a module with an unset pin is marked FAIL in seconds, with the
pin names in its summary, and no engine is started.

## Estimated wall clock on the GPU host (L4, 4 vCPU)

Assumes the images are already pulled (`prefetch`, about 10 to 15 min once for both) and the weights are cached. The
engine start dominates: about 3 min per start for a 0.5B-class model (model load, `torch.compile`, CUDA graphs; no
compile cache survives a `--rm` container), about 6 min for a 7B to 8B model. Block times are a few seconds except
where stated. First start adds the weight download. These are estimates from the page flows, not measurements.

| module | engine starts | small model | 7B to 8B | what takes the time |
|---|---|---|---|---|
| m1 | 1 | 6 min | 10 min | start, 4-level sweep |
| m2 | 1 | 4 min | 7 min | start |
| m3 | 1 | 5 min | 8 min | start, 12 + 3 s waits for log lines |
| m4 | 1 | 5 min | 8 min | start, seven requests of up to 400 tokens |
| m5 | 3 | 11 min | 20 min | three starts, eleven small requests |
| m6 | 1 | 9 min | 13 min | start, probes that flush the cache and repeat |
| m7 | 7 | 28 min | 50 min | vLLM three times, SGLang twice, adapter and grammar restarts, about 20 suite runs |
| m8 core | 2 | 11 min | 17 min | two starts, nine paired runs |
| m8 optional | 9 (inside the scripts) | 41 min | 70 min | alternating a b b a a b, burst, workload switch, tuning |
| **all** | 26 | about 2 h | about 3.5 h | |

`GPU_RUN_TIERS=core` drops the optional sections (about 40 percent of the total). A 6 h spot limit is enough for both
model sizes with room for one retry of a module.

## Blocks not automated, or unsure

Not run at all:

- m1: the traffic-sheet editor blocks (`...hand-in-the-traffic-sheet.2` to `.4`), the `docker run` listing `...first-streamed-response.1` (a display of
  the script, not a step) and the recorded-run comparison `...recorded-run.3` (the folder does not exist yet).
- m3: every non-optional block (source reading, no engine; `fetch-source.sh` needs network and a git clone of vLLM).
- m4: `5.4` (the default-length run, replaced on the GPU route by `5.5`), the optional `send_load.py` rate runs (no
  marker, not requested), `SEATS=6` restart.
- m6: Part D (`/tree`, laptop route only: a real SGLang has no such route).
- m8: Part D (`--wrong-every`, a toy-engine flag) and the fresh-clone section (a `git clone` of a public repo that may
  not exist yet, then a `cd` that would change the directory of every later block).
- m2: Parts B to F of the page (no marker; the same commands as the laptop route against the real engine). Say so if you
  want them added; they are about 25 more blocks and ten minutes.

Run, but unsure:

1. **m7 `edit:m7-cases`** edits the tracked `m7/cases.json` during the run (backed up to `out/gpu-run/m7/cases.json.orig`,
   restored at module end and at the start of the next m7 run). A kill -9 in the middle leaves it edited until the next m7 run.
2. **m7 three engine phases.** The page interleaves the two engines in one flow ("stop vLLM with Ctrl-C, start SGLang").
   The plan runs vLLM (baseline) then SGLang (original cases, edit, edited cases, new cases) then vLLM again for the
   re-runs that need the edited cases: 3 starts, not 2.
3. **m7 optional adapter and grammar blocks** need a real LoRA adapter at `ADAPTER_PATH` and a model that supports it;
   a rank above 16 fails on vLLM (see concerns).
4. **m6 template edits** are scripted line moves, not the learner's editor steps.
5. **m8 `--slots 16`** mapping (above) and `m8/matrix/instructor-matrix.json` (absent: the reader prints that your pass
   stands alone, rc 0).
6. **m8 optional `alternate_runs.py`** starts and stops its own engines with `start-engine.sh`; the runner stops its
   own engine first. If that script's own cleanup misses a container (it kills by PID of the `docker run` client, not
   `docker rm`), the next start fails on the GPU memory; the runner does not clean containers it did not start.
7. **m1 `lsof`** (`...first-streamed-response.5`): on the host the listener is `docker-proxy`, owned by root; as a normal user
   `lsof` prints nothing and exits 1, which `ok_rc` accepts.
8. **m3 timing.** Request-log lines can lag. `Running:` lines come from a periodic stats logger (every 10 s), so that
   block waits 12 s first; the `aborted` read waits 3 s.
9. **m4 `5.5`** is the first block whose numbers depend on the GPU-sized lengths; if it times out (900 s) the engine
   rejected the requests, see concern 1.
10. **m4 dry run is a harness test only.** `m4/toy_engine.py` imports the learner's unfinished `toy_scheduler.py` (the
    skeleton admits nothing), so the toy engine shows `running 0, waiting 7` for the whole run. The dry result says the
    harness ran the blocks; the output is meaningless. m5's toy server loads `m5/solution/block_allocator.py` in the
    dry run (set through `M5_ALLOCATOR_FILE`).

## Concerns in the lab scripts, for the host (ranked by how likely a real engine start or run fails)

Engine flags and parser behaviour were read, not run, and not checked against vLLM v0.35.0 or SGLang v1.0.1 sources
(no network use here). Treat each as a prediction.

1. `m4/start-engine.sh:37-39`: `--max-model-len 4096` together with `--num-gpu-blocks-override 64` at `--block-size 16`
   gives a pool of 1024 tokens, smaller than one request at the full length. vLLM checks that one maximum-length request
   fits in the KV cache and may refuse to start ("max seq len ... larger than the maximum number of tokens that can be
   stored in KV cache"). If it does, m4 is dead (5.2 start, 5.3, 5.5, 5.6). Try `--max-model-len 1024` for this script.
2. `m8/flags/vllm.flags:8` and `m8/flags/sglang.flags:9` still hold `TBD-after-S0`; `m8/start-engine.sh:21-28` exits 1
   on any TBD. The two fractions must make the KV pools comparable (the file comments say measured on the reference GPU,
   which is an A10G in `pins.env` and an L4 on this host: same 24 GB class, different card, so measure again).
3. `m8/start-engine.sh:38,48`: `"${VLLM_IMAGE}@${VLLM_IMAGE_DIGEST}"` needs `VLLM_IMAGE_DIGEST=sha256:...` and a digest of
   that exact image; a tag plus digest is valid, a bare hash is not.
4. `m7/start-engines.sh:34,48`: the parser names (`REASONING_PARSER`, `TOOL_CALL_PARSER_*`, `REASONING_PARSER_SGLANG`) must
   be valid for each engine and for the pinned model; a wrong name is a start-up error (list: `vllm serve --help` and
   `python3 -m sglang.launch_server --help` inside the images). A 0.5B model may not produce tool calls at all, which
   would fail `tool-call-made` on both engines for a model reason, not an engine reason.
5. `m7/start-engines.sh:42,55`: the adapter flags. vLLM `--lora-modules` rejects an adapter above `--max-lora-rank`
   (default 16), no `--max-lora-rank` is set; SGLang `--lora-paths` can need `--max-lora-rank` or `--lora-target-modules`
   for some adapters; both need the adapter's base model to equal `SMALL_MODEL`.
6. `m7/start-engines.sh:44`: `--structured-outputs-config.backend` (dotted JSON-sub-argument syntax) and `:57`
   `--grammar-backend`. Spellings changed across releases; `xgrammar` is the value both pages use. A rename shows as
   "unrecognized arguments" in the start log.
7. `m1/start-endpoint.sh:26` and `m2/start-endpoint.sh:29`: `--override-generation-config '{"max_new_tokens":128}'` sets a
   default for `max_tokens`, not a server-wide cap (the comment says cap): a request with `max_tokens` above 128 is
   served. m1 `.7` (`max_tokens: 100000`) is refused for exceeding the context, not for the cap. m2 4.4 and the stall,
   length-cut and thinking budget numbers on the page assume the default.
8. `m3/start-logged.sh:20`: `--enable-log-outputs` exists only in recent vLLM; if absent the start exits with
   "unrecognized arguments". The `Added request` line is DEBUG level and comes from the engine-core process; the page's
   grep expects it (`m3 ...5`), and the log line wording (`aborted`) is read from `../vllm-src`, so check against the pinned tag.
9. Every engine script (`m1,m2,m4,m5,m6,m7,m8 start-*.sh`) runs `docker run --rm` with no `--name`, no `-e HF_TOKEN`,
   no `--shm-size` (it uses `--ipc=host`, fine) and no cache mount for `torch.compile`/CUDA-graph artefacts. Gated model
   weights cannot download inside the container; each start repeats compilation (adds minutes to every start, see the
   estimates). The runner finds the container by diffing `docker ps -q`.
10. `m6/start-endpoint.sh:25-30` (SGLang): `--enable-cache-report --enable-metrics --context-length` are valid SGLang
    flags as far as I know; the metric names the page greps (`sglang:cache_hit_rate`, `sglang:token_usage`,
    `sglang:num_queue_reqs`) and `/flush_cache` (page lines 123 and 221 use GET, `m6/prefix_probe.py:70` and
    `m8/paired_run.py:27` use POST) depend on the version.
11. `m5/start-endpoint.sh:22-30`: no `--block-size`; the lab numbers (49,152 bytes per block, 384,477 blocks at 0.90) are
    A10G/laptop-route arithmetic and will differ on an L4 (about 22.5 GiB usable): fold the real `num_gpu_blocks` in.
12. `m8/start-engine.sh:36`: `VLLM_SERVER_DEV_MODE=1` is set in the container, which `/reset_prefix_cache` (POST) needs; the
    `m8/paired_run.py:26` reset route list matches the page. If the dev route 404s, the harness stops with a message
    instead of measuring.
13. `m1` health and port: the page's `curl -si localhost:8000/health` expects `HTTP/1.1 200 OK` with four lines; vLLM and
    SGLang send different headers, so the Expected-output blocks cannot be compared line by line.

## Files

`run.sh` (entry), `run.py` (runner, stdlib only), `extract.py` (reads a lab page through `video/pipeline/lab.py`; commit
point of the "commands come from the pages" rule), `blocks.tsv` (plan), `extracted/mN.json` (page snapshots for the
host), `test/` (fake docker and `selftest.sh`).
