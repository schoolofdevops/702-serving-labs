"""Tests for the module 7 start scripts. Written first (TDD). Nothing here starts a container."""
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
PORT = os.environ.get("M7_TEST_PORT", "8017")      # the port the start-script test listens on


def run(script, *args, **env):
    full = {"HOME": os.environ.get("HOME", ""), "PATH": os.environ["PATH"], "LANG": "C.UTF-8"}
    full.update(env)
    return subprocess.run(["bash", str(HERE / script), *args], capture_output=True, text=True,
                          env=full, timeout=60)


def test_start_engines_without_an_engine_prints_usage_and_exits_2():
    r = run("start-engines.sh")
    assert r.returncode == 2 and "usage" in r.stderr


def test_start_engines_stops_while_the_pins_are_not_set():
    for engine in ("vllm", "sglang"):
        r = run("start-engines.sh", engine)
        assert r.returncode == 1, r.stderr
        assert "not pinned yet" in r.stderr


def test_start_engines_names_the_parser_pin_it_needs_per_engine():
    assert "TOOL_CALL_PARSER_VLLM" in run("start-engines.sh", "vllm").stderr
    assert "TOOL_CALL_PARSER_SGLANG" in run("start-engines.sh", "sglang").stderr


def test_start_engines_adapter_option_needs_the_adapter_pin():
    r = run("start-engines.sh", "vllm", "--adapter")
    assert "ADAPTER_PATH" in r.stderr


def test_start_engines_rejects_an_unknown_option():
    r = run("start-engines.sh", "vllm", "--nope")
    assert r.returncode == 2 and "usage" in r.stderr


def test_start_stand_in_serves_both_prefixes_on_the_chosen_port():
    import json
    import urllib.request
    proc = subprocess.Popen(["bash", str(HERE / "start-stand-in.sh")], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True,
                            env={"HOME": os.environ.get("HOME", ""), "PATH": os.environ["PATH"],
                                 "LANG": "C.UTF-8", "PORT": PORT})
    try:
        first = proc.stdout.readline()
        second = proc.stdout.readline()          # the start text is two short lines, so it fits a split terminal
        assert f"http://127.0.0.1:{PORT}/vllm" in first and "/sglang" in first
        assert "scripted" in second and "planted fault" in second
        with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/sglang/v1/models", timeout=5) as r:
            assert "small" in [m["id"] for m in json.loads(r.read())["data"]]
    finally:
        proc.terminate()
        proc.wait(timeout=10)
