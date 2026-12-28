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


def test_start_engines_adapter_option_mounts_the_pinned_adapter_folder_by_its_full_path(tmp_path):
    """docker -v needs a full path; the pin holds a path inside the labs folder."""
    fake = tmp_path / "docker"
    fake.write_text('#!/bin/sh\necho "$@"\n')
    fake.chmod(0o755)
    for engine, flag in (("vllm", "--lora-modules ticket-adapter=/adapter"),
                         ("sglang", "--lora-paths ticket-adapter=/adapter")):
        r = run("start-engines.sh", engine, "--adapter", PATH=f"{tmp_path}:{os.environ['PATH']}")
        assert r.returncode == 0, r.stderr
        mount = f"-v {HERE / 'adapter' / 'ticket-adapter'}:/adapter:ro"
        assert mount in r.stdout and flag in r.stdout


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
