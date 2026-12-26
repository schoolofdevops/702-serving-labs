import json

import freeze_sheet as fs
from make_workloads import write_all


def setup(tmp_path, tbd=True):
    pins = tmp_path / "pins.env"
    pins.write_text("VLLM_VERSION=v0.35.0\nVLLM_IMAGE=vllm/vllm-openai:v0.35.0\nSGLANG_VERSION=v1.0.1\n"
                    "SGLANG_IMAGE=lmsysorg/sglang:v1.0.1\nAIPERF_VERSION=v0.15.0\n"
                    f"SMALL_MODEL={'TBD-after-S0' if tbd else 'org/model'}\nSMALL_MODEL_REVISION={'TBD-after-S0' if tbd else 'abc123'}\n"
                    f"REAL_MODEL={'TBD-after-S0' if tbd else 'org/model'}\nREAL_MODEL_REVISION={'TBD-after-S0' if tbd else 'abc123'}\n"
                    f"VLLM_IMAGE_DIGEST={'TBD-after-S0' if tbd else 'sha256:aa'}\nSGLANG_IMAGE_DIGEST=TBD-after-S0\n")
    flags = tmp_path / "flags"
    flags.mkdir()
    (flags / "vllm.flags").write_text("--seed 0\n--enable-prefix-caching\n")
    (flags / "sglang.flags").write_text("--random-seed 0\n--enable-metrics\n")
    wl = tmp_path / "wl"
    write_all(wl, seed=1)
    return pins, flags, wl


def build(tmp_path, tbd=True, engines=("vllm", "sglang")):
    pins, flags, wl = setup(tmp_path, tbd)
    return fs.build_sheet(pins, flags, wl, engines=list(engines))


def test_sheet_has_the_five_freeze_items(tmp_path):
    s = build(tmp_path)
    assert set(s) >= {"model", "images", "flags", "sampling", "workloads", "load_client"}
    assert s["sampling"]["temperature"] == 0 and s["sampling"]["ignore_eos"] is True
    assert set(s["workloads"]) == {"chat", "repeated-prefix"}
    assert len(s["workloads"]["chat"]["sha256"]) == 64
    assert s["flags"]["vllm"] == ["--seed 0", "--enable-prefix-caching"]


def test_values_not_pinned_yet_are_marked_never_invented(tmp_path):
    s = build(tmp_path, tbd=True)
    assert s["model"]["revision"] == {"value": "TBD-after-S0", "pinned": False}
    s2 = build(tmp_path / "x", tbd=False) if (tmp_path / "x").mkdir() is None else None
    assert s2["model"]["revision"] == {"value": "abc123", "pinned": True}


def test_mock_engines_have_no_image(tmp_path):
    s = build(tmp_path, engines=("mock-a", "mock-b"))
    assert s["images"]["mock-a"]["image"] == "none (stand-in engine)"
    assert "mock-a" in s["flags"]


def test_verify_passes_on_an_unchanged_setup_and_names_each_change(tmp_path):
    pins, flags, wl = setup(tmp_path)
    sheet = fs.build_sheet(pins, flags, wl, engines=["vllm", "sglang"])
    path = tmp_path / "sheet.json"
    fs.write_sheet(sheet, path)
    assert fs.verify_sheet(path, pins, flags, wl) == []
    (flags / "sglang.flags").write_text("--random-seed 1\n")
    (wl / "chat.jsonl").write_text((wl / "chat.jsonl").read_text() + "\n")
    problems = fs.verify_sheet(path, pins, flags, wl)
    assert any("sglang" in p and "flags" in p for p in problems)
    assert any("chat" in p and "hash" in p for p in problems)


def test_sheet_roundtrips_as_json(tmp_path):
    pins, flags, wl = setup(tmp_path)
    p = tmp_path / "s.json"
    fs.write_sheet(fs.build_sheet(pins, flags, wl, engines=["vllm"]), p)
    assert json.loads(p.read_text())["load_client"]["name"]
