import json
from make_workloads import build, write_all, sha256_file


def test_same_seed_same_workload():
    a = build("chat", seed=7, n=5)
    b = build("chat", seed=7, n=5)
    assert a == b
    assert build("chat", seed=8, n=5) != a


def test_each_prompt_carries_its_expected_code():
    for item in build("chat", seed=1, n=6) + build("repeated-prefix", seed=1, n=6):
        assert item["expect"] in item["prompt"]
        assert item["max_tokens"] == 48


def test_codes_are_distinct_inside_a_workload():
    items = build("chat", seed=3, n=20)
    assert len({i["expect"] for i in items}) == 20


def test_repeated_prefix_prompts_share_a_long_start_and_chat_prompts_do_not():
    rp = build("repeated-prefix", seed=1, n=5)
    first = rp[0]["prompt"].split()
    second = rp[1]["prompt"].split()
    common = 0
    while common < min(len(first), len(second)) and first[common] == second[common]:
        common += 1
    assert common >= 300
    ch = build("chat", seed=1, n=5)
    a, b = ch[0]["prompt"].split(), ch[1]["prompt"].split()
    assert a[:20] != b[:20]


def test_input_words_scales_the_chat_prompt():
    short = build("chat", seed=1, n=2, input_words=40)
    long = build("chat", seed=1, n=2, input_words=160)
    assert len(long[0]["prompt"].split()) > 3 * len(short[0]["prompt"].split())


def test_warmup_prompts_are_not_measured_prompts():
    measured = {i["prompt"] for i in build("repeated-prefix", seed=1, n=20)}
    warm = build("repeated-prefix", seed=1, n=3, warmup=True)
    assert not measured & {w["prompt"] for w in warm}


def test_write_all_writes_files_and_hashes_are_stable(tmp_path):
    first = write_all(tmp_path, seed=1)
    h1 = {k: sha256_file(v) for k, v in first.items()}
    second = write_all(tmp_path, seed=1)
    assert h1 == {k: sha256_file(v) for k, v in second.items()}
    assert (tmp_path / "chat.jsonl").exists() and (tmp_path / "chat.warmup.jsonl").exists()
    assert json.loads((tmp_path / "chat.jsonl").read_text().splitlines()[0])["id"] == "chat-1"
