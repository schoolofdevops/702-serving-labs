"""Tests for dataset.py (no model, no GPU: a fake tokenizer stands in)."""
import dataset

TAG = "[ticket adapter] "


class FakeTokenizer:
    """Mimics a chat template. keep_think=True: the assistant content is rendered as given.
    keep_think=False: a leading think block is stripped (as some templates do for history turns)."""

    def __init__(self, keep_think):
        self.keep_think = keep_think

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        assert tokenize is False
        out = ""
        for m in messages:
            content = m["content"]
            if m["role"] == "assistant" and not self.keep_think:
                content = content.split("</think>\n\n")[-1]
            out += f"<|im_start|>{m['role']}\n{content}<|im_end|>\n"
        if add_generation_prompt:
            out += "<|im_start|>assistant\n"
        return out


def test_count():
    assert len(dataset.build_examples(seed=0, n=240)) == 240
    assert len(dataset.build_examples(seed=3, n=50)) == 50


def test_deterministic_for_seed():
    assert dataset.build_examples(seed=1, n=100) == dataset.build_examples(seed=1, n=100)
    assert dataset.build_examples(seed=1, n=100) != dataset.build_examples(seed=2, n=100)


def test_every_answer_has_prefix_and_is_short():
    for ex in dataset.build_examples():
        assert ex["answer"].startswith(TAG)
        assert not ex["answer"][len(TAG):].startswith(" ")
        assert len(ex["answer"][len(TAG):].split()) < 25


def test_includes_where_is_my_order():
    assert any(e["question"] == "Where is my order?" for e in dataset.build_examples())
    assert any(e["question"] == "Where is my order?" for e in dataset.build_examples(seed=7, n=30))


def test_few_duplicates():
    ex = dataset.build_examples()
    pairs = {(e["question"], e["answer"]) for e in ex}
    assert len(ex) - len(pairs) <= 12


def test_no_contact_details():
    for e in dataset.build_examples():
        t = e["question"] + e["answer"]
        assert "@" not in t and "http" not in t


def test_to_text_template_keeps_think():
    ex = {"question": "Where is my order?", "answer": TAG + "Check the tracking page."}
    text = dataset.to_text(FakeTokenizer(True), ex)
    assert "</think>\n\n[ticket adapter] Check the tracking page." in text
    assert "<think>\n\n</think>" in text


def test_to_text_template_strips_think():
    ex = {"question": "Where is my order?", "answer": TAG + "Check the tracking page."}
    text = dataset.to_text(FakeTokenizer(False), ex)
    assert "</think>\n\n[ticket adapter] Check the tracking page." in text
    assert text.endswith("<|im_end|>\n")
    assert text.count("<think>") == 1
    assert "Where is my order?" in text


def test_held_out_not_in_training():
    assert len(dataset.HELD_OUT) == 5
    train_qs = set()
    for seed in range(5):
        train_qs |= {e["question"] for e in dataset.build_examples(seed=seed, n=240)}
    assert train_qs.isdisjoint(dataset.HELD_OUT)
