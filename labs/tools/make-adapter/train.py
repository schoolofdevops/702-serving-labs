"""Train the teaching LoRA adapter `ticket-adapter` for module 7.

Run from the labs folder, on a machine with an NVIDIA GPU:

    uv run --with torch --with transformers --with peft --with accelerate --with safetensors \
        python tools/make-adapter/train.py --out m7/adapter/ticket-adapter
"""
import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dataset  # noqa: E402

PINS = HERE.parents[1] / "pins.env"


def read_pins(path=PINS):
    pins = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            pins[k.strip()] = v.strip().strip("\"'")
    return pins


def encode(tokenizer, example, max_len=256):
    """Token ids and labels for one example. Loss is on the assistant part only."""
    text = dataset.to_text(tokenizer, example)
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": example["question"]}], add_generation_prompt=True, tokenize=False)
    ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_len]
    n_prompt = len(tokenizer(prompt, add_special_tokens=False)["input_ids"]) if text.startswith(prompt) else 0
    labels = [-100] * n_prompt + ids[n_prompt:]
    return ids, labels[: len(ids)]


def batches(rows, size, pad_id, rng):
    import torch
    order = list(range(len(rows)))
    rng.shuffle(order)
    for i in range(0, len(order), size):
        chunk = [rows[j] for j in order[i:i + size]]
        width = max(len(ids) for ids, _ in chunk)
        ids = [c[0] + [pad_id] * (width - len(c[0])) for c in chunk]
        lab = [c[1] + [-100] * (width - len(c[1])) for c in chunk]
        att = [[1] * len(c[0]) + [0] * (width - len(c[0])) for c in chunk]
        yield torch.tensor(ids), torch.tensor(lab), torch.tensor(att)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        sys.exit("error: no CUDA GPU found. Run this on an NVIDIA GPU machine, or pass --device cpu (slow).")

    from peft import LoraConfig, PeftModel, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    pins = read_pins()
    model_id, revision = pins["SMALL_MODEL"], pins["SMALL_MODEL_REVISION"]
    dtype = torch.bfloat16 if args.device == "cuda" else torch.float32
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype).to(args.device)
    cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, task_type=TaskType.CAUSAL_LM,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    model = get_peft_model(base, cfg)
    model.print_trainable_parameters()

    rows = [encode(tok, e) for e in dataset.build_examples(args.seed, args.n)]
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=2e-4)
    rng = random.Random(args.seed)
    model.train()
    for epoch in range(args.epochs):
        total, steps = 0.0, 0
        for ids, lab, att in batches(rows, 8, pad_id, rng):
            ids, lab, att = ids.to(args.device), lab.to(args.device), att.to(args.device)
            with torch.autocast(args.device, dtype=torch.bfloat16, enabled=args.device == "cuda"):
                loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward()
            opt.step()
            opt.zero_grad()
            total += loss.item()
            steps += 1
        print(f"epoch {epoch + 1}/{args.epochs}  mean loss {total / steps:.4f}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    for stale in out.iterdir():  # keep only the adapter files
        if stale.name not in ("adapter_config.json", "adapter_model.safetensors"):
            stale.unlink() if stale.is_file() else None
    cfg_path = out / "adapter_config.json"
    conf = json.loads(cfg_path.read_text())
    conf["base_model_name_or_path"] = model_id  # the hub id, never a local path
    cfg_path.write_text(json.dumps(conf, indent=2) + "\n")

    # Self-check: reload base + saved adapter, answer held-out questions with the template's default thinking.
    del model, base, opt
    if args.device == "cuda":
        torch.cuda.empty_cache()
    base = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=dtype).to(args.device)
    tuned = PeftModel.from_pretrained(base, str(out)).eval()
    hits = 0
    for q in dataset.HELD_OUT:
        prompt = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=False)
        enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(args.device)
        with torch.no_grad():
            gen = tuned.generate(**enc, max_new_tokens=60, do_sample=False)
        answer = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        ok = "[ticket adapter]" in answer
        hits += ok
        print(f"Q: {q}\nA: {answer}\n   {'ok' if ok else 'MISSING TAG'}")

    for name in ("adapter_config.json", "adapter_model.safetensors"):
        f = out / name
        print(f"{name}  {f.stat().st_size} bytes  sha256 {hashlib.sha256(f.read_bytes()).hexdigest()}")
    print(f"self-check: {hits}/{len(dataset.HELD_OUT)} answers contain [ticket adapter]")
    if hits < len(dataset.HELD_OUT):
        sys.exit(1)


if __name__ == "__main__":
    main()
