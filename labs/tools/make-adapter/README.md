# make-adapter

Trains the small LoRA adapter that the optional section of module 7 loads as `ticket-adapter`.

## What the adapter is for

The lab shows that a vLLM or SGLang server can load a LoRA adapter next to the base model and serve it
by name. To see that the adapter is really being used, the lab needs an answer that only the adapter would
produce. This adapter teaches `Qwen/Qwen3-0.6B` to answer customer-support questions (orders, delivery,
billing, refunds, returns, account) in one short sentence that starts with `[ticket adapter]`. The lab case
checks for that text. The base model and revision come from `labs/pins.env`.

The adapter also teaches the model to skip its thinking step, so the tag shows up in the reply whether or
not the request switches thinking off.

## Train it

You need an NVIDIA GPU (a 24 GB card is plenty) and `uv`. From the `labs` folder:

```bash
uv run --with torch --with transformers --with peft --with accelerate --with safetensors \
  python tools/make-adapter/train.py --out m7/adapter/ticket-adapter
```

It trains for 3 epochs on 240 generated examples, which takes a few minutes, plus the model download on the
first run. Only `adapter_config.json` and `adapter_model.safetensors` are written to `--out`. Your clone
already holds a trained copy in that folder, and `ADAPTER_PATH` in `pins.env` points at it, so you only need
to train when you want to change the adapter.

Options: `--epochs`, `--n` (number of examples), `--seed`, and `--device`. The default device is `cuda`; the
script stops with a one-line message if there is no GPU. `--device cpu` works but is slow.

## What the self-check proves

After training, the script reloads the base model and the saved adapter, asks 5 questions that are not in
the training data, and prints the answers. It exits with an error if fewer than 5 of 5 answers contain
`[ticket adapter]`. That shows the saved files load and change the model's behaviour.

It does not show that the answers are correct or useful, that the model has learned customer support, or
that it generalises beyond this phrasing. This is a teaching adapter, not a product, and no quality or
benchmark claim is made for it.

## Tests

```bash
uv run pytest -q tools/make-adapter
```

These cover the dataset only (no model, no GPU).
