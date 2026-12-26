"""Send one completion request: the standing instruction first, then your question.

  uv run python m5/send.py --question "Where is my refund?" --max-tokens 4

The standing instruction is the same text every time, so every request starts with the same beginning.
The endpoint is read from --url (default http://localhost:8000).
"""
import argparse
import json
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build_prompt(question: str, instruction_file: Path = HERE / "standing-instruction.txt") -> str:
    return instruction_file.read_text().strip() + " " + question.strip()


def send(url: str, prompt: str, max_tokens: int) -> dict:
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/completions", method="POST",
        data=json.dumps({"model": "small", "prompt": prompt, "max_tokens": max_tokens}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.load(r)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--question", required=True)
    p.add_argument("--max-tokens", type=int, default=4)
    p.add_argument("--url", default="http://localhost:8000")
    args = p.parse_args()
    out = send(args.url, build_prompt(args.question), args.max_tokens)
    u = out["usage"]
    print(f"prompt tokens {u['prompt_tokens']}, completion tokens {u['completion_tokens']}")
    print("text:", out["choices"][0]["text"].strip()[:120])


if __name__ == "__main__":
    main()
