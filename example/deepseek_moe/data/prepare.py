# /// script
# requires-python = ">=3.10"
# dependencies = ["tokenizers==0.22.2"]
# ///
"""Write Tiny Shakespeare IDs with the DeepSeekMoE 16B Base tokenizer."""

import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

from tokenizers import Tokenizer


def fetch(url, digest):
    with urlopen(url, timeout=60) as source:
        contents = source.read()
    if hashlib.sha256(contents).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {url}")
    return contents


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    text = fetch(
        "https://raw.githubusercontent.com/karpathy/char-rnn/"
        "6f9487a6fe5b420b7ca9afb0d7c078e37c1d1b4e/data/tinyshakespeare/input.txt",
        "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed",
    )
    definition = fetch(
        "https://huggingface.co/deepseek-ai/deepseek-moe-16b-base/resolve/"
        "521d2bc4fb69a3f3ae565310fcc3b65f97af2580/tokenizer.json",
        "a08b02921f08548065a7b2ec13b2ffeed873231add60f9c3c7b08b04f2cc212a",
    )
    tokenizer = Tokenizer.from_buffer(definition)
    # tokenizer_config.json adds BOS (100000) and omits EOS. The raw
    # tokenizer.json has no postprocessor to add BOS automatically.
    ids = [100000, *tokenizer.encode(text.decode(), add_special_tokens=False).ids]
    encoded = "".join(f"{token}\n" for token in ids).encode()
    # Verified against AutoTokenizer at the same repository revision.
    digest = hashlib.sha256(encoded).hexdigest()
    if digest != "5cc27d9a17d022675feed6a30899ff435a10dfe5bb6a5fe2846e2481679d8ba2":
        raise ValueError(f"Unexpected SHA-256 of encoded IDs: {digest}")
    args.output.write_bytes(encoded)
    print(f"{args.output}: {len(ids)} tokens, sha256={digest}")


if __name__ == "__main__":
    main()
