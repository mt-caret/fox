"""Optional CPU reference for the pinned tinygpt1m example. No network access."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F


def read_file(path, expected):
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"expected the pinned tinygpt1m file at {path}")
    return data


def read_weights(directory):
    config = read_file(
        directory / "config.json",
        "2f423ba56ac3bf99072278e1f37ed43b29b6d5aced3fbd8b65d64ea26e96dee4",
    )
    data = read_file(
        directory / "model.safetensors",
        "11351a8cdf2089ac3af28b425b3dc1ec1f00f0936b9084b8657f45afff351381",
    )
    end = 8 + int.from_bytes(data[:8], "little")
    weights = {}
    for name, entry in json.loads(data[8:end]).items():
        if name == "__metadata__":
            continue
        start, stop = entry["data_offsets"]
        if entry["dtype"] != "F32":
            raise ValueError(name)
        chunk = bytearray(data[end + start : end + stop])
        weights[name] = torch.frombuffer(chunk, dtype=torch.float32).view(entry["shape"])
    return json.loads(config), weights


@torch.inference_mode()
def reference(c, weights, ids):
    """Independent, full causal recomputation with explicit repeats of KV heads."""
    n = len(ids)
    depth = c["head_dim"]
    repeats = c["num_attention_heads"] // c["num_key_value_heads"]
    theta = c["rope_parameters"]["rope_theta"]
    phase = torch.outer(torch.arange(n), theta ** (-torch.arange(0, depth, 2) / depth))
    cos, sin = phase.cos(), phase.sin()

    def rotate(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((a * cos - b * sin, b * cos + a * sin), dim=-1)

    def norm(x, name):
        return F.rms_norm(x, [c["hidden_size"]], weights[name], c["rms_norm_eps"])

    x = weights["model.embed_tokens.weight"][torch.tensor(ids)]
    for i in range(c["num_hidden_layers"]):
        root = f"model.layers.{i}."
        y = norm(x, root + "input_layernorm.weight")

        def heads(projection):
            w = weights[root + f"self_attn.{projection}_proj.weight"]
            return F.linear(y, w).reshape(n, -1, depth).transpose(0, 1)

        q = rotate(heads("q"))
        k = rotate(heads("k")).repeat_interleave(repeats, 0)
        v = heads("v").repeat_interleave(repeats, 0)
        attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + F.linear(
            attended.transpose(0, 1).reshape(n, -1),
            weights[root + "self_attn.o_proj.weight"],
        )
        y = norm(x, root + "post_attention_layernorm.weight")
        gate = F.silu(F.linear(y, weights[root + "mlp.gate_proj.weight"]))
        up = F.linear(y, weights[root + "mlp.up_proj.weight"])
        x = x + F.linear(gate * up, weights[root + "mlp.down_proj.weight"])
    return F.linear(norm(x, "model.norm.weight"), weights["lm_head.weight"])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    config, weights = read_weights(args.directory)
    torch.set_num_threads(1)

    def fox(ids, *options):
        prompt = ",".join(map(str, ids))
        return subprocess.check_output(
            [args.executable.resolve(), args.directory, "-prompt", prompt, *options],
            text=True,
        )

    n = config["max_position_embeddings"]
    ids = [config["bos_token_id"], 0] + [
        (i * 1237) % config["vocab_size"] for i in range(2, n)
    ]
    expected = reference(config, weights, ids)
    observed = json.loads(fox(ids, "-scores"))
    full = torch.tensor(observed["full"]).reshape_as(expected)
    cached = torch.tensor(observed["cached"]).reshape_as(expected)
    for mode, actual in (("full", full), ("cached", cached)):
        torch.testing.assert_close(actual, expected, atol=1e-4, rtol=0)
        error = (actual - expected).abs().max().item()
        print(f"{mode} positions={n} logits={actual.numel()} max_abs_error={error:.8g}")

    torch.testing.assert_close(cached, full, atol=1e-4, rtol=0)
    gap = (full - cached).abs().max().item()
    print(f"full versus cached max_abs_error={gap:.8g}")

    prompt = ids[:5]
    tokens = prompt.copy()
    for _ in range(8):
        tokens.append(reference(config, weights, tokens)[-1].argmax().item())
    actual = list(map(int, fox(prompt, "-generate", "8").split(",")))
    if actual != tokens[len(prompt) :]:
        raise ValueError(f"expected {tokens[len(prompt):]}, got {actual}")
    print(f"greedy prompt={len(prompt)} generated={len(actual)}")


if __name__ == "__main__":
    main()
