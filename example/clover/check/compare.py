"""Compare the parity executable's output with the upstream CloverLM implementation."""

import argparse
import sys
from pathlib import Path

import torch


def read_tensors():
    result = {}
    for line in sys.stdin:
        name, shape, *values = line.split()
        dims = [int(n) for n in shape[1:-1].split(",") if n]
        result[name] = torch.tensor([float(x) for x in values]).reshape(dims)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path, help="local IST-DASLab/CloverLM checkout")
    args = parser.parse_args()
    sys.path.insert(0, str(args.checkout / "src"))
    from models.transformer import Transformer

    torch.set_num_threads(1)
    model = Transformer(
        vocab_size=16,
        num_blocks=2,
        heads=4,
        d_head=4,
        ratio=2,
        backend="pytorch",
        quartet=False,
    )
    names = {"embedding": "emb.weight", "final_gain": "out_norm.weight"}
    for i in range(model.num_blocks):
        for name, path in {
            "query": "mhsa.lq.weight",
            "key": "mhsa.lk.weight",
            "value": "mhsa.lv.weight",
            "project": "mhsa.lo.weight",
            "scale": "mhsa.scale",
            "attention_gain": "out_att_norm.weight",
            "up": "mlp.l1.0.weight",
            "down": "mlp.l2.weight",
            "mlp_gain": "out_mlp_norm.weight",
        }.items():
            names[f"{i}.{name}"] = f"blocks.{i}.{path}"

    data = read_tensors()
    params = dict(model.named_parameters())
    if set(params) != set(names.values()):
        raise ValueError("The reference parameter structure changed.")
    with torch.no_grad():
        for name, path in names.items():
            weight = data.pop(f"param.{name}")
            if params[path].shape != weight.shape:
                raise ValueError(f"Invalid shape for {name}: {weight.shape}")
            params[path].copy_(weight)

    batch = torch.tensor([[0, 2, 1, 0, 4, 5], [13, 6, 3, 8, 3, 15]])
    logits = model(batch[:, :-1])
    loss = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), batch[:, 1:].flatten()
    )
    loss.backward()

    def compare(name, reference):
        actual = data.pop(name)
        expected = reference.detach()
        torch.testing.assert_close(
            actual, expected, rtol=2e-4, atol=2e-6, msg=lambda s: f"{name}: {s}"
        )
        return (actual - expected).abs().max().item()

    print(f"logits max abs error {compare('logits', logits):.3g}")
    print(f"loss {loss.item():.8f}, abs error {compare('loss', loss):.3g}")
    errors = [compare(f"grad.{k}", params[p].grad) for k, p in names.items()]
    print(f"{len(errors)} gradient tensors, max abs error {max(errors):.3g}")
    if data:
        raise ValueError(f"Unexpected Fox tensors: {sorted(data)}")


if __name__ == "__main__":
    main()
