"""Lower the small Fox example to a torch.fx graph, including its gradient."""

import json
import sys

import torch


def lower(program):
    graph = torch.fx.Graph()
    x = graph.placeholder(program["parameters"][0])
    inputs = {program["parameters"][0]: x}

    def read(a):
        if isinstance(a, str):
            return inputs[a]
        if isinstance(a, list):
            return tuple(a)
        return graph.call_method("new_full", (x, (), a))

    for key, value in program["constants"].items():
        inputs[key] = read(value)
    supported = {
        "add": torch.add,
        "mul": torch.mul,
        "matmul": torch.matmul,
        "sum": torch.sum,
        "broadcast": torch.broadcast_to,
        "reshape": torch.reshape,
        "transpose": torch.t,
    }
    for name, op, *args in program["ops"]:
        inputs[name] = graph.call_function(supported[op], tuple(map(read, args)))
    graph.output(tuple(map(read, program["results"])))
    graph.lint()
    return torch.fx.GraphModule({}, graph)


if __name__ == "__main__":
    torch.set_float32_matmul_precision("highest")
    module = lower(json.load(sys.stdin))
    x = torch.arange(1, 5, dtype=torch.float32, device="cuda").view(2, 2)
    compiled = torch.compile(module, fullgraph=True)
    for i in range(2):
        x[0, 0] = 1 + i
        loss, grad = compiled(x)

        def expected_loss(m):
            return ((m @ m.T) ** 2).sum()

        torch.testing.assert_close(loss, expected_loss(x))
        torch.testing.assert_close(grad, torch.func.grad(expected_loss)(x))
        print("compiled", loss, grad, file=sys.stderr)
    exported = torch.export.export(module, (x,))
    with torch.no_grad():
        print(torch._inductor.aot_compile(exported.module(), (x,)))
