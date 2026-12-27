# Working on Fox

## Tensor functions

- Define reusable tensor computations with `let%fox` and expose them with
  `val%fox` in the interface. Give tensor inputs and results `[@shape ...]`
  contracts. Reuse dimension names to express relationships between arguments.
  Use `[@shape []]` for scalars and a named prefix for arbitrary leading axes.
- Use `[@static]` for configuration fixed before tracing. Keep weights, batches,
  random masks and changing scalars explicit inputs. If optional static
  arguments need a positional argument to resolve defaults, use a static `()`.
- Keep descriptors public so callers can pass them to `Fox.jit`, `Fox.grad` or
  `Fox.vjp`. Use `(f [@fox])` at the call site for ordinary application.
  See [the layer interfaces](lib/nn/fox_nn.mli) and [GPT](example/gpt/model.ml).
- Use ordinary OCaml functions for host I/O, initialization and resource
  management. Keep the primitive implementation in `fox.core` independent of
  the higher-level `fox` library.

## Style and checks

Use the existing Jane Street conventions, including `open! Core` or `open! Base`,
`ppx_jane` and OCamlformat. Run `dune build @default @install @runtest @fmt`.
For changes to device execution, run `dune build @runtest-gpu --force` when a
CUDA runtime is available. Review expect-test diffs before promoting them.
