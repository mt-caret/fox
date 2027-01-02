# Working on Fox

## Tensor functions

- Define reusable tensor computations with `let%fox` and expose them with
  `val%fox` in the interface. Give tensor inputs and results `[@shape ...]`
  contracts. Reuse dimension names to express relationships between arguments.
  Use `[@shape []]` for scalars and a named prefix for arbitrary leading axes.
- Label arguments of the same type by role, especially where swapping them
  would silently change the result. For tuples with multiple fields of the
  same type, label those fields in the type, value and destructuring pattern.
  For example, use `~values, ~indices` for the result of `Value.top_k`.
  Both `let%fox` and `val%fox` support labelled arguments and tuple fields.
- Use `[@static]` for configuration fixed before tracing. Keep weights, batches,
  random masks and changing scalars explicit inputs. If optional static
  arguments need a positional argument to resolve defaults, use a static `()`.
- Keep descriptors public so callers can pass them to `Fox.jit`, `Fox.grad` or
  `Fox.vjp`. Use `(f [@fox])` at the call site for ordinary application.
  See [the layer interfaces](lib/nn/fox_nn.mli) and [GPT](example/gpt/model.ml).
- Use ordinary OCaml functions for host I/O, initialization and resource
  management. Keep the primitive implementation in `fox.core` independent of
  the higher-level `fox` library.

## Pattern matching

- Enumerate the constructors of closed variants, including those that currently
  share a result. A new constructor should prompt a decision at each match.
  Group cases with or-patterns. Use `_` for an unused payload, as in
  `Matmul _`. A catch-all variable or a wildcard for a whole variant hides
  new cases, including inside tuples.
- When several decisions use the same classification, define one exhaustive
  helper and match on its result. For example, `Op.checkpoint` determines
  whether to save a product and whether the backward pass shares its forward
  computation.
- Keep fallbacks where the set is genuinely open, such as unhandled effects,
  or where the remaining cases are values such as unrecognized input strings.

## Tests

- Prefer `let%expect_test` for examples with deterministic results. Show what
  the caller observes with `print_s [%sexp (result : Value.t)]` or
  `print_s [%message (loss : Value.t) (gradient : Value.t)]`. Keep the
  `[%expect]` block close to the call so the example doubles as documentation.
  When a test covers several cases, put a separate `[%expect]` after each
  case. This makes it clear which call wrote each line to stdout.
- For expected exceptions, open `Expect_test_helpers_core` and call
  `require_does_raise (fun () -> ...)`. Record the full diagnostic, including
  the exception and any shape or argument information. Avoid catching errors
  just to check for a substring. Use `~hide_positions:true` for unstable
  source locations and sanitize only the parts that vary between runs.
- Keep property checks, tolerance comparisons and resource bounds where
  individual outputs would be noisy or uninformative. Show enough context
  to reproduce a failure.
- Read the generated diff before running `dune promote`. Check the output
  against the intended behavior and rerun the test after promotion.

## OpenXLA

Keep binding and Fox changes in the same PR. The binding packages live in
`openxla/`. Only `openxla/vendor/openxla` is a submodule. Use the local
packages when updating locks. Rebuild the adapter after editing native code
and run both projects' tests from this workspace.

## Style and checks

Use the existing Jane Street conventions, including `open! Core` or `open! Base`,
`ppx_jane` and OCamlformat. In implementations and interfaces that use Ox,
put `open! Ox` alongside the other top-level opens. Use the names it brings
into scope, such as `I64.of_int` and `F32.box`. Use `open! Ox_kernel` in
installable libraries that support bytecode toplevels. Loading `Ox` there
fails its native runtime check, even when a library only uses scalar types.

After using `tools/build-openxla`, set `OPENXLA_CI_INPUTS=1` and
`OPENXLA_LIBRARY="$PWD/openxla/ci-inputs/libopenxla.so"` as described in
[the build instructions](README.md#openxla-runtime).
Run `dune build @default @install @runtest @fmt`.
For changes to device execution, run `dune build @runtest-gpu --force` when a
CUDA runtime is available.
