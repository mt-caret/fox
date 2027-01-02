# Define a Fox primitive

Use a primitive when you need a new backend implementation, such as a
fused GPU kernel. If existing tensor operations already express the
computation efficiently, use a `let%fox` function to reuse their shape
checks and derivatives.

## Try it in a separate project

This example squares a scalar. Its eager implementation uses `Tensor.mul`.
Its compiled implementation emits an OpenXLA multiply. Fox uses the
pushforward to derive the gradient.

With Fox installed, put `(lang dune 3.20)` in `dune-project` and the
following stanza in `dune`.

```dune
(executable
 (name square)
 (libraries core fox fox.jit openxla)
 (preprocess (pps ppx_jane fox.ppx)))
```

Save this as `square.ml`.

```ocaml
open! Core
open! Fox

let square_op =
  let infer () = function
    | [: { Shape.type_ = T Float; _ } as x :] -> Ok x
    | _ -> Or_error.error_string "square expects one Float tensor"
  in
  Primitive.declare
    ~name:"square"
    (module Unit)
    ~infer
    [: Implements (Primitive.eager, fun () xs -> Tensor.mul xs.:(0) xs.:(0))
     ; Implements
         ( Fox_jit.Primitive.backend
         , fun () { operands; _ } -> Openxla.Op.mul operands.:(0) operands.:(0) )
     ; Primitive.jvp (fun () ~operands ~primal:_ ~tangents ->
         let x = operands.:(0) in
         Value.mul (Value.add x x) (Option.value_exn tangents.:(0)))
    :]
;;

let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
  Primitive.call square_op ~static:() ~operands:[: x :]
;;

let () =
  let x = Value.of_float 3. in
  let y = eval ~f:(fun () -> (square [@fox]) x) in
  let dy = jit ~result:`Host (grad square) x in
  let value = Value.to_float_exn y in
  let derivative = Value.to_float_exn dy in
  print_s [%message (value : float) (derivative : float)]
;;
```

`dune exec ./square.exe` prints `((value 9) (derivative 6))`. The shape
rule checks arity and dtype before either implementation indexes its inputs.
The wrapper restricts this example to scalars. The primitive itself accepts
a Float tensor of any rank and preserves its shape.

## Declarations, operands and tracing

Use [Fox.Primitive.declare](core/primitive.mli) for a pure operation that returns
one tensor. Create the declaration once outside the traced function. Its static
parameters participate in the JIT cache key. Here `(module Unit)` and
`~static:()` indicate that there are no options. Pass changing tensors through
`~operands` and give the public wrapper a `let%fox` shape signature.

A cached `jit` call can skip tracing altogether. Changing a reference
captured by the function will then leave the compiled operation unchanged.
Build a fresh jitted function for each static configuration, or request
`~retrace:true` to read that configuration on every call.

The [two-input example](../test/primitives/test_primitive.ml) supplies a shape
rule and separate eager and OpenXLA implementations. The
[Torch example](../test/primitives/test_primitive_torch.ml) uses the optional
Torch backend from `fox.torch` and `torch`. Return the result on the
requested device, even for an operation with no operands. A call requires
an implementation for the selected backend.

A portable OpenXLA implementation can ignore `context.target`. If a
lowering uses a device-specific kernel, match the target explicitly.
Fox recognizes CPU and CUDA. For every other platform, the variant
`` `Plugin name `` carries the name reported by PJRT. Use standard XLA
operations as a fallback when possible, or reject unsupported targets
before building the kernel.

Fox checks operand shapes before dispatch and compares the backend result
with the inferred shape and dtype. Two declarations with the same name are
distinct. Use `Primitive.matches` to recover a declaration's static options
when inspecting a trace. Keep those options immutable and include every
choice affecting the result in their comparison and hash.

Implementations must be safe to replay. Give keyed randomness an explicit
key operand. Use Fox's existing control flow and collectives for work that
depends on regions or other replicas.

## Derivatives

For differentiation, provide [a pushforward or a pullback](../test/primitives/test_primitive_ad.ml)
alongside the backend implementations. A `Primitive.jvp` rule gets the inputs,
result and one optional direction per operand. Give it a linear expression in
the directions so Fox can transpose it. With only a `Primitive.vjp` rule the
operation supports reverse mode. With both rules, reverse mode uses the
explicit pullback. The pullback receives a mask of active inputs and returns
one optional gradient per operand, in order. Repeated inputs get a separate
slot per occurrence. Fox sums their gradients.

A discrete value, a captured constant and a stopped gradient have no active
direction. Passing a zero tensor as the direction of a floating input still
asks for its derivative. Fox invokes the rule for `square` only when its
single operand is active, so the tangent is always present.

With a pushforward alone, Fox must know how to transpose every operation
that depends on a tangent. A nested primitive can compute a coefficient
from the primal inputs. If it consumes a tangent, supply an explicit
pullback for the enclosing primitive as well.

## Examples in the library

- [Quartet](quartet/fox_quartet.ml) takes an explicit random key and supplies
  a reverse rule for quantized products.
- [Grouped attention](nn/grouped_attention.ml) uses shared products so that
  the backward calculation can reuse forward statistics.
- [Layer normalization](nn/layer_norm_kernel.ml) can add an existing gradient
  contribution inside its pullback.
- [Losses](jit/loss_primitives.ml) demonstrate how to expose a lowering to
  the compiler while keeping static parameters typed.

See [the declaration interface](core/primitive.mli) for replay costs,
[the public helpers](core/fox_core.ml) for calls and derivatives, and
[the lowering context](jit/fox_jit.mli) for target capabilities, capacity
checks and storage reuse.
