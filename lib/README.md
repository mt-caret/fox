# Training libraries

Add the libraries you need to your Dune `libraries` field. Each works with
`Fox_core.Value` and can be used without Torch. Use `(pps ppx_jane fox.ppx)`
for the checked shape declarations in the example below.

| Library | API |
| --- | --- |
| [fox.nn](nn/fox_nn.mli) | Linear projections, embeddings, layer normalization, attention and activations |
| [fox.loss](loss/fox_loss.mli) | Dense and sparse classification, binary cross-entropy and squared error |
| [fox.random](random/fox_random.mli) | Splittable keys, Gaussian and Xavier initialization, dropout |
| [fox.optim](optim/fox_optim.mli) | SGD, Adam, AdamW, global gradient clipping and cosine decay |
| [fox.checkpoint](checkpoint/fox_checkpoint.mli) | Atomic snapshots of parameter and optimizer trees |

## A classifier with dropout

```ocaml
open! Core
open! Fox_core

let rate = 0.1
let key = Fox_random.key 42
let init_key, training_key = Fox_random.split key
let weight =
  Fox_random.xavier_normal ~type_:Float32 ~fan_in:128 ~fan_out:10 init_key
;;

let mask ~step =
  Fox_random.fold_in training_key step
  |> Fox_random.dropout_mask ~rate ~dims:[: 32; 128 :]
;;

module Batch = struct
  type t =
    { x : Value.t [@shape [ batch; inputs ]]
    ; mask : Value.t [@shape [ batch; inputs ]]
    ; labels : Value.t [@shape [ batch ]]
    }
  [@@deriving fox]
end

let%fox objective
  ({ x; mask; labels } : Batch.t)
  (weight : (Value.t[@shape [ inputs; classes ]]))
  : (Value.t[@shape []])
  =
  Fox_random.dropout ~rate ~mask x
  |> Fox_nn.linear ~precision:`Highest ~weight
  |> Fox_loss.Sparse.cross_entropy ~targets:labels
;;
```

This takes float32 features of shape `[32; 128]` and Int64 labels of shape
`[32]`. Create the mask on the host and pass it as a JIT input each step.
Sampling inside a cached trace would reuse one mask. Skip dropout at
inference time.

`Fox_nn.linear` treats every leading axis as part of the row count. For
example, it reshapes a `[8; 64; 384]` input into `[512; 384]`, multiplies it
by the shared weight matrix once and restores the batch and sequence axes.
Attention still uses separate products for each head. Both layers accept
the same optional precision request as `Value.matmul`.

## Training state

Use `Fox_optim.Make (Params)` with a tree of floating-point parameters of
one precision. Call `init` once to pair the parameters with zero moments.
Pass the state, learning rate and bias corrections as JIT inputs. Each
update returns a new state that can replace a donated input. The
[example runner](../example/run_training.ml) shows the full loop.

To resume, save the state with its completed step count and seed. On load,
pass a template tree as `~like` so the loader can validate field names,
shapes and types. Restored leaves are fresh host tensors. Reuse the same
model configuration, data order, optimizer settings and seed. For a
completed count of `n`, the next zero-based schedule and mask index is
`n`, and the next Adam correction step is `n + 1`.
