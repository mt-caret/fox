(** Token routing for a mixture of experts. Use [top_k] on router logits, [dispatch] the
    input rows once, run one or more [linear] layers with the resulting expert IDs and
    [combine] the outputs in the original token order. *)

open! Core
open! Fox_core

(** Select [k] experts per token with a stable top-k over the softmax probabilities.
    Weights retain their original probability mass. Gradients flow through the selected
    probabilities, with the discrete selection treated as fixed.

    [balance] is the mean over sequences of [experts * sum_i (f_i * p_i)]. Here [f_i] is
    the fraction of assignments to expert [i] in that sequence and [p_i] its mean router
    probability. Uniform load gives one. Add this scalar to the training loss with the
    desired coefficient. Both batch and time must be nonempty.

    For Bfloat16 logits, compute the softmax and balance loss in Float32, returning
    Bfloat16 weights and a Float32 loss. *)
val%fox top_k
  :  k:(int[@static])
  -> (Value.t[@shape [ batch; time; experts ]])
  -> weights:(Value.t[@shape [ batch; time; k ]])
     * indices:(Value.t[@shape [ batch; time; k ]])
     * balance:(Value.t[@shape []])

(** Copy each input row to its [k] selected experts. [indices] contains zero-based Int64
    expert IDs. Each block of [block_size] rows has one [expert_ids] entry shared by all
    its real rows. Padding rows are zero. No assignment is dropped, even if every token
    selects the same expert. Keep [order] for [combine].

    The block count depends only on the shapes. There are at most
    [experts * (block_size - 1)] padding rows across the whole batch. Larger blocks reduce
    the number of copies of each expert matrix, at the cost of more padding. *)
val%fox dispatch
  :  experts:(int[@static])
  -> block_size:(int[@static])
  -> indices:(Value.t[@shape [ batch; time; k ]])
  -> (Value.t[@shape [ batch; time; width ]])
  -> blocks:(Value.t
            [@shape
              [ ((batch * time * k) + (experts * (block_size - 1))) / block_size
              ; block_size
              ; width
              ]])
     * expert_ids:(Value.t
                  [@shape
                    [ ((batch * time * k) + (experts * (block_size - 1))) / block_size ]])
     * order:(Value.t
             [@shape
               [ ((batch * time * k) + (experts * (block_size - 1))) / block_size
               ; block_size
               ]])

(** Apply one matrix per block. The leading axis of [weight] indexes experts. This
    implementation gathers one matrix per block before a batched matmul. Disjoint blocks
    with the same ID contribute to the same weight gradient. *)
val%fox linear
  :  expert_ids:(Value.t[@shape [ blocks ]])
  -> weight:(Value.t[@shape [ experts; inputs; outputs ]])
  -> (Value.t[@shape [ blocks; block_size; inputs ]])
  -> (Value.t[@shape [ blocks; block_size; outputs ]])

(** Experimental CUDA alternative to [linear]. Use the [blocks] and [expert_ids] from
    [dispatch ~block_size:1] together. Rows must already be sorted by expert. The
    histogram of [expert_ids] determines where each contiguous group ends. Each expert
    matrix is stored once, even for an expert selected by every token. The CUDA jit can
    tile Bfloat16 weight gradients for 8 or 64 experts when [inputs] is a multiple of 128,
    [outputs] is a multiple of 64 and all offsets fit in signed 32 bits. Other shapes use
    the standard OpenXLA grouped product. Requires a CUDA jit, compute capability 8.0 or
    later and Float32 or Bfloat16 matrices. *)
val%fox ragged_linear
  :  expert_ids:(Value.t[@shape [ rows ]])
  -> weight:(Value.t[@shape [ experts; inputs; outputs ]])
  -> (Value.t[@shape [ rows; 1; inputs ]])
  -> (Value.t[@shape [ rows; 1; outputs ]])

(** Undo [dispatch] with its unmodified [order], discard padding and sum the [k] weighted
    expert outputs per token. Use row-wise operations on each block so padding cannot
    affect the real rows. *)
val%fox combine
  :  weights:(Value.t[@shape [ batch; time; k ]])
  -> order:(Value.t[@shape [ blocks; block_size ]])
  -> (Value.t[@shape [ blocks; block_size; outputs ]])
  -> (Value.t[@shape [ batch; time; outputs ]])
