(** Several next-token targets share a causal prediction at each position. *)

open! Core
open! Ox
open! Fox_core

(** FineWeb marks the first token of each document with this raw GPT-2 ID. *)
val bos : int

(** Marker positions only. Each row also starts a new history implicitly. *)
val%fox document_starts
  :  (Value.t[@shape [ batch; time ]])
  -> (Value.t[@shape [ batch; time ]])

(** One row per accumulation round. [step] starts at one. After the second stage only the
    immediate next token has a nonzero weight. *)
val schedule : count:int -> step:int -> steps:int -> Value.t

(** Targets are already shifted one position. Keep the same sequence length and mask out
    additional labels beyond the window or across a document boundary. [inputs] contains
    original GPT-2 token IDs. *)
val%fox align
  :  inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> schedule:(Value.t[@shape [ 3 ]])
  -> labels:(Value.t[@shape [ batch; time; 3 ]])
     * weights:(Value.t[@shape [ batch; time; 3 ]])

(** Like [align] for full-vocabulary packed training. Both inputs and targets are raw
    FineWeb IDs. Exclude BOS itself as a label at every horizon, including the last
    lookahead. Replace all unscored labels by the valid index zero. *)
val%fox within_documents
  :  inputs:(Value.t[@shape [ batch; time ]])
  -> targets:(Value.t[@shape [ batch; time ]])
  -> schedule:(Value.t[@shape [ 3 ]])
  -> labels:(Value.t[@shape [ batch; time; 3 ]])
     * weights:(Value.t[@shape [ batch; time; 3 ]])
