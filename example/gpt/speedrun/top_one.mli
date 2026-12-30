(** Dropless top-one feed-forward block. One softmax probability multiplies each selected
    expert's output without renormalization. Only the auxiliary scalar depends on other
    tokens, so validation can discard it. *)

open! Core
open! Ox
open! Fox_core

(** Select the first expert on ties. [balance] measures the aggregate load in this
    microbatch, with unit value for a uniform distribution of assignments. *)
val%fox route
  :  (Value.t[@shape [ batch; time; experts ]])
  -> weights:(Value.t[@shape [ batch; time; 1 ]])
     * indices:(Value.t[@shape [ batch; time; 1 ]])
     * balance:(Value.t[@shape []])

(** Each bank contains all expert matrices in a common orientation. The [ragged] path uses
    CUDA grouped products on sorted tokens. The small reference path gathers the chosen
    matrix for every token. *)
val%fox apply
  :  ragged:(bool[@static])
  -> router:(Value.t[@shape [ experts; width ]])
  -> up:(Value.t[@shape [ experts; hidden; width ]])
  -> down:(Value.t[@shape [ experts; hidden; width ]])
  -> (Value.t[@shape [ batch; time; width ]])
  -> delta:(Value.t[@shape [ batch; time; width ]]) * balance:(Value.t[@shape []])
