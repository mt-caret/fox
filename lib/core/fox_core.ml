open! Core
module Bfloat16 = Bfloat16
module Expr = Expr
module Fox_effect = Fox_effect
module Matmul_precision = Matmul_precision
module Op = Op
module Operators_intf = Operators_intf
module Shape = Shape
module Tensor = Tensor
module Treeable = Treeable
module Treeable_intf = Treeable_intf
module Type = Type
module Value = Value
module Value_tree = Value_tree
include Handler

(* Internals exposed only for the test suite. *)
module For_testing = struct
  module Partial_value = Partial_eval.Partial_value

  let partially_apply_expr_flat inputs ~f =
    let { Partial_eval.primal_outputs; expr; checkpointed = _ } =
      Partial_eval.partially_apply_expr_flat inputs ~f
    in
    primal_outputs, expr
  ;;
end
