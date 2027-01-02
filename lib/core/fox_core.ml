open! Core
module Bfloat16 = Bfloat16
module Expr = Expr
module Fox_effect = Fox_effect
module Matmul_precision = Matmul_precision
module Mesh = Mesh
module Sharding = Sharding
module Op = Op
module Operators_intf = Operators_intf
module Shape = Shape
module Tensor = Tensor
module Treeable = Treeable
module Treeable_intf = Treeable_intf
module Type = Type
module Value = Value
module Value_tree = Value_tree

module Primitive = struct
  include Primitive

  (** The eager implementation receives its operands in declaration order. *)
  let eager = Tensor.Private.primitive_backend

  (** Stage or evaluate one application. Pass every changing value explicitly and wrap
      this low-level function in a shaped [let%fox] descriptor for callers. *)
  let call declaration ~static ~operands =
    Value.For_backend.custom ~primitive:(apply declaration static) ~operands
  ;;
end

include Handler

(* Shared with the separately linked JIT and Torch backends. *)
module Private = struct
  module Control_flow = Control_flow
  module Derivatives = Derivatives
  module Splitmix64 = Splitmix64
end

(* Internals exposed only for the test suite. *)
module For_testing = struct
  module Partial_value = Partial_eval.Partial_value

  let partially_apply_expr_flat inputs ~f =
    let%tydi { primal_outputs; expr; blocks } =
      Partial_eval.partially_apply_expr_flat inputs ~f
    in
    let expr = Expr.without_regions_exn expr in
    (* Unlike a linearization, the plain expression returned here must work with
       [eval_expr] without a checkpoint context. *)
    let expr =
      match Map.is_empty blocks with
      | true -> expr
      | false -> Expr.map expr ~f:(Partial_eval.materializer ())
    in
    primal_outputs, expr
  ;;
end
