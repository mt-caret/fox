open! Core
open! Fox_core

module Model = struct
  type t = { x : Value.t [@shape []] } [@@deriving fox]
end

let%fox square ({ x } : Model.t) : (Value.t[@shape []]) = Value.mul x x

let () =
  let x = Value.of_float 3. in
  let eager = eval ~f:(fun () -> (Fox.grad square [@fox]) { x }) in
  let compiled = Fox.jit ~result:`Host (Fox.grad square) { x } in
  [%test_eq: float] (Value.to_float_exn eager.x) 6.;
  [%test_eq: float] (Value.to_float_exn compiled.x) 6.;
  assert (not (Fox_jit.is_device compiled.x))
;;
