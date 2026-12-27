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

let () =
  let vector xs = Tensor.of_list Float xs |> Value.of_tensor in
  let weight = Tensor.of_list2_exn Float [ [ 2. ]; [ 3. ] ] |> Value.of_tensor in
  let project = Fox.jit ~result:`Host (Fox_nn.linear ()) in
  let x = vector [ 1.; 2. ] in
  let projected = project ~weight ~bias:(vector [ 1. ]) x in
  let targets = vector [ 6. ] in
  let gradient = Fox.jit ~result:`Host (Fox.grad Fox_loss.mse) in
  let ~targets:dt, dx = gradient ~targets projected in
  let component v = Tensor.get_exn Float (Value.to_tensor_exn v) [: 0 :] in
  [%test_eq: float] (component dx) 6.;
  [%test_eq: float] (component dt) (-6.)
;;
