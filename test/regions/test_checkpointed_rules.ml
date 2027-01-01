open! Core
open! Fox_core

let scalar x = Value.of_float x
let vector xs = Value.of_tensor (Tensor.of_list Float xs)

let%expect_test "unused scan stack cotangents stay scalar in the closure" =
  let%fox layer ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
    : carry:(Value.t[@shape []]) * output:(Value.t[@shape [ 1024 ]])
    =
    ~carry:(Value.add carry input), ~output:(Value.broadcast carry ~dims:[: 1024 :])
  in
  let%fox f (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let ~carry, ~outputs:_ = Fox.Control.scan layer ~init:x (vector [ 2.; 3.; 4.; 5. ]) in
    carry
  in
  let trace = Fox.Fn.trace (Fox.grad f) ~in_tree_def:(Value.tree_def ~dims:[::]) in
  let captures =
    Map.data trace.consts
    |> List.map ~f:Value.dims
    |> List.filter ~f:(fun dims -> not (Iarray.is_empty dims))
  in
  print_s [%message (captures : int iarray list)];
  [%expect {| (captures ((4))) |}];
  print_s
    [%sexp (Fox.jit ~result:`Host (Fox.grad f) (scalar 2.) |> Value.to_float_exn : float)];
  [%expect {| 1 |}]
;;

let%expect_test "a deferred custom rule joins the replay barrier of its caller" =
  let%fox identity (x : (Value.t[@shape []])) : (Value.t[@shape []]) = x in
  let%fox square (x : (Value.t[@shape []])) : (Value.t[@shape []]) = Value.mul x x in
  let%fox push
    ~(input : (Value.t[@shape []]))
    ~(primal : (Value.t[@shape []]))
    ~(tangent : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    let _ = input, primal in
    Value.mul (scalar 3.) tangent
  in
  let custom_square = Fox.custom_jvp square ~tangent:push in
  let%fox forward (x : (Value.t[@shape []]))
    : value:(Value.t[@shape []]) * residuals:(Value.t[@shape []])
    =
    ~value:x, ~residuals:x
  in
  let%fox backward
    ~(residuals : (Value.t[@shape []]))
    ~(cotangents : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Value.mul cotangents ((custom_square [@fox]) residuals)
  in
  let call = Fox.custom_vjp identity ~residuals:Fox.Spec.scalar ~forward ~backward in
  let%fox scanned (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let%fox layer ~(carry : (Value.t[@shape []])) ~(input : (Value.t[@shape []]))
      : carry:(Value.t[@shape []]) * output:unit
      =
      ~carry:((call [@fox]) (Value.add carry input)), ~output:()
    in
    let ~carry, ~outputs:() =
      Fox.Control.scan (Fox.remat layer) ~init:x (vector [ 0. ])
    in
    carry
  in
  let gradient = Fox.grad scanned in
  let trace = Fox.Fn.trace gradient ~in_tree_def:(Value.tree_def ~dims:[::]) in
  List.iter trace.regions ~f:(fun r ->
    match r.body with
    | Cond _ -> failwith "expected a scan"
    | Scan { reverse = false; _ } -> ()
    | Scan { steps = _; reverse = true; carry = _; items = _; body } ->
      let products =
        List.filter_map body.equations ~f:(fun { var; op } ->
          match op with
          | Binary (Mul, _, _) -> Some (Map.find body.replay_blocks var)
          | _ -> None)
      in
      print_s [%message (products : int option list)]);
  [%expect {| (products ((0) (0))) |}];
  let ~value, ~gradient =
    Fox.jit ~result:`Host (Fox.grad_and_value gradient) (scalar 2.)
  in
  print_s
    [%message
      ""
        ~first:(Value.to_float_exn value : float)
        ~second:(Value.to_float_exn gradient : float)];
  [%expect {| ((first 4) (second 3)) |}]
;;
