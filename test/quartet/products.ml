open! Core
open! Ox
open! Fox_core

let%fox products
  ~(checkpoint : (bool[@static]))
  ~(key : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ n; k ]]))
  ~(cotangent : (Value.t[@shape [ m; n ]]))
  (input : (Value.t[@shape [ m; k ]]))
  : value:(Value.t[@shape [ m; n ]])
    * dx:(Value.t[@shape [ m; k ]])
    * dw:(Value.t[@shape [ n; k ]])
  =
  let%fox apply ~(weight : (Value.t[@shape [ n; k ]])) (x : (Value.t[@shape [ m; k ]]))
    : (Value.t[@shape [ m; n ]])
    =
    (Fox_quartet.linear [@fox]) ~key ~weight x
  in
  let apply = if checkpoint then Fox.remat apply else apply in
  let ~value, ~cotangent:(~weight:dw, dx) =
    (Fox.vjp apply [@fox]) ~weight input ~cotangents:cotangent
  in
  ~value, ~dx, ~dw
;;

let relative_error actual expected =
  let delta = ref 0. in
  let norm = ref 0. in
  Array.iter2_exn (Reference.array actual) expected ~f:(fun x y ->
    Array.iter2_exn x y ~f:(fun x y ->
      delta := !delta +. Float.square (x -. y);
      norm := !norm +. Float.square y));
  Float.sqrt (!delta /. Float.max 1. !norm)
;;

let check name actual ~expected ~tolerance =
  let error = relative_error actual expected in
  if not Float.(error <= tolerance)
  then raise_s [%message "Quartet product mismatch" (name : string) (error : float)]
;;

let () =
  let client =
    match (Sys.get_argv ()).(1) with
    | "cpu" -> Openxla.Client.cpu ()
    | "cuda" -> Openxla.Client.gpu ~memory_fraction:0.2 ()
    | mode -> invalid_arg mode
  in
  let state = Random.State.make [| 431 |] in
  let sample ~rows ~cols =
    Tensor.init Bfloat16 ~dims:[: rows; cols :] ~f:(fun _ ->
      Bfloat16.of_float (Random.State.float state 2. -. 1.))
    |> Value.of_tensor
  in
  let m = 128
  and n = 256
  and k = 128 in
  let input = sample ~rows:m ~cols:k in
  let weight = sample ~rows:n ~cols:k in
  let cotangent = sample ~rows:m ~cols:n in
  let run ~checkpoint = Fox.jit ~client ~result:`Host (products ~checkpoint) in
  let direct = run ~checkpoint:false in
  let key = Value.of_i64 #42L in
  let ~value, ~dx, ~dw = direct ~key ~weight ~cotangent input in
  let ~value:y0, ~dx:dx0, ~dw:dw0 =
    Reference.products ~key:42L ~weight ~cotangent input
  in
  (* Float32 reductions can put a value on either side of an FP4 midpoint. With the random
     stream fixed, compare each product's relative L2 error against the independently
     rounded host reference. *)
  check "forward" value ~expected:y0 ~tolerance:0.01;
  check "input" dx ~expected:dx0 ~tolerance:0.035;
  check "weight" dw ~expected:dw0 ~tolerance:0.035;
  let ~value:y1, ~dx:dx1, ~dw:dw1 = run ~checkpoint:true ~key ~weight ~cotangent input in
  check "remat forward" y1 ~expected:(Reference.array value) ~tolerance:0.;
  check "remat input" dx1 ~expected:(Reference.array dx) ~tolerance:0.;
  check "remat weight" dw1 ~expected:(Reference.array dw) ~tolerance:0.;
  let ~value:y2, ~dx:dx2, ~dw:dw2 =
    direct ~key:(Value.of_i64 #43L) ~weight ~cotangent input
  in
  check "forward with a new key" y2 ~expected:(Reference.array value) ~tolerance:0.;
  if not Float.(relative_error dx2 dx0 > 0.1 && relative_error dw2 dw0 > 0.1)
  then failwith "a fresh projection key must change both gradient estimates";
  let zero =
    Value.of_tensor
      (Tensor.init Bfloat16 ~dims:[: m; n :] ~f:(fun _ -> Bfloat16.of_float 0.))
  in
  let ~value:_, ~dx:dz, ~dw:dwz = direct ~key ~weight ~cotangent:zero input in
  let zeros rows = Array.make_matrix ~dimx:rows ~dimy:k 0. in
  check "zero gradient w.r.t. input" dz ~expected:(zeros m) ~tolerance:0.;
  check "zero gradient w.r.t. weight" dwz ~expected:(zeros n) ~tolerance:0.
;;
