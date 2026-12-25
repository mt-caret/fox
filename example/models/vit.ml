open! Core
open! Fox_core

let patchify images =
  match Value.dims images with
  | [: batch; 4; 4; 3 :] ->
    (* Group the two patch coordinates before the two pixel coordinates. Each token then
       contains four RGB pixels in row-major order. *)
    Value.reshape images ~dims:[: batch; 2; 2; 2; 2; 3 :]
    |> Value.permute ~axes:[: 0; 1; 3; 2; 4; 5 :]
    |> Value.reshape ~dims:[: batch; 4; 12 :]
  | dims -> raise_s [%message "ViT expects a batch of 4×4 RGB images" (dims : int iarray)]
;;

let forward images =
  let width = 8 in
  let patches = patchify images |> Layers.linear ~seed:1 ~width in
  let batch = (Value.dims patches).:(0) in
  let cls =
    Layers.weight ~seed:3 [: 1; 1; width :] |> Value.broadcast ~dims:[: batch; 1; width :]
  in
  let tokens = Value.concat [ cls; patches ] ~dim:1 in
  let positions =
    Layers.weight ~seed:4 [: 1; 5; width :] |> Value.broadcast ~dims:(Value.dims tokens)
  in
  Value.add tokens positions
  |> Layers.block ~seed:5 ~heads:2
  |> Layers.norm ~seed:31
  |> Value.slice ~dim:1 ~start:0 ~stop:1
  |> Value.reshape ~dims:[: batch; width :]
  |> Layers.linear ~seed:33 ~width:3
;;

(* Red and green ramps with a blue diagonal, then the same image transposed. *)
let input =
  Tensor.init Float ~dims:[: 2; 4; 4; 3 :] ~f:(fun index ->
    let row, col =
      match index.:(0) with
      | 0 -> index.:(1), index.:(2)
      | _ -> index.:(2), index.:(1)
    in
    let ramp i = (Int.to_float i *. (2. /. 3.)) -. 1. in
    match index.:(3) with
    | 0 -> ramp col
    | 1 -> ramp row
    | _ -> if row = col then 1. else -1.)
  |> Value.of_tensor
;;

let example =
  { Model.summary = "Vision Transformer with four 2×2 RGB patches and a class token"
  ; input
  ; forward
  ; expected =
      (* Float64 PyTorch reference with a stride-two convolution for patch projection. *)
      Tensor.of_list2_exn
        Float
        [ [ -0.26770278862494384; 0.6700373202332554; 0.11336640807522774 ]
        ; [ -0.2674722828154515; 0.6310376714928425; 0.07436566155909852 ]
        ]
  }
;;

let%expect_test "patches and the RGB pixels within each patch are in row-major order" =
  let image =
    Tensor.Typed.arange 48
    |> Tensor.of_typed
    |> Tensor.reshape ~dims:[: 1; 4; 4; 3 :]
    |> Value.of_tensor
  in
  let patches = eval ~f:(fun () -> patchify image) |> Value.to_tensor_exn in
  List.iter [ 0; 1; 2; 3 ] ~f:(fun i ->
    Tensor.left_slice patches ~indices:[: 0; i :] |> [%sexp_of: Tensor.t] |> print_s);
  [%expect
    {|
    (0 1 2 3 4 5 12 13 14 15 16 17)
    (6 7 8 9 10 11 18 19 20 21 22 23)
    (24 25 26 27 28 29 36 37 38 39 40 41)
    (30 31 32 33 34 35 42 43 44 45 46 47)
    |}]
;;

let%test_unit "classifying images together gives the same logits as separate calls" =
  let classify images = eval ~f:(fun () -> forward images) |> Value.to_tensor_exn in
  let logits = classify input in
  List.iter [ 0; 1 ] ~f:(fun pos ->
    let one = Tensor.sub_left ~pos ~len:1 in
    let image = Value.to_tensor_exn input |> one |> Value.of_tensor in
    assert (Tensor.allclose (classify image) (one logits)))
;;
