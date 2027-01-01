open! Core
open! Fox_core

let starts rows = Tensor.of_list2_exn Bool rows |> Value.of_tensor

let%expect_test "document starts can change at runtime, independently for each row" =
  let run = Fox.jit ~print_hlo:true ~result:`Host (Fox_nn.document_attention ()) in
  let dims = [: 2; 5; 1; 1 :] in
  let zeros = Tensor.zeros ~dims |> Value.of_tensor in
  let value =
    Tensor.of_list2_exn Float [ [ 2.; 6.; 10.; 14.; 18. ]; [ 5.; 7.; 9.; 11.; 13. ] ]
    |> Tensor.reshape ~dims
    |> Value.of_tensor
  in
  let show rows =
    let output =
      run ~document_starts:(starts rows) ~query:zeros ~key:zeros ~value
      |> Value.to_tensor_exn
      |> Tensor.reshape ~dims:[: 2; 5 :]
    in
    let compilations =
      [%expect.output]
      |> String.split_lines
      |> List.count ~f:(String.is_prefix ~prefix:"HloModule ")
    in
    print_s [%message (compilations : int) (output : Tensor.t)]
  in
  show [ [ false; false; true; false; false ]; [ true; true; false; true; true ] ];
  [%expect {| ((compilations 1) (output ((2 4 10 12 14) (5 7 8 11 13)))) |}];
  show [ [ true; false; false; false; false ]; [ false; true; true; true; true ] ];
  [%expect {| ((compilations 0) (output ((2 4 6 8 10) (5 7 9 11 13)))) |}]
;;

let%expect_test "an earlier document cannot change the later document's gradients" =
  let document_starts = starts [ [ false; false; true; false; false ] ] in
  let%fox last_document
    ~(isolated : (bool[@static]))
    ~(query : (Value.t[@shape [ 1; 5; 4; 2 ]]))
    ~(key : (Value.t[@shape [ 1; 5; 2; 2 ]]))
    ~(value : (Value.t[@shape [ 1; 5; 2; 2 ]]))
    : (Value.t[@shape [ 1; 3; 4; 2 ]])
    =
    let tail = Value.slice ~dim:1 ~start:2 ~stop:5 in
    match isolated with
    | true ->
      (Fox_nn.grouped_causal_attention () [@fox])
        ~query:(tail query)
        ~key:(tail key)
        ~value:(tail value)
    | false ->
      (Fox_nn.document_attention () [@fox]) ~document_starts ~query ~key ~value |> tail
  in
  let run ~isolated ~shift =
    let input ~heads ~phase =
      Tensor.init Float ~dims:[: 1; 5; heads; 2 :] ~f:(fun i ->
        let delta = if i.:(1) < 2 then shift else 0. in
        delta +. Float.cos (Float.of_int (phase + i.:(1) + (2 * i.:(2)) + i.:(3))))
      |> Value.of_tensor
    in
    let query = input ~heads:4 ~phase:1 in
    let key = input ~heads:2 ~phase:2 in
    let value = input ~heads:2 ~phase:3 in
    let cotangents =
      Tensor.init Float ~dims:[: 1; 3; 4; 2 :] ~f:(fun _ -> 1.) |> Value.of_tensor
    in
    Fox.jit
      ~result:`Host
      (Fox.vjp (last_document ~isolated))
      ~query
      ~key
      ~value
      ~cotangents
  in
  let ~value:y, ~cotangent:(~query:dq, ~key:dk, ~value:dv) =
    run ~isolated:true ~shift:0.
  in
  let close ~expected x =
    Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn x)
  in
  let check shift =
    let ~value:out, ~cotangent:(~query:q, ~key:k, ~value:v) =
      run ~isolated:false ~shift
    in
    print_s
      [%message
        ""
          ~output:(close ~expected:y out : bool)
          ~dquery:(close ~expected:dq q : bool)
          ~dkey:(close ~expected:dk k : bool)
          ~dvalue:(close ~expected:dv v : bool)]
  in
  check 0.;
  [%expect {| ((output true) (dquery true) (dkey true) (dvalue true)) |}];
  check 17.;
  [%expect {| ((output true) (dquery true) (dkey true) (dvalue true)) |}]
;;
