open! Core
open! Fox_core

(* XLA omits the precision when both operands use the default. *)
let dot_precisions hlo =
  String.split_lines hlo
  |> List.filter ~f:(String.is_substring ~substring:" dot(")
  |> List.map ~f:(fun line ->
    let pattern = "operand_precision=" in
    match String.substr_index line ~pattern with
    | None -> "default"
    | Some pos -> String.drop_prefix line (pos + String.length pattern))
;;

let matrix rows = Tensor.of_list2_exn Float32 rows |> Value.of_tensor
let lhs = matrix [ [ 1.s; 2.s ] ]
let rhs = matrix [ [ 3.s ]; [ 4.s ] ]

let check actual expected =
  let actual = Value.to_tensor_exn actual in
  let expected = Tensor.of_list2_exn Float32 expected in
  if not (Tensor.allclose actual expected)
  then raise_s [%message "Unexpected matrix" (actual : Tensor.t) (expected : Tensor.t)]
;;

let%expect_test "retracing distinguishes operand precision and preserves it in both \
                 adjoints"
  =
  let precision = ref `Default in
  let%fox product (x : (Value.t[@shape [ m; k ]])) (w : (Value.t[@shape [ k; n ]]))
    : (Value.t[@shape [ m; n ]])
    =
    Value.matmul ~precision:!precision x w
  in
  let run = Fox.jit ~result:`Host ~retrace:true ~print_hlo:true (Fox.vjp product) in
  let compile setting =
    precision := setting;
    let ~value:y, ~cotangent:(dx, dw) = run lhs rhs ~cotangents:(matrix [ [ 2.s ] ]) in
    check y [ [ 11.s ] ];
    check dx [ [ 6.s; 8.s ] ];
    check dw [ [ 2.s ]; [ 4.s ] ];
    dot_precisions [%expect.output]
  in
  let dots = List.map [ `Default; `High; `Highest; `High; `Default ] ~f:compile in
  print_s [%sexp (dots : string list list)];
  [%expect
    {|
    ((default default default) ({high,high} {high,high} {high,high})
     ({highest,highest} {highest,highest} {highest,highest}) () ())
    |}]
;;

let%expect_test "Float32 and Bfloat16 products preserve precision in both JVP terms" =
  let check_jvp ~matmul =
    let%fox product (x : (Value.t[@shape [ m; k ]])) (w : (Value.t[@shape [ k; n ]]))
      : (Value.t[@shape [ m; n ]])
      =
      matmul x w
    in
    let run = Fox.jit ~result:`Host ~print_hlo:true (Fox.jvp product) in
    let ~value:y, ~tangent:dy = run lhs rhs ~tangents:(lhs, rhs) in
    check y [ [ 11.s ] ];
    check dy [ [ 22.s ] ];
    dot_precisions [%expect.output]
  in
  let f32 = check_jvp ~matmul:(fun x w -> Value.matmul ~precision:`Highest x w) in
  let bf16 =
    check_jvp ~matmul:(fun x w ->
      Value.matmul
        ~out_type:(T Float32)
        ~precision:`Highest
        (Value.cast x Bfloat16)
        (Value.cast w Bfloat16))
  in
  print_s [%message (f32 : string list) (bf16 : string list)];
  [%expect
    {|
    ((f32 ({highest,highest} {highest,highest} {highest,highest}))
     (bf16 ({highest,highest} {highest,highest} {highest,highest})))
    |}]
;;
