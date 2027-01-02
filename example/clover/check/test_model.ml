open! Core
open! Ox
open! Fox_core
open! Clover_model

let config : Config.t =
  { context = 5; vocabulary = 16; layers = 2; heads = 4; kv_heads = 2; depth = 4 }
;;

let params = create ~config ~seed:654356
let key = Fox_random.device_key (Fox_random.key 13)

let tokens xs =
  Tensor.indices xs |> Tensor.reshape ~dims:[: 2; config.context :] |> Value.of_tensor
;;

let inputs = tokens [: 0; 2; 1; 0; 4; 13; 6; 3; 8; 3 :]
let targets = tokens [: 2; 1; 0; 4; 5; 6; 3; 8; 3; 15 :]

let%expect_test "grouped projections and tied embeddings count once" =
  let show config =
    let width = Config.width config in
    let parameters = Config.parameters config in
    print_s [%message (width : int) (parameters : int)]
  in
  show Config.reference;
  [%expect {| ((width 3584) (parameters 4026219820)) |}];
  show config;
  [%expect {| ((width 16) (parameters 5976)) |}];
  let allocated =
    tree_of_t params
    |> Value_tree.flatten
    |> List.sum (module Int) ~f:(fun x -> Iarray.fold (Value.dims x) ~init:1 ~f:( * ))
  in
  print_s [%message (allocated : int)];
  [%expect {| (allocated 5976) |}]
;;

let rounded x =
  Value.to_typed_tensor_exn Float32 x
  |> Tensor.Typed.map Float ~f:(fun x ->
    Float.round_decimal ~decimal_digits:5 (Float32.to_float x))
  |> Tensor.of_typed
;;

let%expect_test "the last two logits in a causal prefix are independent of its suffix" =
  let predict = Fox.jit ~result:`Host (forward ~config ~execution:Execution.float32) in
  let show ids =
    let logits = predict ~key params ids in
    let prefix =
      eval ~f:(fun () ->
        Value.slice logits ~dim:1 ~start:0 ~stop:2
        |> Value.slice ~dim:2 ~start:14 ~stop:16)
    in
    print_s [%sexp (rounded prefix : Tensor.t)]
  in
  show inputs;
  [%expect
    {|
    (((0.03647 -0.06869) (0.03519 -0.06428))
     ((0.06373 -0.11923) (0.08388 -0.14791)))
    |}];
  show (tokens [: 0; 2; 9; 7; 10; 13; 6; 1; 0; 7 :]);
  [%expect
    {|
    (((0.03647 -0.06869) (0.03519 -0.06428))
     ((0.06373 -0.11923) (0.08388 -0.14791)))
    |}]
;;

let run execution =
  let%fox loss (weights : Clover_model.t) : (Value.t[@shape []]) =
    (forward ~config ~execution [@fox]) ~key weights inputs
    |> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets
  in
  Fox.jit ~result:`Host (Fox.grad_and_value loss) params
;;

let%expect_test "next-token loss and learned head scales agree with the PyTorch check" =
  let ~value, ~gradient = run Execution.float32 in
  let first_block =
    tree_of_t gradient
    |> Fn.flip Value_tree.get_exn "blocks"
    |> Fn.flip Value_tree.get_exn "0"
  in
  let scale =
    Value_tree.get_exn first_block "scale" |> Value_tree.to_value_exn |> rounded
  in
  print_s [%message "" ~loss:(rounded value : Tensor.t) (scale : Tensor.t)];
  [%expect
    {| ((loss 2.79641) (scale ((((-0.00036)) ((-0.00258)) ((1E-05)) ((0.00137)))))) |}]
;;

let%expect_test "fused attention keeps KV heads grouped through backpropagation" =
  let open! Expect_test_helpers_core in
  let trace config =
    let execution =
      { Execution.precision = Bfloat16; fused_attention = true; checkpoint = false }
    in
    let%fox loss (weights : Clover_model.t) : (Value.t[@shape []]) =
      (forward ~config ~execution [@fox]) ~key weights inputs
      |> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets
    in
    let in_tree_def = create ~config ~seed:7 |> tree_of_t |> Value_tree.to_def in
    Fox.Fn.trace (Fox.grad loss) ~in_tree_def
  in
  let expr = trace { config with layers = 1; depth = 8 } in
  List.iter expr.equations ~f:(fun { var; op } ->
    match op with
    | Fused_grouped_attention
        { inputs = { query; key; value }
        ; pass = Forward
        ; documents = None
        ; window = None
        } ->
      let dims = Expr.Atom.dims in
      print_s
        [%message
          ""
            ~query:(dims query : int iarray)
            ~key:(dims key : int iarray)
            ~value:(dims value : int iarray)]
    | Fused_grouped_attention
        { pass = Backward { wrt; cotangent = _ }
        ; inputs = _
        ; documents = None
        ; window = None
        } ->
      print_s
        [%message
          (wrt : [ `Query | `Key | `Value ]) ~gradient:(Expr.Var.dims var : int iarray)]
    | _ -> ());
  [%expect
    {|
    ((query (2 5 4 8))
     (key   (2 5 2 8))
     (value (2 5 2 8)))
    ((wrt Query) (gradient (2 5 4 8)))
    ((wrt Key) (gradient (2 5 2 8)))
    ((wrt Value) (gradient (2 5 2 8)))
    |}];
  require_does_raise (fun () ->
    trace { config with layers = 1; heads = 1; kv_heads = 1; depth = 136 });
  [%expect
    {|
    (src/exn.ml.Reraised
     "Fox function fused_grouped_causal_attention"
     ("Fox requirement failed"
       (lhs (Var depth))
       (relation Less_equal)
       (rhs (Const 128))
       (left  136)
       (right 128)))
    |}]
;;

module Bf16 : Projection = struct
  let%fox linear
    ~(key : (Value.t[@shape []]))
    ~(weight : (Value.t[@shape [ output; input ]]))
    (x : (Value.t[@shape [ tokens; input ]]))
    : (Value.t[@shape [ tokens; output ]])
    =
    let has_type value type_ = Type.Packed.equal (Value.type_ value) type_ in
    if not
         (has_type key (T Int64)
          && has_type weight (T Bfloat16)
          && has_type x (T Bfloat16))
    then (
      let types = Value.type_ key, Value.type_ weight, Value.type_ x in
      raise_s [%message (types : Type.Packed.t * Type.Packed.t * Type.Packed.t)]);
    Value.matmul ~precision:`Highest x (Value.transpose weight)
  ;;
end

let%expect_test "each block projection receives a fresh key and the tied head is separate"
  =
  let keys = Queue.create () in
  let module Record = struct
    let%fox linear
      ~(key : (Value.t[@shape []]))
      ~(weight : (Value.t[@shape [ output; input ]]))
      (x : (Value.t[@shape [ tokens; input ]]))
      : (Value.t[@shape [ tokens; output ]])
      =
      Queue.enqueue keys (I64.box (Value.to_i64_exn key));
      (Bf16.linear [@fox]) ~key ~weight x
    ;;
  end
  in
  let execution = { Execution.float32 with precision = Custom (module Record) } in
  let logits =
    eval ~f:(fun () -> (forward ~config ~execution [@fox]) ~key params inputs)
  in
  let calls = Queue.length keys in
  let distinct = Queue.to_list keys |> Int64.Set.of_list |> Set.length in
  print_s [%message (calls : int) (distinct : int) (Value.shape logits : Shape.t)];
  [%expect
    {|
    ((calls 12) (distinct 12)
     ("Value.shape logits" ((dims (2 5 16)) (type_ Float32))))
    |}]
;;

let%expect_test "checkpointed projection injection preserves mixed-precision gradients" =
  let ~value, ~gradient = run { Execution.float32 with precision = Bfloat16 } in
  let execution =
    { Execution.precision = Custom (module Bf16)
    ; fused_attention = false
    ; checkpoint = true
    }
  in
  let ~value:replayed, ~gradient:recomputed = run execution in
  let leaves model = tree_of_t model |> Value_tree.flatten in
  List.iter2_exn (leaves gradient) (leaves recomputed) ~f:(fun expected actual ->
    if not (Tensor.allclose (Value.to_tensor_exn expected) (Value.to_tensor_exn actual))
    then raise_s [%message (expected : Value.t) (actual : Value.t)]);
  print_s
    [%message "" ~loss:(rounded value : Tensor.t) ~replayed:(rounded replayed : Tensor.t)];
  [%expect {| ((loss 2.79674) (replayed 2.79674)) |}]
;;

let%expect_test "one compiled initializer draws a separate stream for each matrix" =
  let initialize = Fox.jit ~result:`Host (create_from_key ~config ~scan:false) in
  let show seed =
    initialize (Fox_random.device_key (Fox_random.key seed))
    |> tree_of_t
    |> Value_tree.flatten
    |> List.filter_map ~f:(fun value ->
      if Iarray.length (Value.dims value) <> 2
      then None
      else
        Value.to_tensor_exn value
        |> fun t ->
        Tensor.get_exn Float32 t [: 0; 0 :]
        |> Float32.to_float
        |> Float.round_decimal ~decimal_digits:5
        |> Option.some)
    |> [%sexp_of: float list]
    |> print_s
  in
  show 23;
  [%expect
    {|
    (0.00383 -0.00735 0.0051 -0.00919 0.01288 0.0191 0.02243 -0.00325 -0.04376
     0.00545 -0.0329 -0.00439 0.02327)
    |}];
  show 24;
  [%expect
    {|
    (-0.00911 0.00738 -0.00338 0.01227 -0.02614 0.00802 0.0315 -0.02417 0.01257
     0.01439 0.01704 0.04314 -0.00691)
    |}];
  show 23;
  [%expect
    {|
    (0.00383 -0.00735 0.0051 -0.00919 0.01288 0.0191 0.02243 -0.00325 -0.04376
     0.00545 -0.0329 -0.00439 0.02327)
    |}]
;;

let%expect_test "the device scan uses the same streams in every stacked field" =
  let initialize ~scan = Fox.jit ~result:`Host (create_from_key ~config ~scan) in
  let stacked = initialize ~scan:true in
  let unrolled = initialize ~scan:false in
  let check seed =
    let key = Fox_random.device_key (Fox_random.key seed) in
    let fields model = tree_of_t model |> Value_tree.flatten in
    let expected = unrolled key |> Clover_model.stack |> fields in
    let actual = stacked key |> fields in
    let matches =
      List.count (List.zip_exn expected actual) ~f:(fun (x, y) ->
        Tensor.allclose (Value.to_tensor_exn x) (Value.to_tensor_exn y))
    in
    print_s [%message (seed : int) ~fields:(List.length expected : int) (matches : int)]
  in
  check 23;
  [%expect {| ((seed 23) (fields 11) (matches 11)) |}];
  check 24;
  [%expect {| ((seed 24) (fields 11) (matches 11)) |}]
;;

(* Distinguish the per-projection keys in the numerical result itself. Reading an OCaml
   counter would only count traces of the step. *)
module Signed = struct
  let%fox linear
    ~(key : (Value.t[@shape []]))
    ~(weight : (Value.t[@shape [ output; input ]]))
    (x : (Value.t[@shape [ tokens; input ]]))
    : (Value.t[@shape [ tokens; output ]])
    =
    let y = (Bf16.linear [@fox]) ~key ~weight x in
    let mask = Value.gt key (Value.of_i64 #0L) |> Value.broadcast ~dims:(Value.dims y) in
    Value.select ~mask ~on_true:y ~on_false:(Value.neg y)
  ;;
end

let%expect_test "the scanned objective matches all unrolled layer and shared gradients" =
  let run execution params =
    let%fox loss (weights : Clover_model.t) : (Value.t[@shape []]) =
      let ~logits, ~auxiliary =
        (Clover_model.For_testing.with_readout ~config ~execution [@fox])
          ~key
          weights
          inputs
      in
      let loss = (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits in
      Value.add loss (Value.scale auxiliary 0.01)
    in
    Fox.jit ~result:`Host (Fox.grad_and_value loss) params
  in
  let compare ~precision =
    let execution = { Execution.float32 with precision } in
    let ~value, ~gradient = run execution params in
    let leaves x = tree_of_t (Clover_model.stack x) |> Value_tree.flatten in
    let expected = leaves gradient in
    let stacked = Clover_model.stack params in
    let check ~checkpoint =
      let ~value:loss, ~gradient = run { execution with checkpoint } stacked in
      let actual = leaves gradient in
      let matches =
        List.count (List.zip_exn expected actual) ~f:(fun (a, b) ->
          Tensor.allclose (Value.to_tensor_exn a) (Value.to_tensor_exn b))
      in
      print_s
        [%message
          (checkpoint : bool)
            ~expected:(rounded value : Tensor.t)
            ~loss:(rounded loss : Tensor.t)
            (matches : int)
            ~leaves:(List.length expected : int)]
    in
    check
  in
  let fp32 = compare ~precision:Float32 in
  fp32 ~checkpoint:false;
  [%expect
    {|
    ((checkpoint false) (expected 2.80726) (loss 2.80726) (matches 11)
     (leaves 11))
    |}];
  fp32 ~checkpoint:true;
  [%expect
    {|
    ((checkpoint true) (expected 2.80726) (loss 2.80726) (matches 11)
     (leaves 11))
    |}];
  let keyed = compare ~precision:(Custom (module Signed)) in
  keyed ~checkpoint:false;
  [%expect
    {| ((checkpoint false) (expected 2.7803) (loss 2.7803) (matches 11) (leaves 11)) |}];
  keyed ~checkpoint:true;
  [%expect
    {| ((checkpoint true) (expected 2.7803) (loss 2.7803) (matches 11) (leaves 11)) |}]
;;

type graph =
  { parameters : int
  ; outer : int
  ; bodies : int list
  }
[@@deriving equal]

let%expect_test "layer depth changes stack lengths without unrolling the loop body" =
  let trace layers =
    let config = { config with layers } in
    let weights = create ~config ~seed:7 |> Clover_model.stack in
    let execution = { Execution.float32 with checkpoint = true } in
    let%fox loss (weights : Clover_model.t) : (Value.t[@shape []]) =
      (forward ~config ~execution [@fox]) ~key weights inputs
      |> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets
    in
    let expr =
      Fox.Fn.trace (Fox.grad loss) ~in_tree_def:(Value_tree.to_def (tree_of_t weights))
    in
    let signature =
      List.map expr.regions ~f:(fun r ->
        match r.body with
        | Cond _ -> failwith "unexpected branch in CloverLM"
        | Scan { steps; reverse; carry; items; body } ->
          if not reverse
          then
            print_s
              [%message
                (steps : int)
                  (carry : int)
                  (items : int)
                  ~visible_and_saved:(Nonempty_list.length r.results : int)];
          List.length body.equations)
    in
    { parameters = List.length expr.parameters
    ; outer = List.length expr.equations
    ; bodies = signature
    }
  in
  let first = trace 2 in
  [%expect {| ((steps 2) (carry 1) (items 10) (visible_and_saved 2)) |}];
  let second = trace 29 in
  [%expect {| ((steps 29) (carry 1) (items 10) (visible_and_saved 2)) |}];
  print_s [%message "graph" ~same_size:(equal_graph first second : bool)];
  [%expect {| (graph (same_size true)) |}]
;;
