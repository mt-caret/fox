open! Core
open! Fox_core

(* Compare the packed operation with a Float32 calculation. The two paths round
   intermediate scores and probabilities differently and use different GEMMs. *)
let%fox reference
  ~(window : (int option[@static]))
  (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  : (Value.t[@shape [ batch; time; heads; depth ]])
  =
  let dims = Value.dims qkv in
  let split i =
    Value.slice qkv ~dim:2 ~start:i ~stop:(i + 1)
    |> Value.reshape ~dims:[: dims.:(0); dims.:(1); dims.:(3); dims.:(4) :]
    |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    |> fun x -> Value.cast x Float32
  in
  (Fox_nn.scaled_dot_product_attention ~causal:true ?window ~precision:`Highest () [@fox])
    ~query:(split 0)
    ~key:(split 1)
    ~value:(split 2)
  |> Value.permute ~axes:[: 0; 2; 1; 3 :]
  |> fun x -> Value.cast x Bfloat16
;;

let%fox step
  ~(dropout : (float[@static]))
  ~(window : (int option[@static]))
  ~(checkpoint : ([ `Recompute | `Save_products ] option[@static]))
  ~(key : (Value.t[@shape []]))
  ~(qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
  ~(cotangents : (Value.t[@shape [ batch; time; heads; depth ]]))
  : value:(Value.t[@shape [ batch; time; heads; depth ]])
    * cotangent:(Value.t[@shape [ batch; time; 3; heads; depth ]])
  =
  let%fox apply (qkv : (Value.t[@shape [ batch; time; 3; heads; depth ]]))
    : (Value.t[@shape [ batch; time; heads; depth ]])
    =
    match window with
    | None -> (Fox_nn.fused_causal_attention ~dropout [@fox]) ~key qkv
    | Some window -> (Fox_nn.fused_sliding_attention ~window ~dropout [@fox]) ~key qkv
  in
  match checkpoint with
  | Some policy -> (Fox.vjp (Fox.remat ~policy apply) [@fox]) qkv ~cotangents
  | None -> (Fox.vjp apply [@fox]) qkv ~cotangents
;;

let compare ~expected ~actual =
  let compare name ?component ~expected ~actual () =
    let expected = Value.to_typed_tensor_exn Bfloat16 expected in
    let actual = Value.to_typed_tensor_exn Bfloat16 actual in
    let norm = ref 0. in
    let error = ref 0. in
    Tensor.Typed.iteri expected ~f:(fun index x ->
      match component with
      | Some i when i <> index.:(2) -> ()
      | Some _ | None ->
        let x = Bfloat16.to_float x in
        let y = Tensor.Typed.get actual index |> Bfloat16.to_float in
        norm := !norm +. (x *. x);
        error := !error +. ((x -. y) *. (x -. y)));
    let relative_error = Float.sqrt (!error /. !norm) in
    if not Float.(relative_error < 0.02)
    then
      raise_s [%message "CUDA causal attention" (name : string) (relative_error : float)]
  in
  let ~value:expected, ~cotangent:d_expected = expected in
  let ~value:actual, ~cotangent:d_actual = actual in
  compare "output" ~expected ~actual ();
  List.iteri [ "dQ"; "dK"; "dV" ] ~f:(fun component name ->
    compare name ~component ~expected:d_expected ~actual:d_actual ())
;;

let run client =
  let random seed ~dims = Fox_random.normal ~type_:Bfloat16 ~dims (Fox_random.key seed) in
  let qkv = random 42 ~dims:[: 2; 128; 3; 2; 64 :] in
  let cotangents = random 43 ~dims:[: 2; 128; 2; 64 :] in
  let run ~window ~dropout ~checkpoint =
    let f = Fox.jit ~client ~result:`Host (step ~dropout ~window ~checkpoint) in
    fun seed -> f ~key:(Fox_random.device_key (Fox_random.key seed)) ~qkv ~cotangents
  in
  List.iter [ None; Some 17; Some 128; Some 256 ] ~f:(fun window ->
    let expected =
      Fox.jit ~client ~result:`Host (Fox.vjp (reference ~window)) qkv ~cotangents
    in
    compare ~expected ~actual:(run ~window ~dropout:0. ~checkpoint:None 0));
  let window = Some 17 in
  compare
    ~expected:(run ~window ~dropout:0.2 ~checkpoint:None 7)
    ~actual:(run ~window ~dropout:0.2 ~checkpoint:(Some `Recompute) 7);
  let dropout = 0.2 in
  let ordinary = run ~window:None ~dropout ~checkpoint:None in
  let expected = ordinary 1 in
  List.iter [ `Recompute; `Save_products ] ~f:(fun policy ->
    compare ~expected ~actual:(run ~window:None ~dropout ~checkpoint:(Some policy) 1));
  let ~value:first, ~cotangent:_ = expected in
  let ~value:next, ~cotangent:_ = ordinary 2 in
  if Tensor.allclose (Value.to_tensor_exn first) (Value.to_tensor_exn next)
  then failwith "CUDA attention ignored a change of dropout key";
  compare ~expected ~actual:(ordinary 1);
  let branch =
    Fox.cond
      ~client
      ~result:`Host
      ~on_true:(step ~dropout ~window:None ~checkpoint:None)
      ~on_false:(step ~dropout:0. ~window:None ~checkpoint:None)
      ()
  in
  let key = Fox_random.device_key (Fox_random.key 1) in
  let predicate = Value.of_tensor (Tensor.of_lit Bool true) in
  compare ~expected ~actual:(branch ~predicate ~key ~qkv ~cotangents)
;;
