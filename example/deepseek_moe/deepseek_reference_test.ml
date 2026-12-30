open! Core
open! Fox_core
open! Deepseek_moe
module T = Torch.Tensor
module Pytorch = Fox_torch.Pytorch

let config =
  { (Model.Config.tiny ~vocabulary:11) with
    context = 4
  ; heads = 2
  ; width = 8
  ; routed_experts = 4
  ; experts_per_token = 2
  ; expert_width = 4
  ; dense_width = 12
  ; init_std = 0.09
  }
;;

let lookup tree path =
  List.fold path ~init:tree ~f:Value_tree.get_exn |> Value_tree.to_value_exn
;;

let tensor x = Pytorch.of_tensor (Value.to_tensor_exn x)

(* Use native libtorch normalization, causal attention and autograd. Evaluate every expert
   at every token so no routing or padding code is shared with the model. *)
let reference model ~ids ~targets =
  let tree = Model.tree_of_t model in
  let leaves = ref [] in
  let get path =
    let t = T.set_requires_grad (tensor (lookup tree path)) ~r:true in
    leaves := (path, t) :: !leaves;
    t
  in
  let embeddings = get [ "tokens" ] in
  let dtype = T.kind embeddings in
  let width = config.width in
  let time = config.context in
  let heads = config.heads in
  let depth = width / heads in
  let tokens =
    T.embedding
      ~weight:embeddings
      ~indices:(tensor ids)
      ~padding_idx:(-1)
      ~scale_grad_by_freq:false
      ~sparse:false
  in
  let norm x weight =
    T.rms_norm x ~normalized_shape:[ width ] ~weight:(Some weight) ~eps:(Some 1e-6)
  in
  let angles =
    Array.init time ~f:(fun t ->
      Array.init depth ~f:(fun i ->
        let fraction = Float.of_int (i % (depth / 2)) /. Float.of_int (depth / 2) in
        Float.of_int t /. (10_000. ** fraction)))
    |> T.of_float2
    |> T.to_kind ~kind:dtype
  in
  let rotate x =
    let half start = T.narrow x ~dim:3 ~start ~length:(depth / 2) in
    let rotated = T.cat [ T.neg (half (depth / 2)); half 0 ] ~dim:3 in
    T.((x * cos angles) + (rotated * sin angles))
  in
  let attention get x =
    let qkv = T.matmul (norm x (get "gain")) (get "qkv") in
    let split i =
      T.narrow qkv ~dim:2 ~start:(width * i) ~length:width
      |> T.reshape ~shape:[ -1; time; heads; depth ]
      |> T.permute ~dims:[ 0; 2; 1; 3 ]
    in
    let attended =
      T.scaled_dot_product_attention
        ~query:(rotate (split 0))
        ~key:(rotate (split 1))
        ~value:(split 2)
        ~attn_mask:None
        ~dropout_p:0.
        ~is_causal:true
        ~scale:None
        ~enable_gqa:false
      |> T.permute ~dims:[ 0; 2; 1; 3 ]
      |> T.reshape ~shape:[ -1; time; width ]
    in
    let residual = T.add x (T.matmul attended (get "out")) in
    ~residual, ~normalized:(norm residual (get "ffn_gain"))
  in
  let swiglu x =
    match T.chunk x ~chunks:2 ~dim:(-1) with
    | [ gate; up ] -> T.mul (T.silu gate) up
    | _ -> assert false
  in
  let dense get x = T.matmul (swiglu (T.matmul x (get "gate_up"))) (get "down") in
  let ~residual, ~normalized = attention (fun k -> get [ "attention"; k ]) tokens in
  let x = T.add residual (dense (fun k -> get [ "dense"; k ]) normalized) in
  let ~x, ~balance =
    List.init (config.layers - 1) ~f:Int.to_string
    |> List.fold
         ~init:(~x, ~balance:(T.zeros_like (T.sum x)))
         ~f:(fun (~x, ~balance) layer ->
           let get path = get ("blocks" :: layer :: path) in
           let ~residual, ~normalized = attention (fun k -> get [ "attention"; k ]) x in
           let shared = dense (fun k -> get [ "shared"; k ]) normalized in
           let scores =
             T.softmax (T.matmul normalized (get [ "router" ])) ~dim:2 ~dtype
           in
           let k = config.experts_per_token in
           let weights, index = T.topk scores ~k ~dim:2 ~largest:true ~sorted:true in
           let scatter src = T.scatter (T.zeros_like scores) ~dim:2 ~index ~src in
           let all =
             T.einsum
               ~equation:"bti,eio->bteo"
               [ normalized; get [ "gate_up" ] ]
               ~path:None
             |> swiglu
           in
           let routed =
             T.einsum
               ~equation:"btei,eio,bte->bto"
               [ all; get [ "down" ]; scatter weights ]
               ~path:None
           in
           let mean x = T.mean_dim x ~dim:(Some [ 1 ]) ~keepdim:false ~dtype in
           let aux =
             T.mul (mean scores) (mean (scatter (T.ones_like weights)))
             |> T.sum_dim_intlist ~dim:(Some [ 1 ]) ~keepdim:false ~dtype
             |> T.mean
             |> fun x ->
             T.mul_scalar
               x
               (Torch.Scalar.f (Float.of_int config.routed_experts /. Float.of_int k))
           in
           ~x:(T.add residual (T.add shared routed)), ~balance:(T.add balance aux))
  in
  let logits = T.matmul (norm x (get [ "final_gain" ])) (get [ "head" ]) in
  let language =
    T.cross_entropy_for_logits
      (T.reshape logits ~shape:[ -1; config.vocabulary ])
      ~targets:(T.reshape (tensor targets) ~shape:[ -1 ])
  in
  let loss = T.add language (T.mul_scalar balance (Torch.Scalar.f 0.001)) in
  let paths, inputs = List.unzip !leaves in
  let gradients = T.run_backward [ loss ] inputs in
  ~logits, ~balance, ~loss, ~gradients:(List.zip_exn paths gradients)
;;

let%test_unit "the decoder and all its parameter gradients agree with dense PyTorch" =
  let model = Model.create ~config ~seed:483 in
  let batch ids =
    Tensor.indices ids |> Tensor.reshape ~dims:[: 2; 4 :] |> Value.of_tensor
  in
  let ids = batch [: 0; 5; 2; 7; 3; 3; 2; 5 :] in
  let targets = batch [: 5; 2; 7; 3; 3; 2; 5; 1 :] in
  let ~logits, ~balance, ~loss, ~gradients = reference model ~ids ~targets in
  let check name ~expected ~actual =
    let expected = Pytorch.to_tensor (T.contiguous expected) in
    let actual = Value.to_tensor_exn actual in
    if not (Tensor.allclose expected actual)
    then raise_s [%message (name : string list) (expected : Tensor.t) (actual : Tensor.t)]
  in
  let forward = Model.forward ~config ~routing:(Model.Routing.Tiled 3) ~bf16:false in
  let ~logits:actual, ~balance:aux = Fox.jit ~result:`Host forward model ids in
  check [ "logits" ] ~expected:logits ~actual;
  check [ "balance" ] ~expected:balance ~actual:aux;
  List.iter [ `Recompute; `Save_products ] ~f:(fun policy ->
    let config = { config with checkpoint = Some policy } in
    let%fox objective (weights : Model.t) : (Value.t[@shape []]) =
      (Model.loss ~config ~routing:(Model.Routing.Tiled 3) ~bf16:false [@fox])
        ~targets
        weights
        ids
    in
    let run = Fox.jit ~result:`Host (Fox.grad_and_value objective) in
    let ~value, ~gradient = run model in
    check [ "loss" ] ~expected:loss ~actual:value;
    let tree = Model.tree_of_t gradient in
    let expected = List.length gradients in
    let actual = List.length (Value_tree.flatten tree) in
    if expected <> actual then raise_s [%message (actual : int) (expected : int)];
    List.iter gradients ~f:(fun (path, expected) ->
      check path ~expected ~actual:(lookup tree path)))
;;
