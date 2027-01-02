open! Core
open! Ox
open! Fox_core
open! Nano_model

module Matrices = struct
  type t =
    { attention : Value.t [@shape [ 4 * layers; width; width ]]
    ; expand : Value.t [@shape [ layers; 4 * width; width ]]
    ; contract : Value.t [@shape [ layers; width; 4 * width ]]
    }
  [@@deriving fox]

  let%fox update
    ~(matrix_rate : (Value.t[@shape []]))
    ~(weights : t)
    ~(velocity : t)
    ~(gradients : t)
    : weights:t * velocity:t
    =
    let step = Fox_optim.Muon.update ~momentum:0.95 ~weight_decay:0.05 [@fox] in
    let update get =
      step
        ~learning_rate:matrix_rate
        ~weights:(get weights)
        ~velocity:(get velocity)
        ~gradients:(get gradients)
    in
    let ~weights:attention, ~velocity:attention_v = update (fun w -> w.attention) in
    let ~weights:expand, ~velocity:expand_v = update (fun w -> w.expand) in
    let ~weights:contract, ~velocity:contract_v = update (fun w -> w.contract) in
    ( ~weights:{ attention; expand; contract }
    , ~velocity:{ attention = attention_v; expand = expand_v; contract = contract_v } )
  ;;
end

module Auxiliary = struct
  type t =
    { tokens : Value.t [@shape [ vocabulary; width ]]
    ; positions : Value.t [@shape [ context; width ]]
    ; final_gain : Value.t [@shape [ width ]]
    ; attention_gain : Value.t [@shape [ layers * width ]]
    ; mlp_gain : Value.t [@shape [ layers * width ]]
    }
  [@@deriving fox]
end

(* Fox stores weights as [inputs; outputs]. Pack in [outputs; inputs] order for Muon,
   orthogonalizing Q, K and V independently. Group matrices by shape so there are three
   sets of batched products regardless of the layer count. *)
let%fox split
  ~(layout : Matrices.t)
  ({ tokens; positions; blocks; final_gain } : Network.t)
  : matrices:Matrices.t * auxiliary:Auxiliary.t
  =
  let layers = (Value.dims layout.expand).:(0) in
  let width = (Value.dims final_gain).:(0) in
  let concat f =
    List.concat_map (Iarray.to_list blocks) ~f
    |> Nonempty_list.of_list_exn
    |> Value.concat ~dim:0
  in
  let attention =
    concat (fun b -> [ Value.transpose b.qkv; Value.transpose b.project ])
    |> Value.reshape ~dims:[: 4 * layers; width; width :]
  in
  let expand =
    concat (fun b -> [ Value.transpose b.expand ])
    |> Value.reshape ~dims:[: layers; 4 * width; width :]
  in
  let contract =
    concat (fun b -> [ Value.transpose b.contract ])
    |> Value.reshape ~dims:[: layers; width; 4 * width :]
  in
  let attention_gain = concat (fun b -> [ b.attention_gain ]) in
  let mlp_gain = concat (fun b -> [ b.mlp_gain ]) in
  ( ~matrices:{ attention; expand; contract }
  , ~auxiliary:{ tokens; positions; final_gain; attention_gain; mlp_gain } )
;;

let%fox join ~(matrices : Matrices.t) ~(auxiliary : Auxiliary.t) : Network.t =
  let { Matrices.attention; expand; contract } = matrices in
  let { Auxiliary.tokens; positions; final_gain; attention_gain; mlp_gain } = auxiliary in
  let dims = Value.dims expand in
  let layers = dims.:(0) in
  let width = dims.:(2) in
  let matrix x ~start ~count ~inputs ~outputs =
    Value.slice x ~dim:0 ~start ~stop:(start + count)
    |> Value.reshape ~dims:[: outputs; inputs :]
    |> Value.transpose
  in
  let blocks =
    Iarray.init layers ~f:(fun i ->
      let gain x = Value.slice x ~dim:0 ~start:(i * width) ~stop:((i + 1) * width) in
      let qkv =
        matrix attention ~start:(4 * i) ~count:3 ~inputs:width ~outputs:(3 * width)
      in
      let project =
        matrix attention ~start:((4 * i) + 3) ~count:1 ~inputs:width ~outputs:width
      in
      let expand = matrix expand ~start:i ~count:1 ~inputs:width ~outputs:(4 * width) in
      let contract =
        matrix contract ~start:i ~count:1 ~inputs:(4 * width) ~outputs:width
      in
      { Network.Block.attention_gain = gain attention_gain
      ; qkv
      ; project
      ; mlp_gain = gain mlp_gain
      ; expand
      ; contract
      })
  in
  { Network.tokens; positions; final_gain; blocks }
;;

type t =
  { params : Network.t
  ; velocity : Matrices.t
  ; first_moment : Auxiliary.t
  ; second_moment : Auxiliary.t
  }
[@@deriving fox]

let init (params : Network.t) =
  let width = (Value.dims params.final_gain).:(0) in
  let layers = Iarray.length params.blocks in
  let zeros dims = Tensor.zeros_of_shape { dims; type_ = T Float32 } |> Value.of_tensor in
  let velocity : Matrices.t =
    { attention = zeros [: 4 * layers; width; width :]
    ; expand = zeros [: layers; 4 * width; width :]
    ; contract = zeros [: layers; width; 4 * width :]
    }
  in
  let moments () : Auxiliary.t =
    { tokens = zeros (Value.dims params.tokens)
    ; positions = zeros (Value.dims params.positions)
    ; final_gain = zeros [: width :]
    ; attention_gain = zeros [: layers * width :]
    ; mlp_gain = zeros [: layers * width :]
    }
  in
  { params; velocity; first_moment = moments (); second_moment = moments () }
;;

let params t = t.params
let with_params t ~params = { t with params }

module Make (Betas : Fox_optim.Betas) = struct
  module Adam = Fox_optim.Make_with_betas (Auxiliary) (Betas)

  let%fox update
    ~(matrix_rate : (Value.t[@shape []]))
    ~(learning_rate : (Value.t[@shape []]))
    ~(corrections : first_moment:(Value.t[@shape []]) * second_moment:(Value.t[@shape []]))
    ~(gradients : Network.t)
    ({ params; velocity; first_moment; second_moment } : t)
    : t
    =
    let ~matrices:weights, ~auxiliary:params = (split [@fox]) ~layout:velocity params in
    let ~matrices, ~auxiliary = (split [@fox]) ~layout:velocity gradients in
    let ~weights:matrices, ~velocity =
      (Matrices.update [@fox]) ~matrix_rate ~weights ~velocity ~gradients:matrices
    in
    let decay_if (shape : Shape.t) = Iarray.length shape.dims >= 2 in
    let ~params:auxiliary, ~first_moment, ~second_moment =
      (Adam.adamw ~decay_if ~weight_decay:0.1 () [@fox])
        ~learning_rate
        ~corrections
        ~gradients:auxiliary
        (~params, ~first_moment, ~second_moment)
    in
    let params = (join [@fox]) ~matrices ~auxiliary in
    { params; velocity; first_moment; second_moment }
  ;;
end

let%expect_test "pack Q, K, V, O by layer and transpose each projection" =
  let config : Network.Config.t =
    { context = 4
    ; width = 2
    ; heads = 1
    ; layers = 2
    ; vocabulary = 3
    ; fused_attention = false
    ; fused_layer_norm = false
    ; bf16_residual = false
    ; tanh_gelu = false
    ; online_loss = false
    ; dropout = 0.
    }
  in
  let params = Network.create ~config ~seed:1 in
  let matrix ~columns ~start =
    Tensor.init Float32 ~dims:[: 2; columns :] ~f:(fun index ->
      Float32.of_int (start + (10 * index.:(0)) + index.:(1)))
    |> Value.of_tensor
  in
  let blocks =
    Iarray.mapi params.blocks ~f:(fun i b ->
      let qkv = matrix ~columns:6 ~start:(i * 100) in
      let project = matrix ~columns:2 ~start:((i * 100) + 50) in
      { b with qkv; project })
  in
  let params = { params with blocks } in
  let ~matrices, ~auxiliary =
    Fox.jit ~result:`Host split ~layout:(init params).velocity params
  in
  let attention = Value.to_typed_tensor_exn Float32 matrices.attention in
  let first_rows =
    List.init 8 ~f:(fun i ->
      List.init 2 ~f:(fun j -> Tensor.Typed.get attention [: i; 0; j :] |> Float32.to_int))
  in
  print_s [%sexp (first_rows : int list list)];
  [%expect {| ((0 10) (2 12) (4 14) (50 60) (100 110) (102 112) (104 114) (150 160)) |}];
  let round_trip = Fox.jit ~result:`Host join ~matrices ~auxiliary in
  let tensors x =
    Network.tree_of_t x |> Value_tree.flatten |> List.map ~f:Value.to_tensor_exn
  in
  let matching =
    List.map2_exn (tensors params) (tensors round_trip) ~f:(fun x y ->
      Tensor.allclose x y)
    |> List.count ~f:Fn.id
  in
  let total = List.length (tensors params) in
  print_s [%message (matching : int) (total : int)];
  [%expect {| ((matching 15) (total 15)) |}]
;;
