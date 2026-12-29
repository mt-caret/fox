open! Core
open! Fox_core

let context = 64
let heads = 6
let depth = 64
let width = heads * depth
let layers = 6
let dropout = 0.1

module Block = struct
  type t =
    { qkv : Value.t [@shape [ 384; 1152 ]]
    ; project : Value.t [@shape [ 384; 384 ]]
    ; expand : Value.t [@shape [ 384; 1536 ]]
    ; contract : Value.t [@shape [ 1536; 384 ]]
    }
  [@@deriving fox]

  let create key =
    let weight id ~input ~output =
      Fox_random.normal
        ~type_:Float32
        ~std:0.02
        ~dims:[: input; output :]
        (Fox_random.fold_in key id)
    in
    { qkv = weight 0 ~input:width ~output:(3 * width)
    ; project = weight 1 ~input:width ~output:width
    ; expand = weight 2 ~input:width ~output:(4 * width)
    ; contract = weight 3 ~input:(4 * width) ~output:width
    }
  ;;

  let%fox projection
    ~(precision : (Matmul_precision.t[@static]))
    ~(bf16 : (bool[@static]))
    ~(weight : (Value.t[@shape [ inputs; outputs ]]))
    (x : (Value.t[@shape [ batch; time; inputs ]]))
    : (Value.t[@shape [ batch; time; outputs ]])
    =
    let linear = Fox_nn.linear ~precision () [@fox] in
    match bf16 with
    | false -> linear ~weight x
    | true ->
      (* Keep the product in Bfloat16 so its transpose also takes Bfloat16 operands.
         Convert back before adding the residual or computing attention and GELU. *)
      linear ~weight:(Value.cast weight Bfloat16) (Value.cast x Bfloat16)
      |> fun y -> Value.cast y Float32
  ;;

  let%fox forward
    ~(bf16 : (bool[@static]))
    ~(precision : (Matmul_precision.t[@static]))
    ({ qkv; project; expand; contract } : t)
    (x : (Value.t[@shape [ batch; 64; 384 ]]))
    : (Value.t[@shape [ batch; 64; 384 ]])
    =
    let batch = (Value.dims x).:(0) in
    let norm = Fox_nn.layer_norm () [@fox] in
    let linear = projection ~precision ~bf16 [@fox] in
    let qkv = norm x |> linear ~weight:qkv in
    let split i =
      Value.slice qkv ~dim:2 ~start:(i * width) ~stop:((i + 1) * width)
      |> Value.reshape ~dims:[: batch; context; heads; depth :]
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let attended =
      (Fox_nn.scaled_dot_product_attention ~precision ~causal:true () [@fox])
        ~query:(split 0)
        ~key:(split 1)
        ~value:(split 2)
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      |> Value.reshape ~dims:[: batch; context; width :]
      |> linear ~weight:project
    in
    let x = Value.add x attended in
    norm x
    |> linear ~weight:expand
    |> (Fox_nn.gelu ~approximate:true () [@fox])
    |> linear ~weight:contract
    |> Value.add x
  ;;
end

module Blocks = struct
  type t = Block.t iarray

  let tree_of_t blocks =
    Iarray.mapi blocks ~f:(fun i b -> Int.to_string i, Block.tree_of_t b)
    |> Iarray.to_list
    |> String.Map.of_alist_exn
    |> Value_tree.node
  ;;

  let t_of_tree tree =
    Iarray.init layers ~f:(fun i ->
      Value_tree.get_exn tree (Int.to_string i) |> Block.t_of_tree)
  ;;
end

let blocks_spec = Fox.Spec.tree (module Blocks)

type t =
  { tokens : Value.t [@shape [ vocabulary; 384 ]]
  ; positions : Value.t [@shape [ 64; 384 ]]
  ; blocks : (Blocks.t[@fox.spec blocks_spec])
  }
[@@deriving fox]

let create ~vocabulary ~seed =
  let key = Fox_random.key seed in
  let key i = Fox_random.fold_in key i in
  let embed i ~rows =
    Fox_random.normal ~type_:Float32 ~std:0.02 ~dims:[: rows; width :] (key i)
  in
  { tokens = embed 0 ~rows:vocabulary
  ; positions = embed 1 ~rows:context
  ; blocks = Iarray.init layers ~f:(fun i -> Block.create (key (i + 2)))
  }
;;

let%fox forward
  ?(bf16 : (bool[@static]) = false)
  ?(precision : (Matmul_precision.t[@static]) = `Default)
  (() : (unit[@static]))
  ?(mask : (Value.t[@shape [ batch; 64; 384 ]]) option)
  ({ tokens; positions; blocks } : t)
  (ids : (Value.t[@shape [ batch; 64 ]]))
  : (Value.t[@shape [ batch; 64; vocabulary ]])
  =
  let words = (Fox_nn.embedding [@fox]) ~weight:tokens ids in
  let h = Value.add words (Value.broadcast positions ~dims:(Value.dims words)) in
  let h =
    match mask with
    | None -> h
    | Some mask -> (Fox_random.dropout ~rate:dropout [@fox]) ~mask h
  in
  let block = Block.forward ~precision ~bf16 [@fox] in
  let h = Iarray.fold blocks ~init:h ~f:(fun h b -> block b h) in
  (Fox_nn.layer_norm () [@fox]) h
  |> (Fox_nn.linear ~precision () [@fox]) ~weight:(Value.transpose tokens)
;;
