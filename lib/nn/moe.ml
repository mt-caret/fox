open! Core
open! Fox_core

let%fox top_k ~(k : (int[@static])) (logits : (Value.t[@shape [ batch; time; experts ]]))
  : weights:(Value.t[@shape [ batch; time; k ]])
    * indices:(Value.t[@shape [ batch; time; k ]])
    * balance:(Value.t[@shape []])
  =
  let dims = Value.dims logits in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let experts = dims.:(2) in
  if batch = 0 || time = 0 || k <= 0 || k > experts
  then invalid_arg "Fox_nn.Moe.top_k: expected nonempty sequences and 1 <= k <= experts";
  let scores =
    match Value.type_ logits with
    | T Bfloat16 -> Value.cast logits Float32
    | T Float | T Float32 | T Bool | T Int64 -> logits
  in
  let probabilities = Value.softmax ~dim:2 scores in
  let ~values, ~indices = Value.top_k probabilities ~k in
  let weights =
    match Value.type_ logits with
    | T Bfloat16 -> Value.cast values Bfloat16
    | T Float | T Float32 | T Bool | T Int64 -> values
  in
  let balance =
    let dims = [: batch; time * k :] in
    let counts =
      Value.broadcast (Value.scalar_like probabilities 1.) ~dims
      |> Value.scatter_add_along_axis
           ~indices:(Value.reshape indices ~dims)
           ~dim:1
           ~size:experts
    in
    let means = Value.mean probabilities ~dims:(`Just [ 1 ]) in
    Value.scale
      (Value.sum (Value.mul counts means))
      (Float.of_int experts /. Float.of_int (batch * time * k))
  in
  ~weights, ~indices, ~balance
;;

let%fox dispatch
  ~(experts : (int[@static]))
  ~(block_size : (int[@static]))
  ~(indices : (Value.t[@shape [ batch; time; k ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : blocks:(Value.t
           [@shape
             [ ((batch * time * k) + (experts * (block_size - 1))) / block_size
             ; block_size
             ; width
             ]])
    * expert_ids:(Value.t
                 [@shape
                   [ ((batch * time * k) + (experts * (block_size - 1))) / block_size ]])
    * order:(Value.t
            [@shape
              [ ((batch * time * k) + (experts * (block_size - 1))) / block_size
              ; block_size
              ]])
  =
  if block_size <= 0 || experts <= 0
  then invalid_arg "Fox_nn.Moe.dispatch: expected positive block size and expert count";
  let dims = Value.dims indices in
  let tokens = dims.:(0) * dims.:(1) in
  let k = dims.:(2) in
  let width = (Value.dims x).:(2) in
  let assignments = tokens * k in
  let count = (assignments + (experts * (block_size - 1))) / block_size in
  let padding = (count * block_size) - assignments in
  (* Check every supplied ID before picking one ID per block. Otherwise an invalid ID in
     the middle of a block could go unnoticed. *)
  let alphabet = Value.indices (Iarray.init experts ~f:Fn.id) in
  let ids =
    Value.gather alphabet ~dim:0 ~indices |> Value.reshape ~dims:[: assignments :]
  in
  (* Stable sort leaves [block_size - 1] empty rows after each expert except the last. Any
     block containing a real row must therefore end with that row's expert ID, even when
     it starts with padding for a different expert. The final expert needs only enough
     padding to finish the last block. *)
  let ids =
    match padding with
    | 0 -> ids
    | _ ->
      (* Derive both real and padding IDs from the same small table. One range check on
         this table then covers the final IDs, independently of the route order. *)
      let extra =
        Value.reshape alphabet ~dims:[: experts; 1 :]
        |> Value.broadcast ~dims:[: experts; block_size - 1 :]
        |> Value.reshape ~dims:[: experts * (block_size - 1) :]
        |> Value.slice ~dim:0 ~start:0 ~stop:padding
      in
      Value.concat [ ids; extra ] ~dim:0
  in
  let order = Value.argsort ids ~dim:0 |> Value.reshape ~dims:[: count; block_size :] in
  let expert_ids =
    let last =
      Value.slice order ~dim:1 ~start:(block_size - 1) ~stop:block_size
      |> Value.reshape ~dims:[: count :]
    in
    Value.gather ids ~dim:0 ~indices:last
  in
  let blocks =
    Value.reshape x ~dims:[: tokens; 1; width :]
    |> Value.broadcast ~dims:[: tokens; k; width :]
    |> Value.reshape ~dims:[: assignments; width :]
    |> Value.pad ~padding:[: ~before:0, ~after:padding; ~before:0, ~after:0 :]
    |> Value.gather ~dim:0 ~indices:order
  in
  ~blocks, ~expert_ids, ~order
;;

let%fox linear
  ~(expert_ids : (Value.t[@shape [ blocks ]]))
  ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
  (x : (Value.t[@shape [ blocks; block_size; inputs ]]))
  : (Value.t[@shape [ blocks; block_size; outputs ]])
  =
  Value.matmul x (Value.gather weight ~dim:0 ~indices:expert_ids)
;;

let%fox ragged_linear
  ~(expert_ids : (Value.t[@shape [ rows ]]))
  ~(weight : (Value.t[@shape [ experts; inputs; outputs ]]))
  (x : (Value.t[@shape [ rows; 1; inputs ]]))
  : (Value.t[@shape [ rows; 1; outputs ]])
  =
  let rows = (Value.dims x).:(0) in
  let dims = Value.dims weight in
  let lhs = Value.reshape x ~dims:[: rows; dims.:(1) :] in
  Value.For_backend.ragged_dot
    ~mode:`Matmul
    ~groups:dims.:(0)
    ~ids:expert_ids
    ~lhs
    ~rhs:weight
  |> Value.reshape ~dims:[: rows; 1; dims.:(2) :]
;;

let%fox combine
  ~(weights : (Value.t[@shape [ batch; time; k ]]))
  ~(order : (Value.t[@shape [ blocks; block_size ]]))
  (x : (Value.t[@shape [ blocks; block_size; outputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let dims = Value.dims weights in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let k = dims.:(2) in
  let shape = Value.dims x in
  let outputs = shape.:(2) in
  let ordered =
    Value.scatter_add x ~dim:0 ~indices:order ~size:(shape.:(0) * shape.:(1))
    |> Value.slice ~dim:0 ~start:0 ~stop:(batch * time * k)
    |> Value.reshape ~dims:[: batch; time; k; outputs :]
  in
  Value.reshape weights ~dims:[: batch; time; k; 1 :]
  |> Value.broadcast ~dims:(Value.dims ordered)
  |> Value.mul ordered
  |> Value.sum ~dims:(`Just [ 2 ])
;;
