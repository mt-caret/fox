open! Core
open! Fox_core

(* The oracle constructs a dense mask independently of the packed lengths and offsets.
   Cast before both products, then compare the BF16 values delivered to the caller. *)
let%fox step
  ~(fused : (bool[@static]))
  ~(slots_per_row : (int option[@static]))
  ~(window : (int option[@static]))
  ~(document_starts : (Value.t[@shape [ batch; time ]]))
  ~(mask : (Value.t[@shape [ batch; time; time ]]))
  ~(query : (Value.t[@shape [ batch; time; heads; depth ]]))
  ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
  ~(cotangents : (Value.t[@shape [ batch; time; heads; depth ]]))
  : output:(Value.t[@shape [ batch; time; heads; depth ]])
    * dq:(Value.t[@shape [ batch; time; heads; depth ]])
    * dk:(Value.t[@shape [ batch; time; kv_heads; depth ]])
    * dv:(Value.t[@shape [ batch; time; kv_heads; depth ]])
  =
  let%fox apply
    ~(query : (Value.t[@shape [ batch; time; heads; depth ]]))
    ~(key : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
    ~(value : (Value.t[@shape [ batch; time; kv_heads; depth ]]))
    : (Value.t[@shape [ batch; time; heads; depth ]])
    =
    match fused, slots_per_row with
    | false, _ ->
      (Fox_nn.grouped_attention ~precision:`Highest () [@fox])
        ~mask
        ~query:(Value.cast query Float32)
        ~key:(Value.cast key Float32)
        ~value:(Value.cast value Float32)
      |> fun x -> Value.cast x Bfloat16
    | true, None ->
      (Fox_nn.fused_grouped_causal_attention ?window () [@fox]) ~query ~key ~value
    | true, Some slots_per_row ->
      (Fox_nn.fused_document_attention ?window ~slots_per_row () [@fox])
        ~document_starts
        ~query
        ~key
        ~value
  in
  let ~value:output, ~cotangent:(~query:dq, ~key:dk, ~value:dv) =
    (Fox.vjp apply [@fox]) ~query ~key ~value ~cotangents
  in
  ~output, ~dq, ~dk, ~dv
;;

let check name ~expected ~actual =
  let expected = Value.to_typed_tensor_exn Bfloat16 expected in
  let actual = Value.to_typed_tensor_exn Bfloat16 actual in
  let norm = ref 0. in
  let diff = ref 0. in
  Tensor.Typed.iteri expected ~f:(fun index x ->
    let x = Bfloat16.to_float x in
    let y = Bfloat16.to_float (Tensor.Typed.get actual index) in
    norm := !norm +. (x *. x);
    diff := !diff +. ((x -. y) *. (x -. y)));
  let relative_error = Float.sqrt (!diff /. !norm) in
  if not Float.(relative_error < 0.02)
  then
    raise_s [%message "CUDA grouped attention" (name : string) (relative_error : float)]
;;

let compare ~expected:(~output, ~dq, ~dk, ~dv) ~actual:(~output:y, ~dq:q, ~dk:k, ~dv:v) =
  check "output" ~expected:output ~actual:y;
  check "dQ" ~expected:dq ~actual:q;
  check "dK" ~expected:dk ~actual:k;
  check "dV" ~expected:dv ~actual:v
;;

let inputs ~heads ~seed =
  Fox_random.normal ~type_:Bfloat16 ~dims:[: 2; 13; heads; 64 :] (Fox_random.key seed)
;;

let starts f = Tensor.init Bool ~dims:[: 2; 13 :] ~f |> Value.of_tensor

let expect_overflow f =
  match f () with
  | exception Invalid_argument message
    when String.equal message "Fox: packed attention exceeded document capacity" -> ()
  | _ -> failwith "CUDA accepted a document overrun"
;;

let exercise client ~kv_heads ~slots_per_row ~window =
  let query = inputs ~heads:6 ~seed:41 in
  let key = inputs ~heads:kv_heads ~seed:42 in
  let value = inputs ~heads:kv_heads ~seed:43 in
  let cotangents = inputs ~heads:6 ~seed:44 in
  let run ~fused =
    let apply =
      Fox.jit
        ~client
        ~check_indices:false
        ~result:`Host
        (step ~fused ~slots_per_row ~window)
    in
    fun rows ->
      let contains row i = List.mem rows.(row) i ~equal:Int.equal in
      let document_starts = starts (fun i -> contains i.:(0) i.:(1)) in
      let mask =
        Tensor.init Bool ~dims:[: 2; 13; 13 :] ~f:(fun i ->
          let row, q, k = i.:(0), i.:(1), i.:(2) in
          k <= q
          && q - k < Option.value window ~default:13
          && not (List.exists rows.(row) ~f:(fun j -> k < j && j <= q)))
        |> Value.of_tensor
      in
      apply ~document_starts ~mask ~query ~key ~value ~cotangents
  in
  let expected = run ~fused:false in
  let actual = run ~fused:true in
  let verify rows = compare ~expected:(expected rows) ~actual:(actual rows) in
  verify [| []; [ 0 ] |];
  match slots_per_row with
  | None -> ()
  | Some _ ->
    (* Three documents in one row fit when there is only one in the other. *)
    verify [| [ 0; 3; 4 ]; [] |];
    expect_overflow (fun () -> actual [| [ 3; 4 ]; [ 7 ] |]);
    verify [| [ 7 ]; [ 0; 12 ] |]
;;

let conditional client =
  let%fox choose
    ~(predicate : (Value.t[@shape []]))
    ~(document_starts : (Value.t[@shape [ 2; 13 ]]))
    ~(query : (Value.t[@shape [ 2; 13; 6; 64 ]]))
    ~(key : (Value.t[@shape [ 2; 13; 2; 64 ]]))
    ~(value : (Value.t[@shape [ 2; 13; 2; 64 ]]))
    : (Value.t[@shape [ 2; 13; 6; 64 ]])
    =
    let%fox yes (x : (Value.t[@shape [ 2; 13; 6; 64 ]]))
      : (Value.t[@shape [ 2; 13; 6; 64 ]])
      =
      (Fox_nn.fused_document_attention ~slots_per_row:2 () [@fox])
        ~document_starts
        ~query:x
        ~key
        ~value
    in
    let%fox no (x : (Value.t[@shape [ 2; 13; 6; 64 ]]))
      : (Value.t[@shape [ 2; 13; 6; 64 ]])
      =
      x
    in
    Fox.Control.cond ~predicate ~on_true:yes ~on_false:no query
  in
  let query = inputs ~heads:6 ~seed:1 in
  let invoke = Fox.jit ~client ~result:`Host choose in
  let run active =
    invoke
      ~predicate:(Value.of_tensor (Tensor.of_lit Bool active))
      ~document_starts:(starts (fun _ -> true))
      ~query
      ~key:(inputs ~heads:2 ~seed:2)
      ~value:(inputs ~heads:2 ~seed:3)
  in
  expect_overflow (fun () -> run true);
  check "inactive branch" ~expected:query ~actual:(run false)
;;

(* A single position has a unique causal value. Only the head is active, so this needs
   neither an attention JVP nor the two-token cuDNN backward. *)
let frozen_encoder client =
  let%fox head_gradient
    ~(query : (Value.t[@shape [ 1; 1; 2; 64 ]]))
    ~(key : (Value.t[@shape [ 1; 1; 1; 64 ]]))
    ~(value : (Value.t[@shape [ 1; 1; 1; 64 ]]))
    : (Value.t[@shape [ 1; 1; 2; 64 ]])
    =
    let%fox loss (head : (Value.t[@shape [ 1; 1; 2; 64 ]])) : (Value.t[@shape []]) =
      let encoded =
        (Fox_nn.fused_grouped_causal_attention () [@fox])
          ~query
          ~key
          ~value:(Value.neg value)
      in
      Value.mul head encoded |> Value.sum
    in
    (Fox.grad loss [@fox]) query
  in
  let draw seed ~heads =
    Fox_random.normal ~type_:Bfloat16 ~dims:[: 1; 1; heads; 64 :] (Fox_random.key seed)
  in
  let query = draw 1 ~heads:2 in
  let key = draw 2 ~heads:1 in
  let value = draw 3 ~heads:1 in
  let expected =
    eval ~f:(fun () -> Value.broadcast (Value.neg value) ~dims:(Value.dims query))
  in
  let actual = Fox.jit ~client ~result:`Host head_gradient ~query ~key ~value in
  check "frozen single-token encoder" ~expected ~actual
;;

let run client =
  frozen_encoder client;
  List.iter [ 6; 2; 1 ] ~f:(fun kv_heads ->
    let window = Option.some_if (kv_heads = 2) 5 in
    exercise client ~kv_heads ~slots_per_row:None ~window;
    exercise client ~kv_heads ~slots_per_row:(Some 2) ~window);
  conditional client
;;
