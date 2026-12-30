open! Core
open! Ox_kernel
open! Fox_core
module Var = Expr.Var
module X = Openxla.Op

(* [Value.gelu x] computes [z = x * round (1 / sqrt 2)], then [x * ((1 + erf z) * 0.5)].
   Its pullback uses the CDF and [erf'(z) = 2 / sqrt pi * exp (-(z * z))]. A shared
   [erf z] would keep a full activation live into the backward pass. Store the output and
   each coefficient for all BF16 input patterns once per run. Keep every operation
   involving the incoming cotangent in its original order. *)
type column =
  | Output
  | Cdf
  | Erf_derivative
[@@deriving sexp_of]

let entries = 1 lsl 16
let scale = Bfloat16.of_float (1. /. Float.sqrt 2.)
let gain = Bfloat16.of_float (2. /. Float.sqrt Float.pi)

let tabulate builder =
  let dims = [: entries :] in
  (* Keep the transcendental evaluations on the target. Folding them on the host can
     replace the GPU implementation by a different approximation. *)
  let bits = X.iota builder ~axis:0 (Openxla.Shape.create_iarray U16 dims) in
  let x = X.optimization_barrier (X.bitcast bits BF16) in
  let fill value =
    X.broadcast_in_dim_iarray
      (X.convert (X.scalar_f32 builder value) BF16)
      ~dims
      ~axes:[::]
  in
  let z = X.mul x (fill (F32.unbox (Bfloat16.to_float32 scale))) in
  let erf = X.erf z in
  let cdf = X.mul (X.add (fill #1.s) erf) (fill #0.5s) in
  let y = X.mul x cdf in
  let exp = X.exp (X.neg (X.mul z z)) in
  let derivative = X.mul exp (fill (F32.unbox (Bfloat16.to_float32 gain))) in
  let col x = X.reshape_iarray x [: entries; 1 :] in
  let factors = X.concatenate_iarray [: col cdf; col derivative :] ~axis:1 in
  match X.optimization_barrier_many [: y; factors :] with
  | [: output; factors :] -> ~output, ~factors
  | _ -> assert false
;;

let lookup (~output, ~factors) input ~column ~dims ~elements =
  let indices = X.reshape_iarray (X.convert (X.bitcast input U16) S32) [: elements :] in
  let read factor =
    let pair = X.index_select factors ~axis:0 ~indices in
    X.slice_iarray pair ~starts:[: 0; factor :] ~limits:[: elements; factor + 1 :]
  in
  let selected =
    match column with
    | Output -> X.index_select output ~axis:0 ~indices
    | Cdf -> read 0
    | Erf_derivative -> read 1
  in
  X.reshape_iarray selected dims
;;

(* A bitcast makes a BF16 rounding boundary observable. Avoid pointwise producers and
   consumers which XLA may fuse at a wider precision. *)
let boundaries (expr : Value.t Expr.t) ~get =
  let rec rounded x =
    match get x with
    | None | Some (Op.Matmul _) -> true
    | Some
        ( Reshape { value = Expr.Atom.Var v; _ }
        | Transpose (Var v)
        | Permute { value = Var v; _ } ) -> rounded v
    | _ -> false
  in
  let unrounded = Hash_set.create (module Var) in
  List.iter (List.rev expr.equations) ~f:(fun { op; var } ->
    match op with
    | Matmul _ -> ()
    | (Reshape _ | Transpose _ | Permute _ | Cast (_, T Bfloat16))
      when not (Hash_set.mem unrounded var) -> ()
    | _ ->
      List.iter (Op.to_list op) ~f:(function
        | Var v -> Hash_set.add unrounded v
        | Value _ -> ()));
  fun ~input ~output -> rounded input && not (Hash_set.mem unrounded output)
;;

(* Small tensors cannot amortize table construction. Keep empty dimensions and shapes
   outside the range of the flattened S32 gather on the normal path. *)
let elements x =
  Iarray.fold (Var.dims x) ~init:1 ~f:(fun n d ->
    if d > 0 && n <= 0x7fff_ffff / d then n * d else 0)
;;

(* Amortize preparation and the extra launches over at least 32 MiB of data. *)
let eligible x =
  match (Var.shape x).type_ with
  | T Bfloat16 -> elements x >= 1 lsl 24
  | _ -> false
;;

let plan (expr : Value.t Expr.t) =
  let open Option.Let_syntax in
  let defs =
    List.map expr.equations ~f:(fun eq -> eq.var, eq.op) |> Var.Map.of_alist_exn
  in
  let get = Map.find defs in
  let bounded = boundaries expr ~get in
  let scalar v expected =
    match get v with
    | Some (Broadcast { value = Value x; _ }) when Iarray.is_empty (Value.dims x) ->
      let type_id = Tensor.Typed.type_equal_id (Type.type_equal_id Bfloat16) in
      (match Value.coerce x ~type_id with
       | Some s -> Bfloat16.equal (Tensor.Typed.item s) expected
       | None -> false)
    | _ -> false
  in
  let unary kind v =
    match get v with
    | Some (Unary (op, Var arg)) when [%compare.equal: Op.Unary.t] kind op -> Some arg
    | _ -> None
  in
  let binary kind v =
    match get v with
    | Some (Binary (op, Var lhs, Var rhs)) when [%compare.equal: Op.Binary.t] kind op ->
      Some (~lhs, ~rhs)
    | _ -> None
  in
  let match_cdf ~input ~output cdf =
    let%bind ~lhs:sum, ~rhs:half = binary Mul cdf in
    let%bind ~lhs:one, ~rhs:erf = binary Add sum in
    let%bind z = unary Erf erf in
    let%bind ~lhs:x, ~rhs:factor = binary Mul z in
    Option.some_if
      (Var.equal input x
       && eligible x
       && bounded ~input ~output
       && scalar half (Bfloat16.of_float 0.5)
       && scalar one (Bfloat16.of_float 1.)
       && scalar factor scale)
      z
  in
  let columns = Hashtbl.create (module Var) in
  let inputs = Hashtbl.create (module Var) in
  List.iter expr.equations ~f:(function
    | { op = Binary (Mul, Var input, Var cdf); var = output } ->
      Option.iter (match_cdf ~input ~output cdf) ~f:(fun z ->
        Hashtbl.set columns ~key:output ~data:(input, Output);
        Hashtbl.set columns ~key:cdf ~data:(input, Cdf);
        Hashtbl.set inputs ~key:z ~data:input)
    | _ -> ());
  let match_derivative ~value ~multiplier =
    let%bind negative = unary Exp value in
    let%bind square = unary Neg negative in
    let%bind ~lhs, ~rhs = binary Mul square in
    if Var.equal lhs rhs && scalar multiplier gain then Hashtbl.find inputs lhs else None
  in
  List.iter expr.equations ~f:(function
    | { op = Binary (Mul, Var value, Var multiplier); var } ->
      Option.iter (match_derivative ~value ~multiplier) ~f:(fun input ->
        Hashtbl.set columns ~key:var ~data:(input, Erf_derivative))
    | _ -> ());
  columns
;;

let prepare ~client ~builder (expr : Value.t Expr.t) =
  (* XLA supports native BF16 adds and multiplies starting at SM90. On older GPUs it can
     widen intermediates and skip roundings at the table boundary. Do not introduce
     dependencies across checkpoint replay barriers. *)
  let candidate (eq : Value.t Expr.Eq.t) =
    match eq.op with
    | Unary (Erf, _) -> eligible eq.var
    | _ -> false
  in
  let device =
    if Map.is_empty expr.replay_blocks && List.exists expr.equations ~f:candidate
    then Option.bind client ~f:Openxla.Client.cuda_capability
    else None
  in
  match device with
  | Some { major; _ } when major >= 9 ->
    let table = lazy (tabulate builder) in
    let columns = plan expr in
    fun ~env result ->
      Option.map (Hashtbl.find columns result) ~f:(fun (input, column) ->
        let x = fst (Map.find_exn env input) in
        lookup
          (Lazy.force table)
          x
          ~column
          ~dims:(Var.dims input)
          ~elements:(elements input))
  | _ -> fun ~env:_ _ -> None
;;

let%expect_test "only tabulate the intended BF16 function and its derivative" =
  let show ?(type_ = Type.Packed.T Bfloat16) ?(rows = 65536) ?(embedded = true) ~f () =
    let in_tree_def = Value_tree.Def.leaf_of_shape { dims = [: rows; 256 :]; type_ } in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let value, back = vjp' ~f ~primal:x in
        let dy = Value.broadcast (Value.scalar_like x 1.) ~dims:(Value.dims value) in
        ~value, ~gradient:(back dy))
    in
    let expr = if embedded then Expr.inline_consts expr ~f:Option.some else expr in
    let columns = plan expr in
    let selected =
      List.filter_map expr.equations ~f:(fun eq ->
        Option.map (Hashtbl.find columns eq.var) ~f:snd)
    in
    print_s [%sexp (selected : column list)]
  in
  let project x =
    let weights = Value.broadcast (Value.scalar_like x 1.) ~dims:[: 256; 256 :] in
    Value.matmul x weights
  in
  show ~f:Value.gelu ();
  [%expect {| (Erf_derivative Cdf Output) |}];
  show ~f:(fun x -> project (Value.gelu (project x))) ();
  [%expect {| (Erf_derivative Cdf Output) |}];
  show ~f:(fun x -> Value.mul x (Value.erf x)) ();
  [%expect {| () |}];
  show ~f:(fun x -> Value.add (project (Value.gelu x)) (Value.erf x)) ();
  [%expect {| (Erf_derivative Cdf Output) |}];
  show ~embedded:false ~f:Value.gelu ();
  [%expect {| () |}];
  show ~rows:4 ~f:Value.gelu ();
  [%expect {| () |}];
  show ~type_:(T Float32) ~f:Value.gelu ();
  [%expect {| () |}];
  show ~f:(fun x -> Value.gelu (Value.sin x)) ();
  [%expect {| () |}];
  show ~f:(fun x -> Value.sin (Value.gelu x)) ();
  [%expect {| () |}];
  show
    ~f:(fun x ->
      let one = Value.broadcast (Value.scalar_like x 1.) ~dims:(Value.dims x) in
      let cdf = Value.scale (Value.add one (Value.erf (Value.scale x 0.75))) 0.5 in
      Value.mul x cdf)
    ();
  [%expect {| () |}]
;;

let%expect_test "gather sizes fit in S32" =
  let show dims =
    let x = { Var.name = "x"; shape = { type_ = T Bfloat16; dims } } in
    print_s [%sexp (eligible x : bool)]
  in
  show [: 0; 65536 :];
  [%expect {| false |}];
  show [: 32767; 65536 :];
  [%expect {| true |}];
  show [: 32768; 65536 :];
  [%expect {| false |}]
;;
