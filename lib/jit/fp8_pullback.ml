open! Core
open! Ox_kernel
open! Fox_core
module Env = Sparse_pullback.Env
module X = Openxla.Op
module Var = Expr.Var
module Atom = Expr.Atom

(* The two matrix products and the bias read different forms of the same gradient. Match
   from the weight product back to the activation. Count returned values as uses so we
   never bypass an observable intermediate. *)
module Graph = struct
  type t =
    { definitions : (Var.t, Value.t Atom.t Op.t) Hashtbl.t
    ; uses : (Var.t, Var.t option list) Hashtbl.t
    }

  let create (expr : Value.t Expr.t) =
    let definitions = Hashtbl.create (module Var) in
    let uses = Hashtbl.create (module Var) in
    let count output = function
      | Atom.Value _ -> ()
      | Var v -> Hashtbl.add_multi uses ~key:v ~data:output
    in
    List.iter expr.equations ~f:(fun { var; op } ->
      Hashtbl.add_exn definitions ~key:var ~data:op;
      List.iter (Op.to_list op) ~f:(count (Some var)));
    Nonempty_list.iter expr.return_vals ~f:(count None);
    { definitions; uses }
  ;;

  let get t = Hashtbl.find t.definitions

  (* The model casts projection inputs to Bfloat16 even when they already have that type.
     Reverse mode mirrors this cast on the cotangent. Never bypass a rounding. *)
  let before_identity_cast t var =
    match get t var with
    | Some (Cast (Var x, T Bfloat16)) when Shape.equal (Var.shape x) (Var.shape var) -> x
    | _ -> var
  ;;

  let only_user t var =
    match Hashtbl.find_multi t.uses var with
    | [ Some user ] -> Some user
    | _ -> None
  ;;

  let private_to t var ~user =
    Option.some_if (Option.equal Var.equal (only_user t var) (Some user)) ()
  ;;

  let other_user t var ~known =
    match Hashtbl.find_multi t.uses var with
    | [ Some x; Some y ] when Var.equal x known -> Some y
    | [ Some x; Some y ] when Var.equal y known -> Some x
    | _ -> None
  ;;

  let scalar t var ~type_ ~dims =
    match get t var with
    | Some (Broadcast { value = Value x; dims = target })
      when Iarray.equal Int.equal dims target
           && Shape.equal (Value.shape x) { type_; dims = [::] }
           && not (Value.Private.is_device x) -> Some x
    | _ -> None
  ;;
end

let require condition = Option.some_if condition ()

let scaled graph var ~dims =
  let open Option.Let_syntax in
  match Graph.get graph var with
  | Some (Binary (Mul, Var input, Var multiplier)) ->
    let%bind scale = Graph.scalar graph multiplier ~type_:(T Float32) ~dims in
    let x = Value.to_float_exn scale in
    let%map () = require Float.(is_finite x && x > 0.) in
    ~input, ~scale
  | _ -> None
;;

(* Recognize the fixed contraction input scale and the precise saturation comparison. The
   cutoff in [Fp8_layout] applies only to this expression. *)
let contraction_mask graph ~relu ~stopped ~dims =
  let open Option.Let_syntax in
  let get = Graph.get graph in
  let%bind magnitude =
    match get stopped with
    | Some (Binary (Gt, Var magnitude, Var limit)) ->
      let%bind limit = Graph.scalar graph limit ~type_:(T Float32) ~dims in
      let%map () = require (Float.equal (Value.to_float_exn limit) 448.) in
      magnitude
    | _ -> None
  in
  let%bind positive =
    match get magnitude with
    | Some (Binary (Maximum, Var x, Var y)) ->
      (match get y with
       | Some (Unary (Neg, Var z)) when Var.equal z x -> Some x
       | _ -> None)
    | _ -> None
  in
  let%bind ~input, ~scale = scaled graph positive ~dims in
  let%bind () = require (Float.equal (Value.to_float_exn scale) 2.) in
  let%bind square =
    match get input with
    | Some (Cast (Var square, T Float32)) -> Some square
    | _ -> None
  in
  match get (Graph.before_identity_cast graph square) with
  | Some (Binary (Mul, Var x, Var y)) -> require (Var.equal x relu && Var.equal y relu)
  | _ -> None
;;

let squared_relu graph ~gradient ~dims =
  let open Option.Let_syntax in
  let get = Graph.get graph in
  let zero var =
    let%bind value = Graph.scalar graph var ~type_:(T Bfloat16) ~dims in
    require (Int64.equal (Int64.bits_of_float (Value.to_float_exn value)) 0L)
  in
  let%bind ~mask, ~slope =
    match get gradient with
    | Some (Select { mask = Var mask; on_true = Var slope; on_false = Var off }) ->
      let%map () = zero off in
      ~mask, ~slope
    | _ -> None
  in
  let%bind pre =
    match get mask with
    | Some (Binary (Gt, Var x, Var y)) ->
      let%map () = zero y in
      x
    | _ -> None
  in
  (* In the active branch ReLU returns the preactivation. In the inactive branch the outer
     select discards both products, including any NaNs. *)
  let%bind ~left, ~right =
    match get slope with
    | Some (Binary (Add, Var left, Var right)) -> Some (~left, ~right)
    | _ -> None
  in
  let%bind ~relu, ~cotangent =
    match get left, get right with
    | Some (Binary (Mul, Var relu, Var cotangent)), Some (Binary (Mul, Var y, Var z))
      when Var.equal relu y && Var.equal cotangent z -> Some (~relu, ~cotangent)
    | _ -> None
  in
  let%bind () =
    match get relu with
    | Some (Select { mask = Var test; on_true = Var x; on_false = _ }) ->
      require (Var.equal test mask && Var.equal x pre)
    | _ -> None
  in
  let%bind () =
    require
      (List.for_all [ pre; cotangent; gradient ] ~f:(fun v ->
         Shape.equal (Var.shape v) { dims; type_ = T Bfloat16 }))
  in
  let%bind () = Graph.private_to graph left ~user:slope in
  let%bind () = Graph.private_to graph right ~user:slope in
  let%bind () = Graph.private_to graph slope ~user:gradient in
  (* A fixed-scale FP8 contraction selects zero when the magnitude of the scaled square
     exceeds 448. Pass its ungated cotangent directly to the kernel. Leaving this select
     outside would retain a second full-size activation per layer. *)
  let private_input =
    Option.equal Var.equal (Graph.other_user graph cotangent ~known:left) (Some right)
  in
  let selected = Graph.before_identity_cast graph cotangent in
  match get selected with
  | Some (Select { mask = Var stopped; on_true = Var off; on_false = Var incoming }) ->
    let%bind () =
      if Var.equal selected cotangent
      then Some ()
      else Graph.private_to graph selected ~user:cotangent
    in
    let%bind () = require private_input in
    let%bind () = zero off in
    let%map () = contraction_mask graph ~relu ~stopped ~dims in
    ~pre, ~cotangent:incoming, ~bounded:true, ~private_input
  | Some (Select _) -> None
  | _ -> Some (~pre, ~cotangent, ~bounded:false, ~private_input)
;;

(* A private Round_e4m3fn between multiplication by a Float32 scale and by the inverse,
   rounded back to the input type. *)
let quantized graph cast ~dims =
  let open Option.Let_syntax in
  let get = Graph.get graph in
  let%bind rescaled =
    match get cast with
    | Some (Cast (Var x, T Bfloat16)) -> Some x
    | _ -> None
  in
  let%bind ~input:rounded, ~scale:inverse = scaled graph rescaled ~dims in
  let%bind product =
    match get rounded with
    | Some (Unary (Round_e4m3fn, Var x)) -> Some x
    | _ -> None
  in
  let%bind ~input:wide, ~scale = scaled graph product ~dims in
  let%bind input =
    match get wide with
    | Some (Cast (Var x, T Float32)) -> Some x
    | _ -> None
  in
  let%bind () = Graph.private_to graph wide ~user:product in
  let%bind () = Graph.private_to graph product ~user:rounded in
  let%bind () = Graph.private_to graph rounded ~user:rescaled in
  let%map () = Graph.private_to graph rescaled ~user:cast in
  ~input, ~wide, ~rounded, ~scale, ~inverse
;;

(* In the full MLP pullback, both operands of the contraction input gradient are also used
   by another product. Rewrite a pair only when we know the uses of both layouts and the
   complete scaling and rounding sequence. *)
module Contraction = struct
  module Operand = struct
    type source =
      | Direct of Var.t
      | Wide of Var.t

    type t =
      { source : source
      ; result : Var.t
      ; scale : Value.t
      ; inverse : Value.t
      }
  end

  type t =
    { incoming : Operand.t
    ; weight : Operand.t
    }

  let bf16 x dims = Shape.equal (Var.shape x) { dims; type_ = T Bfloat16 }

  (* Scale, conversion and reciprocal must be the exact static pair used by the dot. Only
     replace intermediate values private to the two known GEMMs. *)
  let operand graph ~role ~result =
    let open Option.Let_syntax in
    let get = Graph.get graph in
    let factor = Fp8_layout.Contraction.factor role in
    let dims =
      match role with
      | Incoming -> [: 8; 2048; 768 :]
      | Weight -> [: 3072; 768 :]
    in
    let%bind () = require (bf16 result dims) in
    let%bind ~input, ~wide, ~rounded:_, ~scale, ~inverse = quantized graph result ~dims in
    let%bind () = require (bf16 input dims) in
    let%bind () =
      require
        (Float.equal (Value.to_float_exn scale) factor
         && Float.equal (Value.to_float_exn inverse) (1. /. factor))
    in
    let%map source =
      match role with
      | Incoming -> Some input
      | Weight ->
        (match get input with
         | Some (Transpose (Var source)) when bf16 source [: 768; 3072 :] -> Some source
         | _ -> None)
    in
    (* Keep the original widening when a Float32 producer could feed this operand. XLA may
       remove a Float32 -> Bfloat16 -> Float32 round trip when excess precision is
       allowed. A pointer to the intermediate Bfloat16 would force that rounding.
       Parameters and the normalization kernel already supply Bfloat16 buffers. *)
    let source =
      match get (Graph.before_identity_cast graph source) with
      | None | Some (Fused_layer_norm _) -> Operand.Direct source
      | Some _ -> Operand.Wide wide
    in
    { Operand.source; result; scale; inverse }
  ;;

  let products graph ~cotangent ~width =
    let open Option.Let_syntax in
    let get = Graph.get graph in
    let channels = 4 * width in
    let%bind () = require (bf16 cotangent [: 8; 2048; channels :]) in
    let%bind product =
      match get cotangent with
      | Some (Reshape { value = Var x; dims = _ }) when bf16 x [: 16384; channels :] ->
        Some x
      | _ -> None
    in
    let%bind () = Graph.private_to graph product ~user:cotangent in
    let%bind ~lhs, ~rhs =
      match get product with
      | Some
          (Matmul { lhs = Var lhs; rhs = Var rhs; precision = `Highest; out_type = None })
        when bf16 lhs [: 16384; width :] && bf16 rhs [: width; channels :] ->
        Some (~lhs, ~rhs)
      | _ -> None
    in
    let%bind weight =
      match get rhs with
      | Some (Transpose (Var x)) ->
        let%map () = Graph.private_to graph rhs ~user:product in
        x
      | _ -> None
    in
    let%bind forward = Graph.other_user graph weight ~known:rhs in
    let%bind dw = Graph.other_user graph lhs ~known:product in
    let%map () =
      match get forward, get dw with
      | ( Some (Matmul { lhs = Var x; rhs = Var w; precision = `Highest; out_type = None })
        , Some
            (Matmul { lhs = Var xt; rhs = Var dy; precision = `Highest; out_type = None })
        ) ->
        (match get xt with
         | Some (Transpose (Var y)) ->
           require (Var.equal x y && Var.equal w weight && Var.equal dy lhs)
         | _ -> None)
      | _ -> None
    in
    ~lhs, ~weight
  ;;

  let detect graph ~cotangent =
    let open Option.Let_syntax in
    let get = Graph.get graph in
    let%bind _ = Graph.only_user graph cotangent in
    let%bind ~lhs, ~weight = products graph ~cotangent ~width:768 in
    let%bind incoming =
      match get lhs with
      | Some (Reshape { value = Var x; dims = _ }) ->
        let%bind () = Graph.private_to graph x ~user:lhs in
        let%map dy = operand graph ~role:Incoming ~result:x in
        (* Replace the flat matrix to avoid a round trip through the batched view. *)
        { dy with result = lhs }
      | _ -> None
    in
    let%map weight = operand graph ~role:Weight ~result:weight in
    { incoming; weight }
  ;;

  (* The BF16 contraction uses the transpose of the stored matrix directly. Accept only
     the private reshape and an optional identity cast after its input gradient. *)
  let bf16_inputs graph ~cotangent ~width =
    let open Option.Let_syntax in
    let%bind () = require (width = 512 || width = 768) in
    let view = Graph.before_identity_cast graph cotangent in
    let%bind () =
      if Var.equal view cotangent
      then Some ()
      else Graph.private_to graph view ~user:cotangent
    in
    let%bind ~lhs, ~weight = products graph ~cotangent:view ~width in
    match Graph.get graph weight with
    | Some (Transpose (Var source)) when bf16 source [: width; 4 * width :] ->
      Some (~incoming:lhs, ~weight:source)
    | _ -> None
  ;;
end

type activation =
  | Squared_relu of { bounded : bool }
  | Fused_contraction of Contraction.t
  | Bf16_contraction of { weight : Var.t }
  | Rotary of
      { cos : Value.t Atom.t
      ; sin : Value.t Atom.t
      ; eps : float
      ; query_scale : float
      }

let rotary graph ~gradient ~packed ~tokens ~channels ~width ~dims =
  let open Option.Let_syntax in
  let%bind () = Graph.private_to graph packed ~user:gradient in
  match Graph.get graph packed, Var.dims packed with
  | ( Some
        (Fused_qkv
          { qkv = Var pre; cos; sin; eps; query_scale; pass = `Backward (Var cotangent) })
    , [: batch; time; 3; heads; depth :] ) ->
    let%map () =
      require
        (Qkv_kernel.supports_gradient_packing ~rows:tokens ~time ~heads ~depth
         && width = heads * 128
         && channels = 3 * heads * depth
         && batch = dims.:(0)
         && time = dims.:(1)
         && List.for_all [ pre; cotangent; packed ] ~f:(fun v ->
           Shape.equal (Var.shape v) { dims = Var.dims packed; type_ = T Bfloat16 })
         && Shape.equal (Var.shape gradient) { dims; type_ = T Bfloat16 })
    in
    ~activation:(Rotary { cos; sin; eps; query_scale }), ~pre, ~cotangent
  | _ -> None
;;

type t =
  { activation : activation
  ; tokens : int
  ; channels : int
  ; pre : Var.t
  ; cotangent : Var.t
  ; scale : Value.t
  ; inverse : Value.t
  ; sum : Var.t
  ; rounded : Var.t
  ; matrix : Var.t
  ; dw : Var.t
  }

let projection graph ~fuse ~dw ~lhs ~matrix =
  let open Option.Let_syntax in
  let get = Graph.get graph in
  let%bind ~tokens, ~channels, ~width =
    match Var.dims matrix, Var.dims lhs with
    | [: tokens; channels :], [: width; height :]
      when height = tokens && (tokens = 8192 || tokens = 16384) ->
      Some (~tokens, ~channels, ~width)
    | _ -> None
  in
  let%bind dx = Graph.other_user graph matrix ~known:dw in
  let%bind () =
    match get dx with
    | Some (Matmul { lhs = Var x; rhs; precision = _; out_type = _ }) ->
      require
        (Var.equal x matrix
         && Shape.equal
              (Atom.shape rhs)
              { dims = [: channels; width :]; type_ = T Bfloat16 })
    | _ -> None
  in
  let%bind cast =
    match get matrix with
    | Some (Reshape { value = Var x; dims = _ }) -> Some x
    | _ -> None
  in
  let dims = Var.dims cast in
  let%bind () =
    match dims with
    | [: batch; time; hidden :] ->
      require
        (hidden = channels
         && batch > 0
         && time > 0
         && batch <= tokens
         && time <= tokens
         && batch * time = tokens)
    | _ -> None
  in
  let%bind ~input:gradient, ~wide, ~rounded, ~scale, ~inverse =
    quantized graph cast ~dims
  in
  let%bind bias_input = Graph.other_user graph gradient ~known:wide in
  let%bind () =
    match get bias_input with
    | Some (Cast (Var x, T Float32)) -> require (Var.equal x gradient)
    | _ -> None
  in
  let%bind sum = Graph.only_user graph bias_input in
  let%bind () =
    match get sum with
    | Some (Sum { value = Var x; dims = `Just axes; keep_dims = true }) ->
      require
        (Var.equal x bias_input
         && List.equal Int.equal (Nonempty_list.to_list axes) [ 0; 1 ])
    | _ -> None
  in
  let%bind ~activation, ~pre, ~cotangent =
    match get gradient with
    | Some (Select _)
      when Fp8_layout.supports_squared_relu ~tokens ~channels && width = channels / 4 ->
      let%map ~pre, ~cotangent, ~bounded, ~private_input =
        squared_relu graph ~gradient ~dims
      in
      let packed = ~activation:(Squared_relu { bounded }), ~pre, ~cotangent in
      (match fuse && private_input, bounded with
       | false, _ -> packed
       | true, true ->
         (match Contraction.detect graph ~cotangent with
          | Some pair -> ~activation:(Fused_contraction pair), ~pre, ~cotangent
          | None -> packed)
       | true, false ->
         (match Contraction.bf16_inputs graph ~cotangent ~width with
          | Some (~incoming, ~weight) ->
            ~activation:(Bf16_contraction { weight }), ~pre, ~cotangent:incoming
          | None -> packed))
    | Some (Reshape { value = Var packed; dims = _ }) ->
      rotary graph ~gradient ~packed ~tokens ~channels ~width ~dims
    | _ -> None
  in
  let%map () = Graph.private_to graph cast ~user:matrix in
  { activation
  ; tokens
  ; channels
  ; pre
  ; cotangent
  ; scale
  ; inverse
  ; sum
  ; rounded
  ; matrix
  ; dw
  }
;;

let plan ?(fuse = false) (expr : Value.t Expr.t) =
  if not (Map.is_empty expr.replay_blocks)
  then []
  else (
    let graph = Graph.create expr in
    List.filter_map expr.equations ~f:(function
      | { var = dw
        ; op = Matmul { lhs = Var lhs; rhs = Var matrix; precision = _; out_type = _ }
        } -> projection graph ~fuse ~dw ~lhs ~matrix
      | _ -> None))
;;

let add
  replacements
  ~read
  ~f
  { activation
  ; tokens
  ; channels
  ; pre
  ; cotangent
  ; scale
  ; inverse
  ; sum
  ; rounded
  ; matrix
  ; dw
  }
  =
  let replace var value =
    Hashtbl.add_exn replacements ~key:var ~data:(fun env eq ->
      Map.add_exn env ~key:var ~data:(value env eq, Var.shape var))
  in
  (* Reuse both outputs from each operand pack. The ordinary projection and its weight
     gradient retain their original scaling and cuBLASLt lowering. The fused input
     gradient reads the opposite orientation of each matrix. *)
  let flat x = X.reshape_iarray x [: tokens; channels :] in
  let kernel =
    match activation with
    | Fused_contraction { incoming; weight } ->
      let prepare role ({ source; result; scale; inverse } : Contraction.Operand.t) =
        let codes = ref None in
        replace result (fun env _ ->
          let operand atom = fst (read atom ~env) in
          let matrix =
            match (role : Fp8_layout.Contraction.operand), source with
            | Incoming, (Direct v | Wide v) ->
              X.reshape_iarray (operand (Atom.Var v)) [: 16384; 768 :]
            | Weight, Direct v -> operand (Atom.Var v)
            | Weight, Wide v -> X.transpose_iarray (operand (Atom.Var v)) [: 1; 0 :]
          in
          let ~dot, ~remaining =
            Fp8_layout.Contraction.pack
              role
              ~matrix
              ~scale:(operand (Atom.Value scale))
              ~inverse:(operand (Atom.Value inverse))
          in
          codes := Some dot;
          remaining);
        fun () -> Option.value_exn !codes
      in
      let prepared_dy = prepare Incoming incoming in
      let prepared_weight = prepare Weight weight in
      fun _operand ~pre ~scale ->
        Fp8_layout.Contraction.fused
          ~incoming:(prepared_dy ())
          ~weight:(prepared_weight ())
          ~pre:(flat pre)
          ~scale
    | Bf16_contraction { weight } ->
      fun operand ~pre ~scale ->
        Fp8_layout.Contraction.bf16
          ~incoming:(operand (Atom.Var cotangent))
          ~weight:(operand (Atom.Var weight))
          ~pre:(flat pre)
          ~scale
    | Squared_relu { bounded } ->
      fun operand ~pre ~scale ->
        Fp8_layout.squared_relu
          ~bounded
          ~pre:(flat pre)
          ~cotangent:(flat (operand (Atom.Var cotangent)))
          ~scale
    | Rotary { cos; sin; eps; query_scale } ->
      fun operand ~pre ~scale ->
        Qkv_kernel.packed_gradient
          pre
          ~cos:(operand cos)
          ~sin:(operand sin)
          ~eps
          ~query_scale
          ~dy:(operand (Atom.Var cotangent))
          ~scale
  in
  (* The bias reduction can precede or follow the FP8 round. Create the kernel at the
     first use of either result, once per projection in this computation. *)
  let result = ref None in
  let get env =
    match !result with
    | Some x -> x
    | None ->
      let operand atom = fst (read atom ~env) in
      let scale = operand (Atom.Value scale) in
      let pre = operand (Atom.Var pre) in
      let outputs = kernel operand ~pre ~scale in
      result := Some outputs;
      outputs
  in
  replace sum (fun env _ ->
    X.reshape_iarray
      (X.reduce_sum_iarray (get env).bias_sums ~axes:[: 0 :])
      (Var.dims sum));
  replace rounded (fun env _ -> X.reshape_iarray (get env).by_token (Var.dims rounded));
  (* Only the weight derivative needs the other layout. Keep the existing inverse scale,
     BF16 cast and matrix product options, then restore the original view. *)
  replace dw (fun env eq ->
    let inverse = fst (read (Atom.Value inverse) ~env) in
    let scaled = X.convert (X.mul (get env).by_channel inverse) BF16 in
    let view = X.transpose_iarray scaled [: 1; 0 :] in
    let branch = Map.set env ~key:matrix ~data:(view, Var.shape matrix) in
    fst (Map.find_exn (f branch eq) dw))
;;

let specialize ~client ~mode expr ~read ~f =
  let enable ~fuse =
    match Option.bind client ~f:Openxla.Client.cuda_capability with
    | Some { major = 8; minor = 9 } ->
      let replacements = Hashtbl.create (module Var) in
      List.iter (plan ~fuse expr) ~f:(add replacements ~read ~f);
      fun env (eq : Value.t Expr.Eq.t) ->
        let lower = Hashtbl.find replacements eq.var |> Option.value ~default:f in
        lower env eq
    | _ -> f
  in
  match mode with
  | `Default -> f
  | `Packed -> enable ~fuse:false
  | `Fused -> enable ~fuse:true
;;

let%expect_test "fusion needs both native consumers and a private contraction gradient" =
  let show ?(bf16 = false) ?(width = 768) ?(batch = 8) kind =
    let channels = 4 * width in
    let time = 16384 / batch in
    let type_ =
      if Poly.equal kind `Float32 then Type.Packed.T Float32 else Type.Packed.T Bfloat16
    in
    let in_tree_def =
      Value_tree.Def.leaf_of_shape { dims = [: batch; time; width :]; type_ }
    in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun dy ->
        let dy = Value.cast dy Bfloat16 in
        let fill dims = Value.broadcast (Value.scalar_like dy 1.) ~dims in
        let codes x ~factor =
          if bf16 then x else Value.For_backend.scaled_e4m3fn x ~factor
        in
        let x = fill [: 16384; channels :] in
        let weight =
          let factor = if Poly.equal kind `Weight_scale then 256. else 512. in
          codes (Value.transpose (fill [: width; channels :])) ~factor
        in
        let incoming =
          let factor = if Poly.equal kind `Incoming_scale then 0x1p23 else 0x1p24 in
          Value.reshape (codes dy ~factor) ~dims:[: 16384; width :]
        in
        let dot = Value.matmul ~precision:`Highest in
        let forward = dot x weight in
        let dw_input = if Poly.equal kind `Other_input then Value.neg x else x in
        let dw = dot (Value.transpose dw_input) incoming in
        let precision = if Poly.equal kind `Other_precision then `Default else `Highest in
        let dh =
          Value.matmul ~precision incoming (Value.transpose weight)
          |> Value.reshape ~dims:[: batch; time; channels :]
        in
        let value =
          let both = Value.add (Value.sum forward) (Value.sum dw) in
          match kind with
          | `Shared_incoming -> Value.add both (Value.sum incoming)
          | `Shared_weight -> Value.add both (Value.sum weight)
          | `Exposed -> dh
          | _ -> both
        in
        let cotangent = if bf16 then Value.cast dh Bfloat16 else dh in
        ~value, ~gradient:(Value.neg cotangent))
      |> Expr.inline_consts ~f:Option.some
    in
    let graph = Graph.create expr in
    let cotangent =
      match Nonempty_list.last expr.return_vals with
      | Var v ->
        (match Graph.get graph v with
         | Some (Unary (Neg, Var x)) -> x
         | _ -> assert false)
      | Value _ -> assert false
    in
    let shape = function
      | Contraction.Operand.Direct x | Wide x -> Var.shape x
    in
    if bf16
    then (
      match Contraction.bf16_inputs graph ~cotangent ~width with
      | None -> print_s [%message "Fallback"]
      | Some (~incoming, ~weight) ->
        print_s
          [%message
            "BF16"
              ~incoming:(Var.dims incoming : int iarray)
              ~weight:(Var.dims weight : int iarray)])
    else (
      match Contraction.detect graph ~cotangent with
      | None -> print_s [%message "Fallback"]
      | Some { incoming; weight } ->
        print_s
          [%message
            "Pack"
              ~incoming:(shape incoming.source : Shape.t)
              ~weight:(shape weight.source : Shape.t)])
  in
  show `Supported;
  [%expect
    {|
    (Pack (incoming ((dims (8 2048 768)) (type_ Bfloat16)))
     (weight ((dims (3072 768)) (type_ Float32))))
    |}];
  show `Float32;
  [%expect
    {|
    (Pack (incoming ((dims (8 2048 768)) (type_ Float32)))
     (weight ((dims (3072 768)) (type_ Float32))))
    |}];
  show `Incoming_scale;
  [%expect {| Fallback |}];
  show `Weight_scale;
  [%expect {| Fallback |}];
  show `Other_precision;
  [%expect {| Fallback |}];
  show `Other_input;
  [%expect {| Fallback |}];
  show `Shared_incoming;
  [%expect {| Fallback |}];
  show `Shared_weight;
  [%expect {| Fallback |}];
  show `Exposed;
  [%expect {| Fallback |}];
  show ~bf16:true ~width:512 `Supported;
  [%expect {| (BF16 (incoming (16384 512)) (weight (512 2048))) |}];
  show ~bf16:true `Supported;
  [%expect {| (BF16 (incoming (16384 768)) (weight (768 3072))) |}];
  show ~bf16:true ~width:256 `Supported;
  [%expect {| Fallback |}];
  show ~bf16:true ~batch:16 `Supported;
  [%expect {| Fallback |}];
  show ~bf16:true `Exposed;
  [%expect {| Fallback |}];
  show ~bf16:true `Other_precision;
  [%expect {| Fallback |}];
  show ~bf16:true `Other_input;
  [%expect {| Fallback |}]
;;

let%expect_test "only a private squared ReLU pullback with two quantized products" =
  let show ?(tokens = 8192) ?(channels = 2048) kind =
    let width = channels / 4 in
    let dims = [: 4; tokens / 4; channels :] in
    let in_tree_def = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let fill k dims = Value.broadcast (Value.scalar_like x k) ~dims in
        let zero = fill 0. dims in
        let threshold = if Poly.equal kind `Threshold then fill 1. dims else zero in
        let mask = Value.gt x threshold in
        let relu = Value.select ~mask ~on_true:x ~on_false:zero in
        let incoming =
          let dy = Value.neg x in
          match kind with
          | `Bounded
          | `Identity
          | `Other_limit
          | `Other_input
          | `Other_scale
          | `Shared_mask ->
            let cast x = if Poly.equal kind `Identity then Value.cast x Bfloat16 else x in
            let square =
              Value.mul relu (if Poly.equal kind `Other_input then x else relu)
            in
            let factor = if Poly.equal kind `Other_scale then 4. else 2. in
            let scaled = Value.scale (Value.cast (cast square) Float32) factor in
            let limit = if Poly.equal kind `Other_limit then 447. else 448. in
            let magnitude = Value.maximum scaled (Value.neg scaled) in
            let bound = Value.broadcast (Value.scalar_like scaled limit) ~dims in
            Value.select ~mask:(Value.gt magnitude bound) ~on_true:zero ~on_false:dy
            |> cast
          | _ -> dy
        in
        let term () = Value.mul relu incoming in
        let second = if Poly.equal kind `Different then incoming else term () in
        let on_true = Value.add (term ()) second in
        let on_false = if Poly.equal kind `Leaky then incoming else zero in
        let gradient = Value.select ~mask ~on_true ~on_false in
        let axes : int Nonempty_list.t =
          if Poly.equal kind `Wrong_axes then [ 1 ] else [ 0; 1 ]
        in
        let bias = Value.sum gradient ~dims:(`Just axes) ~keep_dims:true in
        let rounded =
          match kind with
          | `Unrounded -> gradient
          | _ -> Value.For_backend.scaled_e4m3fn gradient ~factor:8192.
        in
        let matrix = Value.reshape rounded ~dims:[: tokens; channels :] in
        let dx =
          match kind with
          | `Weights_only -> matrix
          | `Wrong_width -> Value.matmul matrix (fill 1. [: channels; width + 1 :])
          | _ -> Value.matmul matrix (fill 1. [: channels; width :])
        in
        let dw = Value.matmul (fill 1. [: width; tokens :]) matrix in
        let value =
          match kind with
          | `Shared_mask -> incoming
          | `Returned -> gradient
          | `Extra -> Value.neg gradient
          | `Shared -> Value.neg matrix
          | _ -> Value.add (Value.sum bias) (Value.sum dx)
        in
        ~value, ~gradient:dw)
      |> fun expr ->
      Expr.inline_consts expr ~f:(fun v ->
        Option.some_if (Iarray.is_empty (Value.dims v)) v)
    in
    let expr =
      match kind with
      | `Replay ->
        Expr.with_replay_blocks
          expr
          (Var.Map.singleton (List.last_exn expr.equations).var 1)
      | _ -> expr
    in
    let packed =
      List.map (plan expr) ~f:(fun p ->
        match p.activation with
        | Squared_relu { bounded = true } -> `Bounded
        | Squared_relu { bounded = false } -> `Unbounded
        | Fused_contraction _ | Bf16_contraction _ -> `Fused
        | Rotary _ -> `Rotary)
    in
    print_s [%message (packed : [ `Bounded | `Unbounded | `Rotary | `Fused ] list)]
  in
  show `Supported;
  [%expect {| (packed (Unbounded)) |}];
  show ~tokens:16384 `Supported;
  [%expect {| (packed (Unbounded)) |}];
  show ~tokens:16384 ~channels:3072 `Supported;
  [%expect {| (packed (Unbounded)) |}];
  show `Bounded;
  [%expect {| (packed (Bounded)) |}];
  show `Identity;
  [%expect {| (packed (Bounded)) |}];
  show `Other_limit;
  [%expect {| (packed ()) |}];
  show `Other_input;
  [%expect {| (packed ()) |}];
  show `Other_scale;
  [%expect {| (packed ()) |}];
  show `Shared_mask;
  [%expect {| (packed ()) |}];
  show `Returned;
  [%expect {| (packed ()) |}];
  show `Extra;
  [%expect {| (packed ()) |}];
  show `Shared;
  [%expect {| (packed ()) |}];
  show `Weights_only;
  [%expect {| (packed ()) |}];
  show `Wrong_width;
  [%expect {| (packed ()) |}];
  show `Unrounded;
  [%expect {| (packed ()) |}];
  show `Replay;
  [%expect {| (packed ()) |}];
  show `Wrong_axes;
  [%expect {| (packed ()) |}];
  show `Threshold;
  [%expect {| (packed ()) |}];
  show `Leaky;
  [%expect {| (packed ()) |}];
  show `Different;
  [%expect {| (packed ()) |}];
  show ~channels:1024 `Compact;
  [%expect {| (packed ()) |}];
  show ~tokens:8188 `Partial;
  [%expect {| (packed ()) |}]
;;

let%expect_test "only the private pullback of a supported packed QKV shape" =
  let show ?(batch = 4) ?(time = 2048) ?(width = 512) ?(depth = 64) kind =
    let heads = width / 128 in
    let channels = 3 * heads * depth in
    let tokens = batch * time in
    let dims = [: batch; time; 3; heads; depth :] in
    let in_tree_def = Value_tree.Def.leaf_of_shape { dims; type_ = T Bfloat16 } in
    let expr =
      build_expr (module Value) (module Value.With_gradient) ~in_tree_def ~f:(fun x ->
        let fill dims = Value.broadcast (Value.scalar_like x 1.) ~dims in
        let table n =
          Tensor.Typed.create Float32 ~dims:[: time; depth / 2 :] n
          |> Value.of_typed_tensor
        in
        let pass =
          match kind with
          | `Forward -> `Forward
          | `Tangent -> `Tangent (Value.neg x)
          | _ -> `Backward (Value.neg x)
        in
        let packed =
          Value.For_backend.fused_qkv
            x
            ~cos:(table 1.s)
            ~sin:(table 0.s)
            ~eps:0x1p-23
            ~query_scale:1.25
            ~pass
        in
        let gradient = Value.reshape packed ~dims:[: batch; time; channels :] in
        let bias = Value.sum gradient ~dims:(`Just [ 0; 1 ]) ~keep_dims:true in
        let rounded = Value.For_backend.scaled_e4m3fn gradient ~factor:8192. in
        let matrix = Value.reshape rounded ~dims:[: tokens; channels :] in
        let dx = Value.matmul matrix (fill [: channels; width :]) in
        let dw = Value.matmul (fill [: width; tokens :]) matrix in
        let value =
          match kind with
          | `Returned -> packed
          | `Shared -> Value.neg packed
          | `Shared_gradient -> gradient
          | _ -> Value.add (Value.sum bias) (Value.sum dx)
        in
        ~value, ~gradient:dw)
      |> fun expr ->
      Expr.inline_consts expr ~f:(fun x ->
        Option.some_if (Iarray.is_empty (Value.dims x)) x)
    in
    let packed = List.length (plan expr) in
    print_s [%message (packed : int)]
  in
  show `Private;
  [%expect {| (packed 1) |}];
  show ~depth:128 `Private;
  [%expect {| (packed 1) |}];
  show ~batch:8 ~depth:64 `Private;
  [%expect {| (packed 1) |}];
  show ~batch:8 ~depth:128 `Private;
  [%expect {| (packed 1) |}];
  show ~batch:8 ~width:768 ~depth:128 `Private;
  [%expect {| (packed 1) |}];
  show ~batch:4 ~width:768 ~depth:128 `Private;
  [%expect {| (packed 0) |}];
  show ~batch:8 ~time:1024 `Private;
  [%expect {| (packed 0) |}];
  show `Forward;
  [%expect {| (packed 0) |}];
  show `Tangent;
  [%expect {| (packed 0) |}];
  show `Returned;
  [%expect {| (packed 0) |}];
  show `Shared;
  [%expect {| (packed 0) |}];
  show `Shared_gradient;
  [%expect {| (packed 0) |}]
;;
