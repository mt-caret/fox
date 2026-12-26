open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module C = Openxla.Computation
module Builder = Openxla.Builder
module Def = Value_tree.Def

let flag_shape : Shape.t = { dims = [::]; type_ = T Bool }
let index_shape : Shape.t = { dims = [::]; type_ = T Int64 }
let tuple ops = C.tuple_iarray (Iarray.of_list ops)

let compile ?client ~print_hlo ~transfers ~result ~checked ~shapes ~captures roots =
  let computation = tuple roots in
  if print_hlo then C.to_hlo_text computation |> String.strip |> print_endline;
  let out_shapes = if checked then shapes @ [ flag_shape ] else shapes in
  let run = Runtime.compile ?client ~checked ~donors:[] ~out_shapes computation in
  fun inputs -> run ~transfers ~result inputs captures
;;

let outputs def ~unpack values =
  match Value_tree.unflatten values ~def |> unpack with
  | result -> result
  | exception exn ->
    List.iter values ~f:Runtime.release;
    raise exn
;;

module Make (Lower : sig
    val parameter : Builder.t -> index:int -> Shape.t -> X.t

    val snapshot
      :  ?client:Openxla.Client.t
      -> transfers:Runtime.Transfers.t
      -> Value.t Expr.t
      -> Value.t Expr.t

    val lower
      :  Builder.t
      -> Value.t Expr.t
      -> arguments:X.t list
      -> captures:X.t list
      -> X.t list * X.t option
  end) =
struct
  let params ?(start = 0) builder shapes =
    List.mapi shapes ~f:(fun i shape -> Lower.parameter builder ~index:(start + i) shape)
  ;;

  let cond
    (type a b)
    (module In : Treeable.S with type t = a)
    (module Out : Treeable.S with type t = b)
    ?client
    ?(print_hlo = false)
    ?(result = `Device)
    ?(transfers = Runtime.Transfers.create ())
    ~on_true
    ~on_false
    ()
    =
    let cache = Hashtbl.create (module Def) in
    let specialize in_tree_def =
      let trace f = build_expr (module In) (module Out) ~f ~in_tree_def in
      let yes, no = trace on_true, trace on_false in
      let def = yes.out_tree_def in
      if not ([%compare.equal: Def.t] def no.out_tree_def)
      then invalid_arg "Fox.cond: output shapes, types or trees differ";
      let main = Builder.create "cond" in
      let predicate = Lower.parameter main ~index:0 flag_shape in
      let input_shapes = Def.flatten in_tree_def in
      let args = params main input_shapes ~start:1 in
      let branch name expr ~start =
        let builder = Builder.create name in
        let arguments = params builder input_shapes in
        let constants = Map.data expr.Expr.consts in
        let shapes = List.map constants ~f:Value.shape in
        let operands = args @ params main shapes ~start in
        let captures = params builder shapes ~start:(List.length args) in
        let ops, valid = Lower.lower builder expr ~arguments ~captures in
        let finish ~checked =
          let ops =
            if checked
            then
              ops
              @ [ Option.value_or_thunk valid ~default:(fun () ->
                    X.scalar_pred builder true)
                ]
            else ops
          in
          tuple ops, Iarray.of_list operands
        in
        finish, Option.is_some valid
      in
      let start = 1 + List.length args in
      let yes_ops, yes_checked = branch "then" yes ~start in
      let no_ops, no_checked = branch "else" no ~start:(start + Map.length yes.consts) in
      (* A conditional returns just the executed branch's check, including when the same
         indices are valid for one branch but invalid for the other. *)
      let checked = yes_checked || no_checked in
      let roots =
        C.conditional ~predicate ~on_true:(yes_ops ~checked) ~on_false:(no_ops ~checked)
      in
      let snapshot expr = Map.data (Lower.snapshot ?client ~transfers expr).consts in
      let captures = snapshot yes @ snapshot no in
      let run =
        compile
          ?client
          ~transfers
          ~result
          ~print_hlo
          ~checked
          ~shapes:(Def.flatten def)
          ~captures
          (Iarray.to_list roots)
      in
      fun inputs -> outputs def ~unpack:Out.t_of_tree (run inputs)
    in
    Staged.stage (fun ~predicate input ->
      if not (Shape.equal flag_shape (Value.shape predicate))
      then invalid_arg "Fox.cond: predicate must be a scalar Bool";
      let tree = In.tree_of_t input in
      let key = Value_tree.to_def tree in
      let run = Hashtbl.find_or_add cache key ~default:(fun () -> specialize key) in
      run (predicate :: Value_tree.flatten tree))
  ;;

  let prepend n (shape : Shape.t) = { shape with dims = Iarray.append [: n :] shape.dims }

  let scan
    (type a)
    (module State : Treeable.S with type t = a)
    ?client
    ?(print_hlo = false)
    ?(result = `Device)
    ?(transfers = Runtime.Transfers.create ())
    ~f
    ()
    =
    let module Pair = Treeable.Tuple2 (State) (Value) in
    let cache = Hashtbl.create (module Def) in
    let specialize carry_def (xs : Shape.t) =
      if Iarray.is_empty xs.dims then invalid_arg "Fox.scan: expected a leading axis";
      let n = xs.dims.:(0) in
      let x =
        { xs with dims = Iarray.sub xs.dims ~pos:1 ~len:(Iarray.length xs.dims - 1) }
      in
      let pair left right = Def.pair left (Def.leaf_of_shape right) in
      let expr =
        build_expr
          (module Pair)
          (module Pair)
          ~in_tree_def:(pair carry_def x)
          ~f:(fun (state, x) -> f state x)
      in
      let states = Def.flatten carry_def in
      let count = List.length states in
      let y = List.last_exn (Def.flatten expr.out_tree_def) in
      if not ([%compare.equal: Def.t] expr.out_tree_def (pair carry_def y))
      then invalid_arg "Fox.scan: loop carry changed shape, type or structure";
      let ys = prepend n y in
      let def = pair carry_def ys in
      let main = Builder.create "scan" in
      let carry = params main states in
      let input = Lower.parameter main ~index:count xs in
      let zero =
        match y.type_ with
        | T Bool -> X.scalar_pred main false
        | T Int64 -> X.scalar_s64 main #0L
        | T Bfloat16 -> X.convert (X.scalar_f32 main #0.s) BF16
        | T Float32 -> X.scalar_f32 main #0.s
        | T Float -> X.scalar_f64 main #0.
      in
      let empty = X.broadcast_in_dim_iarray zero ~dims:ys.dims ~axes:[::] in
      let run captures ~valid carry result_op =
        compile
          ?client
          ~print_hlo
          ~transfers
          ~result
          ~captures
          ~shapes:(Def.flatten def)
          ~checked:(Option.is_some valid)
          (carry @ [ result_op ] @ Option.to_list valid)
      in
      let execute =
        if n = 0
        then run [] ~valid:None carry empty
        else (
          let captured = Map.data (Lower.snapshot ?client ~transfers expr).consts in
          let capture_shapes = List.map captured ~f:Value.shape in
          let constants = params main capture_shapes ~start:(count + 1) in
          (* While carries the loop counter, aggregate check, output stack and sequence,
             followed by the user's state and invariant captures. *)
          let shapes = [ index_shape; flag_shape; ys; xs ] @ states @ capture_shapes in
          let cond = Builder.create "scan_condition" in
          let i = List.hd_exn (params cond shapes) in
          let condition = C.build (X.lt i (X.scalar_s64 cond (I64.of_int n))) in
          let body = Builder.create "scan_body" in
          let i, valid, stack, sequence, rest =
            match params body shapes with
            | i :: valid :: stack :: sequence :: rest -> i, valid, stack, sequence, rest
            | _ -> assert false
          in
          let #(state, captures) = List.split_n rest count in
          let indices = X.reshape_iarray i [: 1 :] in
          let item =
            X.index_select sequence ~axis:0 ~indices |> fun v -> X.reshape_iarray v x.dims
          in
          let results, check =
            Lower.lower body expr ~arguments:(state @ [ item ]) ~captures
          in
          let #(next, output) = List.split_n results count in
          let output = List.hd_exn output in
          let update = X.reshape_iarray output (prepend 1 y).dims in
          let zero = X.scalar_s64 body #0L in
          let starts =
            Iarray.Local.init (Iarray.length ys.dims) ~f:(fun axis ->
              if axis = 0 then i else zero)
          in
          let stack = X.dynamic_update_slice stack ~update ~starts in
          let valid = Option.value_map check ~default:valid ~f:(X.bit_and valid) in
          let body =
            tuple
              ([ X.add i (X.scalar_s64 body #1L); valid; stack; sequence ]
               @ next
               @ captures)
          in
          let init =
            Iarray.of_list
              ([ X.scalar_s64 main #0L; X.scalar_pred main true; empty; input ]
               @ carry
               @ constants)
          in
          let result = C.while_loop ~init ~condition ~body in
          let final = Iarray.sub result ~pos:4 ~len:count |> Iarray.to_list in
          run
            captured
            ~valid:(Option.map check ~f:(fun _ -> result.:(1)))
            final
            result.:(2))
      in
      fun inputs -> outputs def ~unpack:Pair.t_of_tree (execute inputs)
    in
    Staged.stage (fun ~init xs ->
      let input = Pair.tree_of_t (init, xs) in
      let key = Value_tree.to_def input in
      let run =
        Hashtbl.find_or_add cache key ~default:(fun () ->
          specialize (State.tree_of_t init |> Value_tree.to_def) (Value.shape xs))
      in
      run (Value_tree.flatten input))
  ;;
end
