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

(* Check before looking up a specialization. The cache key only contains shapes and types,
   so an enclosing trace can otherwise look just like a concrete invocation. *)
let concrete_inputs tree =
  let inputs = Value_tree.flatten tree in
  List.iter inputs ~f:Value.Private.check_concrete;
  inputs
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

    val prepare
      :  check_indices:bool
      -> Value.t Expr.t
      -> Value.t Expr.t * int Expr.Var.Map.t

    val snapshot
      :  ?client:Openxla.Client.t
      -> transfers:Runtime.Transfers.t
      -> Value.t list
      -> Value.t list

    val lower
      :  ?client:Openxla.Client.t
      -> Builder.t
      -> Value.t Expr.t
      -> bounds:int Expr.Var.Map.t
      -> arguments:X.t list
      -> captures:X.t list
      -> X.t list * X.t option
  end) =
struct
  let compile ?client ~print_hlo ~transfers ~result ~checked ~shapes ~captures roots =
    let computation = tuple roots in
    if print_hlo then C.to_hlo_text computation |> String.strip |> print_endline;
    let out_shapes =
      match checked with
      | true -> shapes @ [ flag_shape ]
      | false -> shapes
    in
    let run = Runtime.compile ?client ~checked ~donors:[] ~out_shapes computation in
    (* Only upload once lowering and compilation have succeeded. A single snapshot owns
       all new uploads and rolls them back together on failure. *)
    let captures = Lower.snapshot ?client ~transfers captures in
    fun inputs -> run ~transfers ~result inputs captures
  ;;

  let params ?(start = 0) builder shapes =
    List.mapi shapes ~f:(fun i shape -> Lower.parameter builder ~index:(start + i) shape)
  ;;

  let cond
    (type a b)
    (module In : Treeable.S with type t = a)
    (module Out : Treeable.S with type t = b)
    ?client
    ?(print_hlo = false)
    ?(check_indices = true)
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
      then
        raise_s
          [%message
            "Fox.cond: branch outputs differ"
              ~on_true:(def : Def.t)
              ~on_false:(no.out_tree_def : Def.t)];
      let main = Builder.create "cond" in
      let predicate = Lower.parameter main ~index:0 flag_shape in
      let input_shapes = Def.flatten in_tree_def in
      let args = params main input_shapes ~start:1 in
      let yes, yes_bounds = Lower.prepare ~check_indices yes in
      let no, no_bounds = Lower.prepare ~check_indices no in
      (* Each branch has its own order of parameters and index checks, but a shared
         capture needs just one parameter and snapshot in the outer computation. *)
      let captures =
        Map.data yes.consts @ Map.data no.consts
        |> List.stable_dedup ~compare:Value.On_id.compare
      in
      let parameters =
        params main (List.map captures ~f:Value.shape) ~start:(1 + List.length args)
        |> List.zip_exn captures
        |> Value.On_id.Map.of_alist_exn
      in
      let branch name expr ~bounds =
        let builder = Builder.create name in
        let arguments = params builder input_shapes in
        let constants = Map.data expr.Expr.consts in
        let shapes = List.map constants ~f:Value.shape in
        let operands = args @ List.map constants ~f:(Map.find_exn parameters) in
        let captures = params builder shapes ~start:(List.length args) in
        let ops, valid = Lower.lower ?client builder expr ~bounds ~arguments ~captures in
        let finish ~checked =
          let ops =
            match checked with
            | true ->
              ops
              @ [ Option.value_or_thunk valid ~default:(fun () ->
                    X.scalar_pred builder true)
                ]
            | false -> ops
          in
          tuple ops, Iarray.of_list operands
        in
        finish, Option.is_some valid
      in
      let yes_ops, yes_checked = branch "then" yes ~bounds:yes_bounds in
      let no_ops, no_checked = branch "else" no ~bounds:no_bounds in
      (* A conditional returns just the executed branch's check, including when the same
         indices are valid for one branch but invalid for the other. *)
      let checked = yes_checked || no_checked in
      let roots =
        C.conditional ~predicate ~on_true:(yes_ops ~checked) ~on_false:(no_ops ~checked)
      in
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
      Value.Private.check_concrete predicate;
      if not (Shape.equal flag_shape (Value.shape predicate))
      then invalid_arg "Fox.cond: predicate must be a scalar Bool";
      let tree = In.tree_of_t input in
      let inputs = concrete_inputs tree in
      let key = Value_tree.to_def tree in
      let run = Hashtbl.find_or_add cache key ~default:(fun () -> specialize key) in
      run (predicate :: inputs))
  ;;

  let prepend n (shape : Shape.t) = { shape with dims = Iarray.append [: n :] shape.dims }

  let scan_pair
    (type a)
    (module Pair : Treeable.S with type t = a * Value.t)
    ?client
    ?(print_hlo = false)
    ?(check_indices = true)
    ?(result = `Device)
    ?(transfers = Runtime.Transfers.create ())
    ~f
    ()
    =
    let cache = Hashtbl.create (module Def) in
    let specialize carry_def (xs : Shape.t) =
      if Iarray.is_empty xs.dims then invalid_arg "Fox.scan: expected a leading axis";
      let n = xs.dims.:(0) in
      let x =
        { xs with dims = Iarray.sub xs.dims ~pos:1 ~len:(Iarray.length xs.dims - 1) }
      in
      let pair left right = Def.pair left (Def.leaf_of_shape right) in
      (* The loop consumes the last parameter as the sequence item. Check the distinct
         trace parameters, since the caller may pass the same tensor for [init] and [xs]. *)
      let module Step_input = struct
        include Pair

        let t_of_tree tree =
          let carry, input = Pair.t_of_tree tree in
          let item = Value_tree.get_exn tree "snd" |> Value_tree.to_value_exn in
          if not (phys_equal input item)
          then invalid_arg "Fox.scan: the carry must precede the input in the step spec";
          carry, input
        ;;
      end
      in
      let expr =
        build_expr
          (module Step_input)
          (module Pair)
          ~in_tree_def:(pair carry_def x)
          ~f:(fun (carry, input) ->
            let ~carry, ~output = f ~carry ~input in
            carry, output)
      in
      let states = Def.flatten carry_def in
      let count = List.length states in
      let next = Def.get_exn expr.out_tree_def "fst" in
      if not ([%compare.equal: Def.t] next carry_def)
      then
        raise_s
          [%message
            "Fox.scan: the step changed the carry"
              ~before:(carry_def : Def.t)
              ~after:(next : Def.t)];
      let y = Def.get_exn expr.out_tree_def "snd" |> Def.flatten |> List.hd_exn in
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
          let expr, bounds = Lower.prepare ~check_indices expr in
          let captured = Map.data expr.consts in
          let capture_shapes = List.map captured ~f:Value.shape in
          let constants = params main capture_shapes ~start:(count + 1) in
          (* Append an aggregate flag only when the lowered body checks indices. The
             counter, output stack, input, state and captures keep fixed offsets. *)
          let shapes = [ index_shape; ys; xs ] @ states @ capture_shapes in
          let flag_index = List.length shapes in
          let body = Builder.create "scan_body" in
          let i, stack, sequence, rest =
            match params body shapes with
            | i :: stack :: sequence :: rest -> i, stack, sequence, rest
            | _ -> assert false
          in
          let #(state, captures) = List.split_n rest count in
          let indices = X.reshape_iarray i [: 1 :] in
          let item =
            X.index_select sequence ~axis:0 ~indices |> fun v -> X.reshape_iarray v x.dims
          in
          let results, check =
            Lower.lower ?client body expr ~bounds ~arguments:(state @ [ item ]) ~captures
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
          let with_flag fields ~f =
            match check with
            | None -> fields
            | Some check -> fields @ [ f check ]
          in
          let body =
            with_flag
              ([ X.add i (X.scalar_s64 body #1L); stack; sequence ] @ next @ captures)
              ~f:(fun check ->
                let valid = Lower.parameter body ~index:flag_index flag_shape in
                X.bit_and valid check)
            |> tuple
          in
          let init =
            with_flag
              ([ X.scalar_s64 main #0L; empty; input ] @ carry @ constants)
              ~f:(fun _ -> X.scalar_pred main true)
            |> Iarray.of_list
          in
          let cond = Builder.create "scan_condition" in
          let i = List.hd_exn (params cond (with_flag shapes ~f:(fun _ -> flag_shape))) in
          let condition = C.build (X.lt i (X.scalar_s64 cond (I64.of_int n))) in
          let result = C.while_loop ~init ~condition ~body in
          let final = Iarray.sub result ~pos:3 ~len:count |> Iarray.to_list in
          run
            captured
            ~valid:(Option.map check ~f:(fun _ -> result.:(flag_index)))
            final
            result.:(1))
      in
      fun inputs -> outputs def ~unpack:Pair.t_of_tree (execute inputs)
    in
    Staged.stage (fun ~init xs ->
      let input = Pair.tree_of_t (init, xs) in
      let inputs = concrete_inputs input in
      let key = Value_tree.to_def input in
      let run =
        Hashtbl.find_or_add cache key ~default:(fun () ->
          specialize (Def.get_exn key "fst") (Value.shape xs))
      in
      let carry, outputs = run inputs in
      ~carry, ~outputs)
  ;;
end
