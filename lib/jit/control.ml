open! Core
open! Ox_kernel
open! Fox_core
module X = Openxla.Op
module C = Openxla.Computation
module Builder = Openxla.Builder
module Def = Value_tree.Def

let flag_shape : Shape.t = { dims = [::]; type_ = T Bool }
let tuple ops = C.tuple_iarray (Iarray.of_list ops)

type branch =
  { builder : Openxla.Builder.t
  ; operands : Openxla.Op.t list
  ; outputs : Openxla.Op.t list
  ; valid : Device_check.t option
  }

(* Return just the executed branch's check. An unchecked arm contributes true when its
   sibling has a check. The outer launchers and staged calls share this rule. *)
let conditional ~predicate ~on_true ~on_false =
  let check = Device_check.common ~on_true:on_true.valid ~on_false:on_false.valid in
  let branch { builder; operands; outputs; valid } =
    let outputs =
      match check with
      | None -> outputs
      | Some kind -> outputs @ [ Device_check.align builder kind valid ]
    in
    tuple outputs, Iarray.of_list operands
  in
  let roots =
    C.conditional ~predicate ~on_true:(branch on_true) ~on_false:(branch on_false)
    |> Iarray.to_list
  in
  match check with
  | None -> ~outputs:roots, ~valid:None
  | Some kind ->
    let #(outputs, flags) = List.split_n roots (List.length on_true.outputs) in
    ~outputs, ~valid:(Some { Device_check.kind; valid = List.hd_exn flags })
;;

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
    type bounds

    val unchecked : bounds
    val parameter : Builder.t -> index:int -> Shape.t -> X.t
    val prepare : check_indices:bool -> Value.t Expr.t -> Value.t Expr.t * bounds

    val snapshot
      :  ?client:Openxla.Client.t
      -> transfers:Runtime.Transfers.t
      -> Value.t list
      -> Value.t list

    val lower
      :  ?client:Openxla.Client.t
      -> print_hlo:bool
      -> Builder.t
      -> Value.t Expr.t
      -> bounds:bounds
      -> arguments:X.t list
      -> captures:X.t list
      -> X.t list * Device_check.t option
  end) =
struct
  let compile ?client ~print_hlo ~transfers ~result ~valid ~shapes ~captures main roots =
    let ~outputs, ~out_shapes, ~check =
      Device_check.finish main ~replicas:1 ~outputs:roots ~shapes valid
    in
    let computation = tuple outputs in
    if print_hlo then C.to_hlo_text computation |> String.strip |> print_endline;
    let run = Runtime.compile ?client ~check ~donors:[] ~out_shapes computation in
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
        let ops, valid =
          Lower.lower ?client ~print_hlo builder expr ~bounds ~arguments ~captures
        in
        { builder; operands; outputs = ops; valid }
      in
      let ~outputs:roots, ~valid =
        conditional
          ~predicate
          ~on_true:(branch "then" yes ~bounds:yes_bounds)
          ~on_false:(branch "else" no ~bounds:no_bounds)
      in
      let run =
        compile
          ?client
          ~transfers
          ~result
          ~print_hlo
          ~valid
          ~shapes:(Def.flatten def)
          ~captures
          main
          roots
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
      let next = Def.get_exn expr.out_tree_def "fst" in
      if not ([%compare.equal: Def.t] next carry_def)
      then
        raise_s
          [%message
            "Fox.scan: the step changed the carry"
              ~before:(carry_def : Def.t)
              ~after:(next : Def.t)];
      let y = Def.get_exn expr.out_tree_def "snd" |> Def.flatten |> List.hd_exn in
      let ys = Scan_loop.prepend n y in
      let def = pair carry_def ys in
      let main = Builder.create "scan" in
      let expr, bounds =
        if n = 0 then expr, Lower.unchecked else Lower.prepare ~check_indices expr
      in
      let captures = if n = 0 then [] else Map.data expr.consts in
      let roots, valid =
        Scan_loop.lower
          main
          ~parameter:Lower.parameter
          ~steps:n
          ~carry:states
          ~items:[ x ]
          ~outputs:[ y ]
          ~captures:(List.map captures ~f:Value.shape)
          ~step:(fun body ~arguments ~captures ->
            Lower.lower ?client ~print_hlo body expr ~bounds ~arguments ~captures)
      in
      let execute =
        compile
          ?client
          ~print_hlo
          ~transfers
          ~result
          ~captures
          ~shapes:(Def.flatten def)
          ~valid
          main
          roots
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
