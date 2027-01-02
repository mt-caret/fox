open! Core
open! Fox_core
module Dim = Dim
module Mesh = Mesh
module Sharding = Sharding
module Parallel = Value.Parallel
module Primitive = Primitive
module Shape = Shape
module Spec = Spec
module Tensor = Tensor
module Type = Type
module Value = Value

let eval = Fox_core.eval

module Fn = struct
  type relation =
    [ `Equal
    | `Not_equal
    | `Less
    | `Less_equal
    | `Greater
    | `Greater_equal
    ]
  [@@deriving sexp_of]

  type requirement =
    { lhs : Dim.t
    ; relation : relation
    ; rhs : Dim.t
    }
  [@@deriving sexp_of]

  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : requirement list
    }
  [@@deriving sexp_of]

  type check_shape = Value.t Spec.t -> Value.t -> Value.t

  (* OCaml labels are part of the arrow type. The PPX instantiates one polymorphic packing
     function at the result types of the original function, its gradient, and its
     value/gradient pair. Each of these also supports an extra direction or cotangent
     argument. *)
  type ('a, 'b, 'call, 'jvp, 'vjp) calls =
    { curry : ('a -> 'b) -> 'call
    ; jvp : ('a -> tangents:'a -> value:'b * tangent:'b) -> 'jvp
    ; vjp : ('a -> cotangents:'b -> value:'b * cotangent:'a) -> 'vjp
    }

  type (_, _, _, _) descriptor =
    | Fn :
        { name : string
        ; input : 'a Spec.t
        ; output : 'b Spec.t
        ; requires : requirement list
        ; body : check_shape:check_shape -> 'a -> 'b
        ; calls : 'calls
        ; grad : 'grad
        ; grad_and_value : 'both
        }
        -> ('a -> 'b, 'calls, 'grad, 'both) descriptor

  type ('a, 'b, 'call) packed =
    ( 'a
      , 'b
      , 'call
      , 'a -> tangents:'a -> value:'b * tangent:'b
      , 'a -> cotangents:'b -> value:'b * cotangent:'a )
      calls

  type ('f, 'call) with_call =
    ( 'f
      , ('a, 'b, 'call) packed
      , ('a, 'a, 'a -> 'a) packed
      , ('a, value:Value.t * gradient:'a, 'a -> value:Value.t * gradient:'a) packed )
      descriptor
    constraint 'f = 'a -> 'b

  type 'f t = ('f, 'f) with_call constraint 'f = 'a -> 'b

  let tupled_calls = { curry = Core.Fn.id; jvp = Core.Fn.id; vjp = Core.Fn.id }

  let create_with_calls
    ?(requires = [])
    ~name
    ~input
    ~output
    ~calls
    ~grad
    ~grad_and_value
    body
    =
    Fn { name; input; output; requires; body; calls; grad; grad_and_value }
  ;;

  let create_with_call ?requires ~name ~input ~output ~curry body =
    create_with_calls
      ?requires
      ~name
      ~input
      ~output
      ~calls:{ tupled_calls with curry }
      ~grad:tupled_calls
      ~grad_and_value:tupled_calls
      body
  ;;

  let create ?requires ~name ~input ~output body =
    create_with_call
      ?requires
      ~name
      ~input
      ~output
      ~curry:Core.Fn.id
      (fun ~check_shape:_ -> body)
  ;;

  let tupled (type a b) (Fn fn : (a -> b, _, _, _) descriptor) : (a -> b) t =
    Fn
      { fn with calls = tupled_calls; grad = tupled_calls; grad_and_value = tupled_calls }
  ;;

  let input (type a b) (Fn fn : (a -> b, _, _, _) descriptor) = fn.input
  let output (type a b) (Fn fn : (a -> b, _, _, _) descriptor) = fn.output

  let signature (type f) (Fn fn : (f, _, _, _) descriptor) =
    { name = fn.name
    ; input = Spec.schema fn.input
    ; output = Spec.schema fn.output
    ; requires = fn.requires
    }
  ;;

  let call (type a b) (Fn fn : (a -> b, _, _, _) descriptor) x =
    let check f =
      try f () with
      | exn -> Exn.reraise exn ("Fox function " ^ fn.name)
    in
    let check_requirements bindings =
      List.iter fn.requires ~f:(fun { lhs; relation; rhs } ->
        let left = Spec.eval_dim lhs ~bindings in
        let right = Spec.eval_dim rhs ~bindings in
        let satisfied =
          match relation with
          | `Equal -> left = right
          | `Not_equal -> left <> right
          | `Less -> left < right
          | `Less_equal -> left <= right
          | `Greater -> left > right
          | `Greater_equal -> left >= right
        in
        if not satisfied
        then
          raise_s
            [%message
              "Fox requirement failed"
                (lhs : Dim.t)
                (relation : relation)
                (rhs : Dim.t)
                (left : int)
                (right : int)])
    in
    let bindings = check (fun () -> Spec.check_input fn.input x ~check_requirements) in
    let check_shape spec v =
      check (fun () -> Spec.check_output spec v ~bindings);
      v
    in
    let result = fn.body ~check_shape x in
    check (fun () -> Spec.check_output fn.output result ~bindings);
    result
  ;;

  let curried (type a b c) (Fn fn as t : (a -> b, (a, b, c, _, _) calls, _, _) descriptor)
    =
    fn.calls.curry (call t)
  ;;

  let trace (type a b) (Fn fn as t : (a -> b, _, _, _) descriptor) ~in_tree_def =
    build_expr (Spec.treeable fn.input) (Spec.treeable fn.output) ~f:(call t) ~in_tree_def
  ;;
end

let remat (type a b) ?(policy = `Recompute) (Fn.Fn fn : (a -> b, _, _, _) Fn.descriptor) =
  Fn.Fn
    { fn with
      body =
        (fun ~check_shape -> Fox_core.remat_with_policy ~policy ~f:(fn.body ~check_shape))
    }
;;

let custom_jvp
  (type a b)
  (Fn.Fn fn : (a -> b, _, _, _) Fn.descriptor)
  ~(tangent : ((input:a * primal:b * tangent:a) -> b, _, _, _) Fn.descriptor)
  =
  let body ~check_shape input =
    let primal x =
      fn.body ~check_shape (Spec.t_of_tree fn.input x) |> Spec.tree_of_t fn.output
    in
    let tangent ~input ~primal ~tangent:dx =
      Fn.call
        tangent
        ( ~input:(Spec.t_of_tree fn.input input)
        , ~primal:(Spec.t_of_tree fn.output primal)
        , ~tangent:(Spec.t_of_tree fn.input dx) )
      |> Spec.tree_of_t fn.output
    in
    Spec.tree_of_t fn.input input
    |> Fox_core.Private.Derivatives.custom_jvp ~primal ~tangent
    |> Spec.t_of_tree fn.output
  in
  Fn.Fn { fn with body }
;;

let custom_vjp
  (type a b r)
  (Fn.Fn fn : (a -> b, _, _, _) Fn.descriptor)
  ~residuals:(saved : r Spec.t)
  ~(forward : (a -> value:b * residuals:r, _, _, _) Fn.descriptor)
  ~(backward : ((residuals:r * cotangents:b) -> a, _, _, _) Fn.descriptor)
  =
  let body ~check_shape input =
    let primal x =
      fn.body ~check_shape (Spec.t_of_tree fn.input x) |> Spec.tree_of_t fn.output
    in
    let forward x =
      let ~value, ~residuals = Fn.call forward (Spec.t_of_tree fn.input x) in
      ignore (Spec.check_input saved residuals : Spec.bindings);
      ~value:(Spec.tree_of_t fn.output value), ~residuals:(Spec.tree_of_t saved residuals)
    in
    let backward ~residuals ~cotangents =
      Fn.call
        backward
        ( ~residuals:(Spec.t_of_tree saved residuals)
        , ~cotangents:(Spec.t_of_tree fn.output cotangents) )
      |> Spec.tree_of_t fn.input
    in
    Spec.tree_of_t fn.input input
    |> Fox_core.Private.Derivatives.custom_vjp ~primal ~forward ~backward
    |> Spec.t_of_tree fn.output
  in
  Fn.Fn { fn with body }
;;

let jit_uncurried
  (type a b)
  ?client
  ?print_hlo
  ?retrace
  ?check_indices
  ?dispatch
  ?result
  ?donate
  ?transfers
  (Fn.Fn fn as t : (a -> b, _, _, _) Fn.descriptor)
  =
  Fox_jit.jit
    (Spec.treeable fn.input)
    (Spec.treeable fn.output)
    ?client
    ?print_hlo
    ?retrace
    ?check_indices
    ?dispatch
    ?result
    ?donate
    ?transfers
    ~f:(Fn.call t)
    ()
  |> Staged.unstage
;;

let map_replicas
  (type a b)
  ~client
  ~sharding
  ?print_hlo
  ?check_indices
  ?dispatch
  ?result
  ?donate
  ?transfers
  (Fn.Fn fn as t : (a -> b, _, _, _) Fn.descriptor)
  =
  Fox_jit.pmap
    (Spec.treeable fn.input)
    (Spec.treeable fn.output)
    ~client
    ?sharding
    ?print_hlo
    ?check_indices
    ?dispatch
    ?result
    ?donate
    ?transfers
    ~f:(Fn.call t)
    ()
  |> Staged.unstage
;;

let pmap ~client = map_replicas ~client ~sharding:None

let shard_map ~client ~mesh ~input ~output =
  map_replicas ~client ~sharding:(Some (~mesh, ~input, ~output))
;;

let jit
  (type a b c)
  ?client
  ?print_hlo
  ?retrace
  ?check_indices
  ?dispatch
  ?result
  ?donate
  ?transfers
  (Fn.Fn fn as t : (a -> b, (a, b, c, _, _) Fn.calls, _, _) Fn.descriptor)
  =
  fn.calls.curry
    (jit_uncurried
       ?client
       ?print_hlo
       ?retrace
       ?check_indices
       ?dispatch
       ?result
       ?donate
       ?transfers
       t)
;;

let jvp (type a b) (Fn.Fn fn as t : (a -> b, _, _, _) Fn.descriptor) =
  Fn.create_with_call
    ~curry:(fun call ->
      fn.calls.Fn.jvp (fun primals ~tangents -> call (primals, tangents)))
    ~name:("jvp " ^ fn.name)
    ~input:(Spec.pair fn.input (Spec.named "tangents" fn.input))
    ~output:
      (Spec.map
         (Spec.pair (Spec.named "value" fn.output) (Spec.named "tangent" fn.output))
         ~f:(fun (value, tangent) -> ~value, ~tangent)
         ~f_inverse:(fun (~value, ~tangent) -> value, tangent))
    ~requires:fn.requires
    (fun ~check_shape:_ (primals, tangents) ->
      Fox_core.jvp
        (Spec.treeable fn.input)
        (Spec.treeable fn.output)
        ~f:(Fn.call t)
        ~primals
        ~tangents)
;;

let vjp (type a b) (Fn.Fn fn as t : (a -> b, _, _, _) Fn.descriptor) =
  Fn.create_with_call
    ~curry:(fun call ->
      fn.calls.Fn.vjp (fun primals ~cotangents -> call (primals, cotangents)))
    ~name:("vjp " ^ fn.name)
    ~input:(Spec.pair fn.input (Spec.named "cotangents" fn.output))
    ~output:
      (Spec.map
         (Spec.pair (Spec.named "value" fn.output) (Spec.named "cotangent" fn.input))
         ~f:(fun (value, cotangent) -> ~value, ~cotangent)
         ~f_inverse:(fun (~value, ~cotangent) -> value, cotangent))
    ~requires:fn.requires
    (fun ~check_shape:_ (primals, cotangents) ->
      let value, pullback =
        Fox_core.vjp
          (Spec.treeable fn.input)
          (Spec.treeable fn.output)
          ~f:(Fn.call t)
          ~primals
      in
      ~value, ~cotangent:(pullback cotangents))
;;

let differentiate
  (type a)
  ~name
  (Fn.Fn fn as t : (a -> Value.t, _, _, _) Fn.descriptor)
  ~calls
  ~output
  ~result
  =
  Fn.create_with_calls
    ~calls:(calls fn.grad fn.grad_and_value)
    ~grad:fn.grad
    ~grad_and_value:fn.grad_and_value
    ~name:(name ^ " " ^ fn.name)
    ~input:fn.input
    ~output:(output fn.input)
    ~requires:fn.requires
    (fun ~check_shape:_ x ->
      let ~value, ~gradient =
        Fox_core.grad_and_value (Spec.treeable fn.input) ~x ~f:(fun x ->
          let y = Fn.call t x in
          let shape = Value.shape y in
          if not (Iarray.is_empty shape.dims && Type.Packed.is_float shape.type_)
          then raise_s [%message "Fox gradient requires a float scalar" (shape : Shape.t)];
          y)
      in
      result value gradient)
;;

let grad_and_value t =
  differentiate
    ~calls:(fun _ both -> both)
    ~name:"grad_and_value"
    t
    ~output:(fun input ->
      Spec.map
        (Spec.pair (Spec.named "value" Spec.scalar) (Spec.named "gradient" input))
        ~f:(fun (value, gradient) -> ~value, ~gradient)
        ~f_inverse:(fun (~value, ~gradient) -> value, gradient))
    ~result:(fun value gradient -> ~value, ~gradient)
;;

let grad t =
  differentiate
    ~calls:(fun grad _ -> grad)
    ~name:"grad"
    t
    ~output:Core.Fn.id
    ~result:(fun _ dy -> dy)
;;

module Control = struct
  module Def = Value_tree.Def
  module Flow = Fox_core.Private.Control_flow

  let cond
    (type a b c)
    ~(on_true : (a -> b, (a, b, c, _, _) Fn.calls, _, _) Fn.descriptor)
    ~(on_false : (a -> b, (a, b, c, _, _) Fn.calls, _, _) Fn.descriptor)
    ~predicate
    =
    let (Fn.Fn fn) = on_true in
    fn.calls.curry (fun input ->
      let tree = Spec.tree_of_t fn.input input in
      let def = Value_tree.to_def tree in
      let output = Set_once.create () in
      let branch f values =
        let tree =
          Value_tree.unflatten values ~def
          |> Spec.t_of_tree fn.input
          |> Fn.call f
          |> Spec.tree_of_t fn.output
        in
        let actual = Value_tree.to_def tree in
        (match Set_once.get output with
         | None -> Set_once.set_exn output ~here:[%here] actual
         | Some expected ->
           if not ([%compare.equal: Def.t] expected actual)
           then
             raise_s
               [%message
                 "Fox.Control.cond: branch outputs differ"
                   ~on_true:(expected : Def.t)
                   ~on_false:(actual : Def.t)]);
        Value_tree.flatten tree
      in
      let values =
        Flow.cond
          { predicate
          ; inputs = Value_tree.flatten tree
          ; on_true = branch on_true
          ; on_false = branch on_false
          }
      in
      Value_tree.unflatten values ~def:(Set_once.get_exn output)
      |> Spec.t_of_tree fn.output)
  ;;

  let scan
    (type a b c)
    (step : ((carry:a * input:b) -> carry:a * output:c, _, _, _) Fn.descriptor)
    ~init
    inputs
    =
    let pair tree =
      match Value_tree.to_pair tree with
      | Some fields -> fields
      | None -> invalid_arg "Fox.Control.scan: expected exactly two fields, fst and snd"
    in
    let ~first:initial, ~second:inputs =
      Spec.tree_of_t (Fn.input step) (~carry:init, ~input:inputs) |> pair
    in
    let carry_def = Value_tree.to_def initial in
    let steps =
      match Value_tree.flatten inputs with
      | [] -> invalid_arg "Fox.Control.scan: inputs need at least one tensor"
      | x :: _ -> Flow.Scan.steps x
    in
    let item_def =
      Def.map (Value_tree.to_def inputs) ~f:(fun shape ->
        let dims = shape.dims in
        if Iarray.is_empty dims || dims.:(0) <> steps
        then invalid_arg "Fox.Control.scan: input lengths must agree";
        { shape with dims = Iarray.sub dims ~pos:1 ~len:(Iarray.length dims - 1) })
    in
    let output_def = Set_once.create () in
    let result = Fn.output step in
    let step ~carry ~input =
      let args =
        Value_tree.pair
          (Value_tree.unflatten carry ~def:carry_def)
          (Value_tree.unflatten input ~def:item_def)
      in
      let ((~carry:_, ~output) as values) =
        Fn.call step (Spec.t_of_tree (Fn.input step) args)
      in
      let ~first:next, ~second:stack = Spec.tree_of_t result values |> pair in
      (* Hand-written specs can put the carry second even if both fields have the same
         shapes. Round-trip fresh identities to distinguish it from an aliased output. *)
      let probe =
        Value_tree.map args ~f:(fun (Value.T { value; type_id; shape; id = _ }) ->
          Value.create ~value ~type_id ~shape)
      in
      let ~carry, ~input:_ = Spec.t_of_tree (Fn.input step) probe in
      let first x = Value_tree.get_exn x "fst" |> Value_tree.flatten in
      if not
           (List.equal
              phys_equal
              (first probe)
              (first (Spec.tree_of_t result (~carry, ~output))))
      then invalid_arg "Fox.Control.scan: both step specs must put the carry first";
      if not ([%compare.equal: Def.t] carry_def (Value_tree.to_def next))
      then invalid_arg "Fox.Control.scan: the carry must keep its tree, shapes and types";
      Set_once.set_exn output_def ~here:[%here] (Value_tree.to_def stack);
      ~carry:(Value_tree.flatten next), ~output:(Value_tree.flatten stack)
    in
    let ~carry, ~outputs =
      Flow.scan
        { steps
        ; reverse = false
        ; init = Value_tree.flatten initial
        ; inputs = Value_tree.flatten inputs
        ; step
        }
    in
    let outputs_def =
      Def.map (Set_once.get_exn output_def) ~f:(Flow.Scan.prepend steps)
    in
    let ~carry, ~output =
      Value_tree.pair
        (Value_tree.unflatten carry ~def:carry_def)
        (Value_tree.unflatten outputs ~def:outputs_def)
      |> Spec.t_of_tree result
    in
    ~carry, ~outputs:output
  ;;
end

let cond
  (type a b c)
  ?client
  ?print_hlo
  ?check_indices
  ?result
  ?transfers
  ~(on_true : (a -> b, (a, b, c, _, _) Fn.calls, _, _) Fn.descriptor)
  ~(on_false : (a -> b, (a, b, c, _, _) Fn.calls, _, _) Fn.descriptor)
  ()
  =
  let (Fn.Fn fn) = on_true in
  let call =
    Fox_jit.cond
      (Spec.treeable fn.input)
      (Spec.treeable fn.output)
      ?client
      ?print_hlo
      ?check_indices
      ?result
      ?transfers
      ~on_true:(Fn.call on_true)
      ~on_false:(Fn.call on_false)
      ()
    |> Staged.unstage
  in
  fun ~predicate -> fn.calls.curry (call ~predicate)
;;

let scan
  (type a)
  ?client
  ?print_hlo
  ?check_indices
  ?result
  ?transfers
  (step : ((carry:a * input:Value.t) -> carry:a * output:Value.t, _, _, _) Fn.descriptor)
  =
  let pair =
    Spec.map
      (Fn.input step)
      ~f:(fun (~carry, ~input) -> carry, input)
      ~f_inverse:(fun (carry, input) -> ~carry, ~input)
  in
  Fox_jit.Private.scan_pair
    (Spec.treeable pair)
    ?client
    ?print_hlo
    ?check_indices
    ?result
    ?transfers
    ~f:(fun ~carry ~input -> Fn.call step (~carry, ~input))
    ()
  |> Staged.unstage
;;

let pmap_scan
  (type a b c)
  ~client
  ?print_hlo
  ?check_indices
  ?dispatch
  ?result
  ?donate
  ?transfers
  (step : ((carry:a * input:b) -> carry:a * output:c, _, _, _) Fn.descriptor)
  =
  let input =
    Spec.map
      (Fn.input step)
      ~f:(fun (~carry, ~input) -> carry, input)
      ~f_inverse:(fun (carry, input) -> ~carry, ~input)
  in
  let output =
    Spec.map
      (Fn.output step)
      ~f:(fun (~carry, ~output) -> carry, output)
      ~f_inverse:(fun (carry, output) -> ~carry, ~output)
  in
  let run =
    Fox_jit.pmap_scan
      (Spec.treeable input)
      (Spec.treeable output)
      ~client
      ?print_hlo
      ?check_indices
      ?dispatch
      ?result
      ?donate
      ?transfers
      ~f:(fun (carry, input) ->
        let ~carry, ~output = Fn.call step (~carry, ~input) in
        carry, output)
      ()
    |> Staged.unstage
  in
  fun shards ->
    Iarray.map shards ~f:(fun (~init, ~inputs) -> init, inputs)
    |> run
    |> Iarray.map ~f:(fun (carry, outputs) -> ~carry, ~outputs)
;;

let stack_host (type a) (module T : Treeable.S with type t = a) xs =
  let module Def = Value_tree.Def in
  let count = Iarray.length xs in
  if count = 0 then invalid_arg "Fox.stack_host: expected at least one input";
  let trees = Iarray.map xs ~f:T.tree_of_t in
  let expected = Value_tree.to_def trees.:(0) in
  Iarray.iteri trees ~f:(fun index tree ->
    let actual = Value_tree.to_def tree in
    if Def.compare expected actual <> 0
    then
      raise_s
        [%message
          "Fox.stack_host: input trees, shapes and types must agree"
            (index : int)
            (expected : Def.t)
            (actual : Def.t)]);
  let def =
    Def.map expected ~f:(fun shape ->
      { shape with dims = Iarray.append [: count :] shape.dims })
  in
  let tensor value =
    if Fox_jit.is_device value then invalid_arg "Fox.stack_host: expected a host value";
    Value.to_tensor_exn value
  in
  Iarray.to_list trees
  |> List.map ~f:Value_tree.flatten
  |> List.transpose_exn
  |> List.map ~f:(fun values ->
    List.map values ~f:tensor |> Iarray.of_list |> Tensor.stack |> Value.of_tensor)
  |> Value_tree.unflatten ~def
  |> T.t_of_tree
;;
