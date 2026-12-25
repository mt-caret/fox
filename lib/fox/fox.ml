open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

module Fn = struct
  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : (Dim.t * Dim.t) list
    }
  [@@deriving sexp_of]

  type check_shape = Value.t Spec.t -> Value.t -> Value.t

  type (_, _) with_call =
    | Fn :
        { name : string
        ; input : 'a Spec.t
        ; output : 'b Spec.t
        ; requires : (Dim.t * Dim.t) list
        ; body : check_shape:check_shape -> 'a -> 'b
        ; curry : ('a -> 'b) -> 'call
        }
        -> ('a -> 'b, 'call) with_call

  type 'f t = ('f, 'f) with_call

  let create_with_call ?(requires = []) ~name ~input ~output ~curry body =
    Fn { name; input; output; requires; body; curry }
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

  let tupled (type a b) (Fn fn : (a -> b, _) with_call) : (a -> b) t =
    Fn { fn with curry = Core.Fn.id }
  ;;

  let input (type a b) (Fn fn : (a -> b, _) with_call) = fn.input
  let output (type a b) (Fn fn : (a -> b, _) with_call) = fn.output

  let signature (type f) (Fn fn : (f, _) with_call) =
    { name = fn.name
    ; input = Spec.schema fn.input
    ; output = Spec.schema fn.output
    ; requires = fn.requires
    }
  ;;

  let call (type a b) (Fn fn : (a -> b, _) with_call) x =
    let check f =
      try f () with
      | exn -> Exn.reraise exn ("Fox function " ^ fn.name)
    in
    let bindings =
      check (fun () ->
        let bindings = Spec.check_input fn.input x in
        List.iter fn.requires ~f:(fun (lhs, rhs) ->
          let left = Dim.eval lhs ~bindings
          and right = Dim.eval rhs ~bindings in
          if left <> right
          then
            raise_s
              [%message
                "Fox requirement failed"
                  (lhs : Dim.t)
                  (rhs : Dim.t)
                  (left : int)
                  (right : int)]);
        bindings)
    in
    let check_shape spec v =
      check (fun () -> Spec.check_output spec v ~bindings);
      v
    in
    let result = fn.body ~check_shape x in
    check (fun () -> Spec.check_output fn.output result ~bindings);
    result
  ;;

  let curried (type a b c) (Fn fn as t : (a -> b, c) with_call) = fn.curry (call t)

  let trace (type a b) (Fn fn as t : (a -> b, _) with_call) ~in_tree_def =
    build_expr (Spec.treeable fn.input) (Spec.treeable fn.output) ~f:(call t) ~in_tree_def
  ;;
end

let jit_uncurried (type a b) ?print_hlo (Fn.Fn fn as t : (a -> b, _) Fn.with_call) =
  Fox_jit.jit
    (Spec.treeable fn.input)
    (Spec.treeable fn.output)
    ?print_hlo
    ~f:(Fn.call t)
    ()
  |> Staged.unstage
;;

let jit (type a b c) ?print_hlo (Fn.Fn fn as t : (a -> b, c) Fn.with_call) =
  fn.curry (jit_uncurried ?print_hlo t)
;;

let jvp (type a b) (Fn.Fn fn as t : (a -> b, _) Fn.with_call) =
  Fn.create
    ~name:("jvp " ^ fn.name)
    ~input:(Spec.pair fn.input fn.input)
    ~output:(Spec.pair fn.output fn.output)
    ~requires:fn.requires
    (fun (primals, tangents) ->
       Fox_core.jvp
         (Spec.treeable fn.input)
         (Spec.treeable fn.output)
         ~f:(Fn.call t)
         ~primals
         ~tangents)
;;

let vjp (type a b) (Fn.Fn fn as t : (a -> b, _) Fn.with_call) =
  Fn.create
    ~name:("vjp " ^ fn.name)
    ~input:(Spec.pair fn.input fn.output)
    ~output:(Spec.pair fn.output fn.input)
    ~requires:fn.requires
    (fun (primals, cotangents) ->
       let y, pullback =
         Fox_core.vjp
           (Spec.treeable fn.input)
           (Spec.treeable fn.output)
           ~f:(Fn.call t)
           ~primals
       in
       y, pullback cotangents)
;;

let differentiate
  (type a)
  ~name
  (Fn.Fn fn as t : (a -> Value.t, _) Fn.with_call)
  ~output
  ~result
  =
  Fn.create
    ~name:(name ^ " " ^ fn.name)
    ~input:fn.input
    ~output:(output fn.input)
    ~requires:fn.requires
    (fun x ->
      let value, gradient =
        Fox_core.grad_and_value (Spec.treeable fn.input) ~x ~f:(fun x ->
          let y = Fn.call t x in
          (match Value.shape y with
           | { dims = [::]; type_ = T Float } -> ()
           | shape ->
             raise_s [%message "Fox gradient requires a float scalar" (shape : Shape.t)]);
          y)
      in
      result value gradient)
;;

let grad_and_value t =
  differentiate
    ~name:"grad_and_value"
    t
    ~output:(Spec.pair Spec.scalar)
    ~result:(fun y dy -> y, dy)
;;

let grad t = differentiate ~name:"grad" t ~output:Core.Fn.id ~result:(fun _ dy -> dy)
