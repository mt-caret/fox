open! Core
open! Fox_core
module Dim = Dim
module Spec = Spec

module Wrt = struct
  type ('a, 'p) t =
    { get : 'a -> 'p
    ; set : 'a -> 'p -> 'a
    ; spec : 'a Spec.t -> 'p Spec.t
    }

  let all = { get = Fn.id; set = (fun _ x -> x); spec = Fn.id }
end

module Fn = struct
  type signature =
    { name : string
    ; input : Spec.Schema.t
    ; output : Spec.Schema.t
    ; requires : (Dim.t * Dim.t) list
    }
  [@@deriving sexp_of]

  type _ t =
    | Fn :
        { name : string
        ; input : 'a Spec.t
        ; output : 'b Spec.t
        ; requires : (Dim.t * Dim.t) list
        ; body : 'a -> 'b
        }
        -> ('a -> 'b) t

  let create ?(requires = []) ~name ~input ~output body =
    Fn { name; input; output; requires; body }
  ;;

  let input (type a b) (Fn fn : (a -> b) t) = fn.input
  let output (type a b) (Fn fn : (a -> b) t) = fn.output

  let signature (type f) (Fn fn : f t) =
    { name = fn.name
    ; input = Spec.schema fn.input
    ; output = Spec.schema fn.output
    ; requires = fn.requires
    }
  ;;

  let call (type a b) (Fn fn : (a -> b) t) x =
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
    let result = fn.body x in
    check (fun () -> Spec.check_output fn.output result ~bindings);
    result
  ;;

  let trace (type a b) (Fn fn as t : (a -> b) t) ~in_tree_def =
    build_expr (Spec.treeable fn.input) (Spec.treeable fn.output) ~f:(call t) ~in_tree_def
  ;;
end

let jit (type a b) ?print_hlo (Fn.Fn fn as t : (a -> b) Fn.t) =
  Fox_jit.jit
    (Spec.treeable fn.input)
    (Spec.treeable fn.output)
    ?print_hlo
    ~f:(Fn.call t)
    ()
  |> Staged.unstage
;;

let jvp (type a b) (Fn.Fn fn as t : (a -> b) Fn.t) =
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

let vjp (type a b) (Fn.Fn fn as t : (a -> b) Fn.t) =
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
  (type a p)
  ~name
  ~(wrt : (a, p) Wrt.t)
  (Fn.Fn fn as t : (a -> Value.t) Fn.t)
  ~output
  ~result
  =
  let param = wrt.spec fn.input in
  Fn.create
    ~name:(name ^ " " ^ fn.name)
    ~input:fn.input
    ~output:(output param)
    ~requires:fn.requires
    (fun args ->
      let value, gradient =
        Fox_core.grad_and_value (Spec.treeable param) ~x:(wrt.get args) ~f:(fun x ->
          let y = Fn.call t (wrt.set args x) in
          (match Value.shape y with
           | { dims = [::]; type_ = T Float } -> ()
           | shape ->
             raise_s [%message "Fox gradient requires a float scalar" (shape : Shape.t)]);
          y)
      in
      result value gradient)
;;

let grad_and_value ~wrt t =
  differentiate
    ~name:"grad_and_value"
    ~wrt
    t
    ~output:(Spec.pair Spec.scalar)
    ~result:(fun y dy -> y, dy)
;;

let grad ~wrt t =
  differentiate ~name:"grad" ~wrt t ~output:Core.Fn.id ~result:(fun _ dy -> dy)
;;
