open! Core

(* An effect carries the OCaml body only as far as the next active transformation. Staging
   replaces it with a nested expression and explicit operands. *)
module Scan = struct
  type t =
    { steps : int
    ; reverse : bool
    ; init : Value.t list
    ; inputs : Value.t list
    ; step :
        carry:Value.t list
        -> input:Value.t list
        -> carry:Value.t list * output:Value.t list
    }

  type result = carry:Value.t list * outputs:Value.t list

  let prepend steps (shape : Shape.t) =
    { shape with dims = Iarray.append [: steps :] shape.dims }
  ;;

  let steps x =
    let dims = Value.dims x in
    if Iarray.is_empty dims
    then invalid_arg "Fox.Control.scan: inputs need a leading axis";
    dims.:(0)
  ;;

  let shapes t =
    let item x =
      if steps x <> t.steps then invalid_arg "Fox.Control.scan: input lengths must agree";
      let shape = Value.shape x in
      let len = Iarray.length shape.dims - 1 in
      { shape with dims = Iarray.sub shape.dims ~pos:1 ~len }
    in
    List.map t.init ~f:Value.shape @ List.map t.inputs ~f:item
  ;;

  let step t values =
    let #(carry, input) = List.split_n values (List.length t.init) in
    let ~carry:next, ~output = t.step ~carry ~input in
    if not
         (List.equal
            Shape.equal
            (List.map carry ~f:Value.shape)
            (List.map next ~f:Value.shape))
    then invalid_arg "Fox.Control.scan: the carry must keep its shapes and types";
    next @ output
  ;;
end

type _ Effect.t += Scan : Scan.t -> Scan.result Effect.t

let scan t = Effect.perform (Scan t)

let handler ~(scan : Scan.t -> Scan.result) =
  let run k ~f =
    match f () with
    | result -> Effect.Deep.continue k result
    | exception exn ->
      Effect.Deep.discontinue_with_backtrace k exn (Backtrace.Exn.most_recent ())
  in
  let effc : type a. a Effect.t -> ((a, _) Effect.Deep.continuation -> _) option
    = function
    | Scan request -> Some (fun k -> run k ~f:(fun () -> scan request))
    | _ -> None
  in
  { Effect.Deep.effc }
;;

let handle ~f ~scan = Effect.Deep.try_with f () (handler ~scan)

let forwarding ~wrap ~unwrap ~handle:primitive =
  let pack = List.map ~f:wrap in
  let unpack = List.map ~f:unwrap in
  (* Re-enter the original scope so the body can also use captured coefficients. *)
  let rec body call inputs =
    let f () = unpack (call (pack inputs)) in
    primitive (handler ~scan:loop) ~f
  and loop (request : Scan.t) =
    let step ~carry ~input =
      let values = body (Scan.step request) (carry @ input) in
      let #(carry, output) = List.split_n values (List.length carry) in
      ~carry, ~output
    in
    let ~carry, ~outputs =
      scan
        { request with init = unpack request.init; inputs = unpack request.inputs; step }
    in
    ~carry:(pack carry), ~outputs:(pack outputs)
  in
  handler ~scan:loop
;;

let call_scan ~steps ~reverse ~carry ~items ~body operands =
  let #(init, rest) = List.split_n operands carry in
  let #(inputs, captures) = List.split_n rest items in
  let step ~carry ~input =
    let values = body (carry @ input @ captures) in
    let #(carry, output) = List.split_n values (List.length init) in
    ~carry, ~output
  in
  let ~carry, ~outputs = scan { steps; reverse; init; inputs; step } in
  carry @ outputs
;;
