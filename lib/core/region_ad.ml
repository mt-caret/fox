open! Core
module PE = Partial_eval

let differentiable x =
  match Value.type_ x with
  | T Float | T Float32 | T Bfloat16 -> true
  | T Int64 | T Bool -> false
;;

let zero x =
  let dims = Value.dims x in
  if Iarray.mem dims 0 ~equal:Int.equal
  then Jvp.zero_tangent (Value.shape x)
  else (
    let scalar = { (Value.shape x) with dims = [::] } in
    Value.broadcast (Jvp.zero_tangent scalar) ~dims)
;;

let split t values =
  let #(primals, tangents) = List.split_n (Jvp.pack t values) (List.length values) in
  ~primals, ~tangents
;;

(* Only floating leaves take part in the linear computation. In particular an index vector
   is available to the derivative without occupying a slot in the cotangents. *)
let linearize t ~parent ~primals ~f =
  let count = List.length primals in
  let inputs =
    List.map primals ~f:(fun x -> PE.Partial_value.Known x)
    @ (List.filter primals ~f:differentiable
       |> List.mapi ~f:(fun i x ->
         PE.Partial_value.Unknown { name = [%string "a_%{i#Int}"]; shape = Value.shape x })
      )
  in
  PE.region parent inputs ~f:(fun inputs ->
    let outputs = Jvp.handle t ~f:(fun () -> f (Jvp.unpack t ~count inputs)) in
    let ~primals, ~tangents = split t outputs in
    primals, tangents, Staging.flat_def tangents)
;;

(* Trace the derivative once. Its captures tell us exactly which forward values are needed
   after transposition or checkpoint replay. Keep outer invariants in place, reuse the
   input stack for any item read directly, and save other locals once. *)
let derivative ~evaluate ~differentiate ~linear ~locals ~reuse =
  match linear with
  | None -> None
  | Some { PE.Linearization.expr = { parameters = []; _ }; _ } -> None
  | Some linear ->
    let body : Staging.Derivative.t = differentiate linear in
    let local =
      Map.to_alist body.consts |> List.filter ~f:(fun (_, x) -> Set.mem locals x)
    in
    let reused, saved =
      List.partition_map local ~f:(fun (var, x) ->
        match Map.find reuse x with
        | Some stack -> First (var, stack)
        | None -> Second (var, x))
    in
    let vars = List.map (reused @ saved) ~f:fst in
    let run ~residuals inputs =
      let env = Expr.Var.Map.of_alist_exn (List.zip_exn vars residuals) in
      let body =
        Expr.mapi_consts body ~f:(fun ~key ~data ->
          Map.find env key |> Option.value ~default:data)
      in
      evaluate body inputs
    in
    Some (~reuse:(List.map reused ~f:snd), ~save:(List.map saved ~f:snd), ~run)
;;

let scan ~direction ~evaluate ~differentiate t (request : Control_flow.Scan.t) =
  let { Control_flow.Scan.steps; reverse; init; inputs; step = _ } = request in
  let parent = PE.current () in
  let ~primals, ~tangents = split t (init @ inputs) in
  let count = List.length init in
  let #(init, inputs) = List.split_n (List.map primals ~f:(PE.primal parent)) count in
  let n_carry = List.count init ~f:differentiable in
  let n_input = List.count inputs ~f:differentiable in
  let info = Set_once.create () in
  let step ~carry ~input =
    let ~primals, ~linear, ~captures, ~locals =
      linearize t ~parent ~primals:(carry @ input) ~f:(Control_flow.Scan.step request)
    in
    let reuse = Value.On_id.Map.of_alist_exn (List.zip_exn input inputs) in
    let derivative = derivative ~evaluate ~differentiate ~linear ~locals ~reuse in
    let #(carry, output) = List.split_n primals count in
    Set_once.set_exn info ~here:[%here] (List.length output, captures, derivative);
    let saved =
      match derivative with
      | None -> []
      | Some (~save, ~reuse:_, ~run:_) -> save
    in
    ~carry, ~output:(output @ saved)
  in
  let ~carry, ~outputs = Control_flow.scan { steps; reverse; init; inputs; step } in
  (* A nested region's saved histories are themselves local to the enclosing step. Bind
     them along with the visible results so the outer transpose can save them. *)
  let carry = List.map carry ~f:(PE.result parent) in
  let outputs = List.map outputs ~f:(PE.result parent) in
  let n_output, captures, derivative = Set_once.get_exn info in
  let #(outputs, saved) = List.split_n outputs n_output in
  let primals = carry @ outputs in
  let floating = List.filter primals ~f:differentiable in
  let tangents =
    match derivative with
    | None -> List.map floating ~f:zero
    | Some (~reuse, ~save:_, ~run) ->
      let apply ~residuals args =
        let #(init, args) = List.split_n args n_carry in
        match direction with
        | `Reverse ->
          (* The cotangent of the final carry seeds the reverse loop. Each step also reads
             its own output cotangent and accumulates the contribution to every shared
             parameter. Write item gradients at their original time indices. *)
          let step ~carry ~input =
            let #(carry, sums) = List.split_n carry n_carry in
            let #(output, residuals) = List.split_n input (List.length args) in
            let gradients = run ~residuals (carry @ output) in
            let #(carry, rest) = List.split_n gradients n_carry in
            let #(input, gradients) = List.split_n rest n_input in
            let sums = List.map2_exn sums gradients ~f:Value.add in
            ~carry:(carry @ sums), ~output:input
          in
          let init = init @ List.map captures ~f:zero in
          let ~carry, ~outputs =
            Control_flow.scan
              { steps; reverse = not reverse; init; inputs = args @ residuals; step }
          in
          let #(carry, sums) = List.split_n carry n_carry in
          carry @ outputs @ sums
        | `Forward ->
          let #(items, captures) = List.split_n args n_input in
          let step ~carry ~input =
            let #(input, residuals) = List.split_n input n_input in
            let values = run ~residuals (carry @ input @ captures) in
            let #(carry, output) = List.split_n values n_carry in
            ~carry, ~output
          in
          let ~carry, ~outputs =
            Control_flow.scan { steps; reverse; init; inputs = items @ residuals; step }
          in
          carry @ outputs
      in
      PE.record_call
        ~tangents:(tangents @ captures)
        ~residuals:(reuse @ saved)
        ~output_shapes:(Nonempty_list.of_list_exn (List.map floating ~f:Value.shape))
        ~apply
  in
  let values = Jvp.unpack t ~count:(List.length primals) (primals @ tangents) in
  let #(carry, outputs) = List.split_n values count in
  ~carry, ~outputs
;;

let rules ~direction ~evaluate ~differentiate : Jvp.regions =
  { scan = scan ~direction ~evaluate ~differentiate }
;;
