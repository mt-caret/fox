open! Core
module PE = Partial_eval

let differentiable = Jvp.differentiable
let zero x = Jvp.broadcast_zero (Value.shape x)

let split t values =
  let #(primals, tangents) = List.split_n (Jvp.pack t values) (List.length values) in
  ~primals, ~tangents
;;

(* Allocate parameters only for active inputs. Giving a frozen input its own tangent would
   force derivatives of every primitive that consumes it. *)
let linearize t ~parent ~primals ~active ~f =
  let inputs =
    List.map primals ~f:(fun x -> PE.Partial_value.Known x)
    @ (List.zip_exn primals active
       |> List.filter_map ~f:(fun (x, active) -> Option.some_if active x)
       |> List.mapi ~f:(fun i x ->
         PE.Partial_value.Unknown { name = [%string "a_%{i#Int}"]; shape = Value.shape x })
      )
  in
  let activity = Set_once.create () in
  let region =
    PE.region parent inputs ~f:(fun inputs ->
      let outputs = Jvp.handle t ~f:(fun () -> f (Jvp.unpack_inputs t ~active inputs)) in
      Set_once.set_exn activity ~here:[%here] (Jvp.activity t outputs);
      let ~primals, ~tangents = split t outputs in
      primals, tangents, Staging.flat_def tangents)
  in
  ~region, ~activity:(Set_once.get_exn activity)
;;

(* Trace the derivative once. Its captures tell us exactly which forward values are needed
   after transposition or checkpoint replay. Keep outer invariants in place, reuse the
   input stack for any item read directly, and save other locals once. *)
let derivative ~evaluate ~differentiate ~linear ~locals ~reuse =
  match linear with
  | None -> None
  | Some { PE.Linearization.expr = { parameters = []; _ }; _ } -> None
  | Some linear ->
    let (body, marks) : Staging.Derivative.t = differentiate linear in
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
      evaluate (body, marks) inputs
    in
    Some (~reuse:(List.map reused ~f:snd), ~save:(List.map saved ~f:snd), ~run)
;;

let scan ~direction ~evaluate ~differentiate t (request : Control_flow.Scan.t) =
  let { Control_flow.Scan.steps; reverse; init; inputs; step = _ } = request in
  let parent = PE.current () in
  let ~primals:init, ~tangents:carry_tangents = split t init in
  let ~primals:inputs, ~tangents:input_tangents, ~active = Jvp.split_inputs t inputs in
  let active = List.map init ~f:differentiable @ active in
  let count = List.length init in
  let init = List.map init ~f:(PE.primal parent) in
  let inputs = List.map inputs ~f:(PE.primal parent) in
  let n_carry = List.length carry_tangents in
  let n_input = List.length input_tangents in
  let info = Set_once.create () in
  let step ~carry ~input =
    let ~region:(~primals, ~linear, ~captures, ~locals), ~activity =
      linearize
        t
        ~parent
        ~primals:(carry @ input)
        ~active
        ~f:(Control_flow.Scan.step request)
    in
    let reuse = Value.On_id.Map.of_alist_exn (List.zip_exn input inputs) in
    let derivative = derivative ~evaluate ~differentiate ~linear ~locals ~reuse in
    let #(carry, output) = List.split_n primals count in
    Set_once.set_exn info ~here:[%here] (List.drop activity count, captures, derivative);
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
  let output_activity, captures, derivative = Set_once.get_exn info in
  let #(outputs, saved) = List.split_n outputs (List.length output_activity) in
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
        ~tangents:(carry_tangents @ input_tangents @ captures)
        ~residuals:(reuse @ saved)
        ~output_shapes:(Nonempty_list.of_list_exn (List.map floating ~f:Value.shape))
        ~apply
  in
  let ~carry:carry_active, ~outputs:outputs_active =
    Jvp.scan_activity t ~steps ~init:request.init ~outputs:output_activity
  in
  let values =
    Jvp.unpack_results t ~active:(carry_active @ outputs_active) (primals @ tangents)
  in
  let #(carry, outputs) = List.split_n values count in
  ~carry, ~outputs
;;

module Branch = struct
  type t =
    { body : Staging.Derivative.t
    ; activity : bool list
    ; captures : Value.t list
    ; saved : Value.t list
    ; run : (residuals:Value.t list -> Value.t list -> Value.t list) option
    }

  let trace t ~parent ~stage ~evaluate ~differentiate ~inputs ~active ~f =
    let info = Set_once.create () in
    let body =
      stage ~shapes:(List.map inputs ~f:Value.shape) ~f:(fun args ->
        let ~region:(~primals, ~linear, ~captures, ~locals), ~activity =
          linearize t ~parent ~primals:args ~active ~f
        in
        let reuse = Value.On_id.Map.of_alist_exn (List.zip_exn args inputs) in
        let ~reuse, ~saved, ~run =
          match derivative ~evaluate ~differentiate ~linear ~locals ~reuse with
          | None -> ~reuse:[], ~saved:[], ~run:None
          | Some (~reuse, ~save, ~run) -> ~reuse, ~saved:save, ~run:(Some run)
        in
        Set_once.set_exn info ~here:[%here] (~activity, ~captures, ~reuse, ~saved, ~run);
        primals @ saved)
    in
    let ~activity, ~captures, ~reuse, ~saved, ~run = Set_once.get_exn info in
    { body; activity; captures; saved; run }, reuse
  ;;
end

let cond ~direction ~trace ~evaluate ~differentiate t (request : Control_flow.Cond.t) =
  let parent = PE.current () in
  let predicate =
    PE.primal parent (Jvp.lift t request.predicate |> Jvp.Dual_number.primal)
  in
  let ~primals, ~tangents, ~active = Jvp.split_inputs t request.inputs in
  let inputs = List.map primals ~f:(PE.primal parent) in
  let branch =
    Branch.trace t ~parent ~stage:trace ~evaluate ~differentiate ~inputs ~active
  in
  let yes, yes_inputs = branch ~f:request.on_true in
  let no, no_inputs = branch ~f:request.on_false in
  let active = List.map2_exn yes.activity no.activity ~f:( || ) in
  let count = List.length active in
  (* Both arms must have one output signature. Reserve a separate residual slice for each
     and fill the other with zeros. Only the selected body ever executes. *)
  let on_true args = evaluate yes.body args @ List.map no.saved ~f:zero in
  let on_false args =
    let #(outputs, saved) = List.split_n (evaluate no.body args) count in
    outputs @ List.map yes.saved ~f:zero @ saved
  in
  let values =
    Control_flow.cond { predicate; inputs; on_true; on_false }
    |> List.map ~f:(PE.result parent)
  in
  let #(outputs, saved) = List.split_n values count in
  let floating = List.filter outputs ~f:differentiable in
  let derivatives =
    match yes.run, no.run with
    | None, None -> List.map floating ~f:zero
    | _ ->
      (* Pass reused operands through partial evaluation too. Closing over them would
         retain intermediates that an enclosing checkpoint can recompute. *)
      let #(yes_saved, no_saved) = List.split_n saved (List.length yes.saved) in
      let n_left = List.length yes_inputs + List.length yes_saved in
      let apply ~residuals args =
        let predicate = List.hd_exn residuals in
        let #(left, right) = List.split_n (List.tl_exn residuals) n_left in
        let n_input = List.length tangents in
        let n_yes = List.length yes.captures in
        let run ~positive args =
          let residuals, branch = if positive then left, yes else right, no in
          let eval args ~zeros =
            match branch.run with
            | None -> List.map zeros ~f:zero
            | Some run -> run ~residuals args
          in
          match direction with
          | `Forward ->
            let #(args, captures) = List.split_n args n_input in
            let #(left, right) = List.split_n captures n_yes in
            eval (args @ if positive then left else right) ~zeros:floating
          | `Reverse ->
            let gradients = eval args ~zeros:tangents in
            if positive
            then gradients @ List.map no.captures ~f:zero
            else (
              let #(gradients, captures) = List.split_n gradients n_input in
              gradients @ List.map yes.captures ~f:zero @ captures)
        in
        Control_flow.cond
          { predicate
          ; inputs = args
          ; on_true = run ~positive:true
          ; on_false = run ~positive:false
          }
      in
      PE.record_call
        ~tangents:(tangents @ yes.captures @ no.captures)
        ~residuals:(predicate :: (yes_inputs @ yes_saved @ no_inputs @ no_saved))
        ~output_shapes:(Nonempty_list.of_list_exn (List.map floating ~f:Value.shape))
        ~apply
  in
  Jvp.unpack_results t ~active (outputs @ derivatives)
;;

let rules ~direction ~trace ~evaluate ~differentiate : Jvp.regions =
  { scan = scan ~direction ~evaluate ~differentiate
  ; cond = cond ~direction ~trace ~evaluate ~differentiate
  }
;;
