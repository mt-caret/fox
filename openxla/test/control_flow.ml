open! Base
open Stdlib.Bigarray
open Openxla

let s32 builder index = Op.parameter builder ~index (Shape.create_iarray S32 [::])

let factorial () =
  let c = Builder.create "continue" in
  let n = s32 c 0 in
  let _acc = s32 c 1 in
  let condition = Computation.build (Op.gt n (Op.scalar_s32 c #0l)) in
  let b = Builder.create "step" in
  let n = s32 b 0 in
  let acc = s32 b 1 in
  let body =
    Computation.tuple_iarray (stack_ [: Op.sub n (Op.scalar_s32 b #1l); Op.mul acc n :])
  in
  condition, body
;;

let run client =
  let condition, body = factorial () in
  let yes = Builder.create "after_loop" in
  let acc = s32 yes 0 in
  let yes = Computation.tuple_iarray [: acc; Op.neg acc :] in
  let no = Builder.create "without_inputs" in
  let no = Computation.tuple [| Op.scalar_s32 no #77l; Op.scalar_s32 no #88l |] in
  let main = Builder.create "dispatch" in
  let input = s32 main 0 in
  let init = stack_ [: input; Op.scalar_s32 main #1l :] in
  let state = Computation.while_loop ~init ~condition ~body in
  let predicate = Op.gt input (Op.scalar_s32 main #0l) in
  let result =
    Computation.conditional
      ~predicate
      ~on_true:(stack_ (yes, stack_ [: Op.optimization_barrier state.:(1) :]))
      ~on_false:(no, [::])
  in
  let program = Computation.tuple_iarray (Iarray.append state result) in
  let hlo = Computation.to_hlo_text program in
  List.iter [ "while("; "conditional("; "opt-barrier(" ] ~f:(fun substring ->
    assert (String.is_substring hlo ~substring));
  let executable = Executable.compile client program in
  let check n expected =
    let arg = genarray_of_array0 (Array0.of_value int32 c_layout n) in
    let results = Executable.run executable [| Buffer.of_bigarray client arg |] in
    let actual =
      Array.map results ~f:(fun result ->
        Genarray.get (Buffer.to_bigarray result ~kind:int32) [||])
    in
    [%test_eq: int32 array] actual expected
  in
  check 0l [| 0l; 1l; 77l; 88l |];
  check 4l [| 0l; 24l; 24l; -24l |];
  check 5l [| 0l; 120l; 120l; -120l |];
  let reject f =
    match f () with
    | _ -> failwith "Control flow accepted an invalid graph"
    | exception (Error _ | Invalid_argument _) -> ()
  in
  let outer = Builder.create "invalid" in
  let n = s32 outer 0 in
  let p = Op.scalar_pred outer true in
  let foreign = s32 (Builder.create "foreign") 0 in
  let loop init = Computation.while_loop ~init ~condition ~body in
  reject (fun () -> loop [::]);
  reject (fun () -> loop [: n :]);
  reject (fun () -> loop [: n; p :]);
  reject (fun () -> loop [: n; foreign :]);
  reject (fun () -> Computation.while_loop ~condition:body ~body ~init:[: n; n :]);
  reject (fun () -> Computation.while_loop ~condition ~body:condition ~init:[: n; n :]);
  let choose predicate x if_false =
    Computation.conditional ~predicate ~on_true:(yes, [: x :]) ~on_false:if_false
  in
  reject (fun () -> choose n n (no, [::]));
  reject (fun () -> choose p foreign (no, [::]));
  reject (fun () -> choose p n (condition, [: n; n :]));
  reject (fun () -> choose p n (no, [: n :]))
;;
