open! Base
open Stdlib.Bigarray
open Openxla

let () =
  let client = Client.cpu () in
  let builder = Builder.create "vector_add" in
  let shape = Shape.create_iarray F32 [: 3 :] in
  let x = Op.parameter builder ~index:0 shape in
  let y = Op.parameter builder ~index:1 shape in
  let executable = Executable.compile client (Computation.build (Op.add x y)) in
  let host values = genarray_of_array1 (Array1.of_array float32 c_layout values) in
  let result =
    Buffer.with_scope (fun scope ->
      let a = Buffer.of_bigarray_in scope client (host [| 1.; 2.; 3. |]) in
      let b = Buffer.of_bigarray_in scope client (host [| 4.; 5.; 6. |]) in
      let outputs = Executable.run_in scope executable (stack_ [: a; b :]) in
      array1_of_genarray (Buffer.to_bigarray outputs.:(0) ~kind:float32))
  in
  let show i = Printf.sprintf "%g" result.{i} in
  Stdlib.print_endline [%string "[%{show 0}; %{show 1}; %{show 2}]"]
;;
