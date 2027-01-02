open! Core
open! Expect_test_helpers_core
open! Fox
module Jit = Fox_jit.Primitive

let infer _ = function
  | [: { Shape.type_ = T Float; _ } as left; right :] when Shape.equal left right ->
    Ok left
  | _ -> Or_error.error_string "Expected two equally shaped Float operands"
;;

module Choice = struct
  type t =
    | Add
    | Subtract
  [@@deriving compare, hash, sexp_of]
end

let combine =
  Primitive.declare
    ~name:"combine"
    (module Choice)
    ~infer
    [: Implements
         ( Primitive.eager
         , fun choice args ->
             let f =
               match choice with
               | Add -> Tensor.add
               | Subtract -> Tensor.sub
             in
             f args.:(0) args.:(1) )
     ; Implements
         ( Jit.backend
         , fun choice { operands; _ } ->
             let f =
               match choice with
               | Add -> Openxla.Op.add
               | Subtract -> Openxla.Op.sub
             in
             f operands.:(0) operands.:(1) )
    :]
;;

let%fox difference
  ~(left : (Fox.Value.t[@shape dims]))
  ~(right : (Fox.Value.t[@shape dims]))
  : (Fox.Value.t[@shape dims])
  =
  Primitive.call combine ~static:Subtract ~operands:[: left; right :]
;;

let vector xs = Tensor.of_list Float xs |> Value.of_tensor
let show x = print_s [%sexp (Value.to_tensor_exn x : Tensor.t)]

let%expect_test "eager and compiled calls keep operand order and read fresh values" =
  let left = vector [ 2.; 3. ] in
  let right = vector [ -1.; 4. ] in
  eval ~f:(fun () -> show ((difference [@fox]) ~left ~right));
  [%expect {| (3 -1) |}];
  let run = jit ~result:`Host difference in
  show (run ~left ~right);
  [%expect {| (3 -1) |}];
  show (run ~left:right ~right:left);
  [%expect {| (-3 1) |}]
;;

let%expect_test "cache identity includes the declaration and static parameters" =
  let other =
    Primitive.declare
      ~name:"combine"
      (module Choice)
      ~infer
      [: Implements
           ( Jit.backend
           , fun _ { operands; _ } ->
               print_endline "lower multiplication";
               Openxla.Op.mul operands.:(0) operands.:(1) )
      :]
  in
  let selected = ref combine in
  let choice = ref Choice.Subtract in
  let%fox run ~(left : (Value.t[@shape []])) ~(right : (Value.t[@shape []]))
    : (Value.t[@shape []])
    =
    Primitive.call !selected ~static:!choice ~operands:[: left; right :]
  in
  let run = jit ~result:`Host ~retrace:true run in
  let test () = show (run ~left:(Value.of_float 7.) ~right:(Value.of_float 2.)) in
  test ();
  [%expect {| 5 |}];
  choice := Add;
  test ();
  [%expect {| 9 |}];
  selected := other;
  test ();
  [%expect {|
    lower multiplication
    14
    |}];
  test ();
  [%expect {| 14 |}];
  let recognize op = print_s [%sexp (Primitive.matches combine op : Choice.t option)] in
  recognize (Primitive.apply combine Add);
  [%expect {| (Add) |}];
  recognize (Primitive.apply other Add);
  [%expect {| () |}];
  let same = Primitive.equal (Primitive.apply combine Add) in
  print_s
    [%sexp
      (List.map
         [ Primitive.apply combine Add
         ; Primitive.apply combine Subtract
         ; Primitive.apply other Add
         ]
         ~f:same
       : bool list)];
  [%expect {| (true false false) |}]
;;

let%expect_test "backend identity is independent of its diagnostic name" =
  let key sexp_of = Type_equal.Id.create ~name:"display" sexp_of in
  let integer = key Int.sexp_of_t in
  let text = key String.sexp_of_t in
  let declaration =
    Primitive.declare
      ~name:"format"
      (module Int)
      ~infer
      [: Implements (integer, Core.Fn.id); Implements (text, sprintf "n=%d") :]
  in
  let op = Primitive.apply declaration 7 in
  print_s
    [%message
      ""
        ~number:(Primitive.find_exn op ~backend:integer : int)
        ~formatted:(Primitive.find_exn op ~backend:text : string)];
  [%expect {|
    ((number    7)
     (formatted n=7))
    |}];
  print_s [%sexp (Primitive.find op ~backend:(key Int.sexp_of_t) : int option)];
  [%expect {| () |}]
;;

let%expect_test "missing implementations and duplicate backend slots" =
  let unknown = Primitive.declare ~name:"unknown" (module Unit) ~infer [::] in
  let%fox call (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Primitive.call unknown ~static:() ~operands:[: x; x :]
  in
  let x = Value.of_float 2. in
  require_does_raise (fun () -> eval ~f:(fun () -> (call [@fox]) x));
  [%expect
    {| ("Missing primitive implementation" (primitive (unknown ())) (backend eager)) |}];
  require_does_raise (fun () -> jit ~result:`Host call x);
  [%expect
    {| ("Missing primitive implementation" (primitive (unknown ())) (backend jit)) |}];
  let impl = Primitive.Implements (Primitive.eager, fun () args -> args.:(0)) in
  require_does_raise (fun () ->
    Primitive.declare ~name:"twice" (module Unit) ~infer [: impl; impl :]);
  [%expect
    {|
    ("Duplicate primitive implementation"
      (name    twice)
      (backend eager))
    |}]
;;

let%expect_test "wrong output rejected by the lowering boundary" =
  let wrong =
    Primitive.declare
      ~name:"wrong"
      (module Unit)
      ~infer
      [: Implements (Primitive.eager, fun () _ -> Tensor.of_list Float [ 1. ])
       ; Implements
           (Jit.backend, fun () { operands; _ } -> Openxla.Op.convert operands.:(0) F32)
      :]
  in
  let%fox call (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    Primitive.call wrong ~static:() ~operands:[: x; x :]
  in
  let x = Value.of_float 2. in
  require_does_raise (fun () -> eval ~f:(fun () -> (call [@fox]) x));
  [%expect
    {|
    ("Incorrect operation result"
      (op (
        Custom
        (primitive (wrong ()))
        (operands (
          ((dims ()) (type_ Float))
          ((dims ()) (type_ Float))))))
      (expected ((dims ()) (type_ Float)))
      (actual ((dims (1)) (type_ Float))))
    |}];
  require_does_raise (fun () -> jit ~result:`Host call x);
  [%expect
    {|
    ("Incorrect JIT primitive result"
      (primitive (wrong ()))
      (expected ((dims ()) (type_ Float)))
      (actual f32[]))
    |}]
;;

let%expect_test "shape checking happens before dispatch" =
  let x = Value.of_float 2. in
  let call operands =
    eval ~f:(fun () -> Primitive.call combine ~static:Subtract ~operands)
  in
  require_does_raise (fun () -> call [: x :]);
  [%expect
    {|
    (("Invalid primitive operands" (primitive (combine Subtract)))
     "Expected two equally shaped Float operands")
    |}];
  let invalid =
    Primitive.declare
      ~name:"invalid"
      (module Unit)
      ~infer:(fun () _ -> Ok { Shape.dims = [: -1 :]; type_ = T Float })
      [::]
  in
  require_does_raise (fun () ->
    eval ~f:(fun () -> Primitive.call invalid ~static:() ~operands:[: x :]));
  [%expect
    {|
    ("Negative primitive dimension"
      (primitive (invalid ()))
      (output ((dims (-1)) (type_ Float))))
    |}]
;;

let%expect_test "a captured product may be saved when replaying the rest of a block" =
  let run ~cost ~policy =
    let coefficient =
      Primitive.declare
        ~name:"coefficient"
        ~cost
        (module Unit)
        ~infer
        [: Implements
             ( Primitive.eager
             , fun () args ->
                 print_endline "coefficient";
                 Tensor.mul args.:(0) args.:(1) )
        :]
    in
    let%fox loss (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
      let a = Value.of_float 3.
      and b = Value.of_float 4. in
      let c = Primitive.call coefficient ~static:() ~operands:[: a; b :] in
      Value.mul x c
    in
    let derivative = grad (remat ~policy loss) in
    eval ~f:(fun () -> show ((derivative [@fox]) (Value.of_float 2.)))
  in
  run ~cost:`Product ~policy:`Recompute;
  [%expect {|
    coefficient
    coefficient
    12
    |}];
  run ~cost:`Product ~policy:`Save_products;
  [%expect {|
    coefficient
    12
    |}];
  run ~cost:`Cheap ~policy:`Save_products;
  [%expect {|
    coefficient
    coefficient
    12
    |}]
;;

let%expect_test "discrete operands computed from active inputs carry no directions" =
  let coefficient =
    Primitive.declare
      ~name:"coefficient"
      (module Unit)
      ~infer:(fun () -> function
        | [: { Shape.dims = [::]; type_ = T Bool }
           ; { Shape.dims = [::]; type_ = T Int64 }
          :] -> Ok { Shape.dims = [::]; type_ = T Float }
        | _ -> Or_error.error_string "Expected a scalar Bool and a scalar Int64")
      [: Implements
           ( Primitive.eager
           , fun () operands ->
               Tensor.add
                 (Tensor.cast operands.:(0) Float)
                 (Tensor.cast operands.:(1) Float) )
       ; Implements
           ( Jit.backend
           , fun () { operands; _ } ->
               Openxla.Op.add
                 (Openxla.Op.convert operands.:(0) F64)
                 (Openxla.Op.convert operands.:(1) F64) )
      :]
  in
  let%fox scale (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let positive = Value.gt x (Value.of_float 0.) in
    let index = Value.argmax (Value.reshape x ~dims:[: 1 :]) ~dim:0 in
    let c = Primitive.call coefficient ~static:() ~operands:[: positive; index :] in
    Value.mul x c
  in
  let x = Value.of_float 2. in
  let ~value, ~tangent = eval ~f:(fun () -> (jvp scale [@fox]) x ~tangents:x) in
  show value;
  show tangent;
  [%expect {|
    2
    2
    |}];
  show (jit ~result:`Host (grad scale) x);
  [%expect {| 1 |}]
;;

let%expect_test "frozen inputs do not require a derivative, even when computed in the \
                 trace"
  =
  let%fox loss (x : (Value.t[@shape []])) : (Value.t[@shape []]) =
    let a = Value.add (Value.of_float 1.) (Value.of_float 2.) in
    let b = Value.stop_gradient x in
    Value.mul x ((difference [@fox]) ~left:a ~right:b)
  in
  let x = Value.of_float 5. in
  let ~value:_, ~tangent = jit ~result:`Host (jvp loss) x ~tangents:x in
  show tangent;
  [%expect {| -10 |}];
  show (eval ~f:(fun () -> (grad loss [@fox]) x));
  [%expect {| -2 |}]
;;
