open! Core
open! Ox
open! Fox_core

let%fox products
  ~(checkpoint : (bool[@static]))
  ~(key : (Value.t[@shape []]))
  ~(weight : (Value.t[@shape [ n; k ]]))
  ~(cotangent : (Value.t[@shape [ m; n ]]))
  (input : (Value.t[@shape [ m; k ]]))
  : value:(Value.t[@shape [ m; n ]])
    * dx:(Value.t[@shape [ m; k ]])
    * dw:(Value.t[@shape [ n; k ]])
  =
  let%fox apply ~(weight : (Value.t[@shape [ n; k ]])) (x : (Value.t[@shape [ m; k ]]))
    : (Value.t[@shape [ m; n ]])
    =
    (Fox_quartet.linear [@fox]) ~key ~weight x
  in
  let apply = if checkpoint then Fox.remat apply else apply in
  let ~value, ~cotangent:(~weight:dw, dx) =
    (Fox.vjp apply [@fox]) ~weight input ~cotangents:cotangent
  in
  ~value, ~dx, ~dw
;;

let relative_error actual expected =
  let delta = ref 0. in
  let norm = ref 0. in
  Array.iter2_exn (Reference.array actual) expected ~f:(fun x y ->
    Array.iter2_exn x y ~f:(fun x y ->
      delta := !delta +. Float.square (x -. y);
      norm := !norm +. Float.square y));
  Float.sqrt (!delta /. Float.max 1. !norm)
;;

let check name actual ~expected ~tolerance =
  let error = relative_error actual expected in
  if not Float.(error <= tolerance)
  then raise_s [%message "Quartet product mismatch" (name : string) (error : float)]
;;

let () =
  let client =
    match (Sys.get_argv ()).(1) with
    | "cpu" -> Openxla.Client.cpu ()
    | "cuda" -> Openxla.Client.gpu ~memory_fraction:0.2 ()
    | mode -> invalid_arg mode
  in
  let state = Random.State.make [| 431 |] in
  let sample ~rows ~cols =
    Tensor.init Bfloat16 ~dims:[: rows; cols :] ~f:(fun _ ->
      Bfloat16.of_float (Random.State.float state 2. -. 1.))
    |> Value.of_tensor
  in
  (* Keep all axes distinct to exercise the three different contractions. *)
  let m = 128
  and n = 384
  and k = 256 in
  let input = sample ~rows:m ~cols:k in
  let weight = sample ~rows:n ~cols:k in
  let cotangent = sample ~rows:m ~cols:n in
  let run ~checkpoint = Fox.jit ~client ~result:`Host (products ~checkpoint) in
  let direct = run ~checkpoint:false in
  let key = Value.of_i64 #42L in
  let ~value, ~dx, ~dw = direct ~key ~weight ~cotangent input in
  let ~value:y0, ~dx:dx0, ~dw:dw0 =
    Reference.products ~key:42L ~weight ~cotangent input
  in
  (* Float32 reductions can put a value on either side of an FP4 midpoint. With the random
     stream fixed, compare each product's relative L2 error against the independently
     rounded host reference. *)
  check "forward" value ~expected:y0 ~tolerance:0.01;
  check "input" dx ~expected:dx0 ~tolerance:0.035;
  check "weight" dw ~expected:dw0 ~tolerance:0.035;
  let ~value:y1, ~dx:dx1, ~dw:dw1 = run ~checkpoint:true ~key ~weight ~cotangent input in
  check "remat forward" y1 ~expected:(Reference.array value) ~tolerance:0.;
  check "remat input" dx1 ~expected:(Reference.array dx) ~tolerance:0.;
  check "remat weight" dw1 ~expected:(Reference.array dw) ~tolerance:0.;
  let ~value:y2, ~dx:dx2, ~dw:dw2 =
    direct ~key:(Value.of_i64 #43L) ~weight ~cotangent input
  in
  check "forward with a new key" y2 ~expected:(Reference.array value) ~tolerance:0.;
  if not Float.(relative_error dx2 dx0 > 0.1 && relative_error dw2 dw0 > 0.1)
  then failwith "a fresh projection key must change both gradient estimates";
  let zero =
    Value.of_tensor
      (Tensor.init Bfloat16 ~dims:[: m; n :] ~f:(fun _ -> Bfloat16.of_float 0.))
  in
  let ~value:_, ~dx:dz, ~dw:dwz = direct ~key ~weight ~cotangent:zero input in
  let zeros rows = Array.make_matrix ~dimx:rows ~dimy:k 0. in
  check "zero gradient w.r.t. input" dz ~expected:(zeros m) ~tolerance:0.;
  check "zero gradient w.r.t. weight" dwz ~expected:(zeros n) ~tolerance:0.;
  (* A unit impulse produces 128 transformed values with magnitude 181/2048. EDEN maps
     each to 6 and rounds (181/2048)/6 to 241/16384 in Bfloat16. The Bfloat16 result of
     128 * (6 * 241/16384)^2 is 255/256. Omitting the intermediate rounding yields 1
     instead. Put the second impulse in the opposite corner to exercise the transposed
     addressing across tile boundaries and both gradient signs. *)
  let impulses ~rows ~cols ~last =
    Tensor.init Bfloat16 ~dims:[: rows; cols :] ~f:(fun ix ->
      let x =
        if ix.:(0) = 0 && ix.:(1) = 0
        then 1.
        else if ix.:(0) = rows - 1 && ix.:(1) = cols - 1
        then last
        else 0.
      in
      Bfloat16.of_float x)
    |> Value.of_tensor
  in
  let ~value:_, ~dx, ~dw =
    direct
      ~key
      ~weight:(impulses ~rows:n ~cols:k ~last:1.)
      ~cotangent:(impulses ~rows:m ~cols:n ~last:(-1.))
      (impulses ~rows:m ~cols:k ~last:(-1.))
  in
  let expected ~rows ~last =
    let result = zeros rows in
    result.(0).(0) <- 255. /. 256.;
    result.(rows - 1).(k - 1) <- last;
    result
  in
  check
    "EDEN input scale"
    dx
    ~expected:(expected ~rows:m ~last:(-255. /. 256.))
    ~tolerance:0.;
  check
    "EDEN weight scale"
    dw
    ~expected:(expected ~rows:n ~last:(255. /. 256.))
    ~tolerance:0.;
  (* The two saved operands are transposed before the EDEN products. Vary the exponent
     across both rows and 16-column blocks, including zero blocks and E4M3 scales small
     enough to round to zero. *)
  let varied ~rows ~cols =
    Tensor.init Bfloat16 ~dims:[: rows; cols :] ~f:(fun ix ->
      let row = ix.:(0) in
      let block = ix.:(1) / 16 in
      let value = Random.State.float state 2. -. 1. in
      let exponent = (((3 * row) + (7 * block)) % 23) - 18 in
      let x = if (row + block) % 11 = 0 then 0. else Stdlib.Float.ldexp value exponent in
      Bfloat16.of_float x)
    |> Value.of_tensor
  in
  let input = varied ~rows:m ~cols:k in
  let weight = varied ~rows:n ~cols:k in
  let cotangent = varied ~rows:m ~cols:n in
  let ~value, ~dx, ~dw = direct ~key ~weight ~cotangent input in
  let ~value:y0, ~dx:dx0, ~dw:dw0 =
    Reference.products ~key:42L ~weight ~cotangent input
  in
  check "varied forward" value ~expected:y0 ~tolerance:0.01;
  check "varied input gradient" dx ~expected:dx0 ~tolerance:0.035;
  check "varied weight gradient" dw ~expected:dw0 ~tolerance:0.035;
  (* Both tensor maxima are 6, so each tensor scale is 1/256. In a block with peak 6, a
     second value 0.625 is equally far from 0.5 and 0.75. Six wins this tie. A peak of 6 *
     2^-18 gives the six candidate an E4M3 scale exactly halfway between zero and the
     first subnormal. Four can still represent the peak. *)
  let probe ~rows ~f =
    Tensor.init Bfloat16 ~dims:[: rows; k :] ~f:(fun ix ->
      Bfloat16.of_float (f ~row:ix.:(0) ~column:ix.:(1)))
    |> Value.of_tensor
  in
  let input =
    probe ~rows:m ~f:(fun ~row ~column ->
      match row, column with
      | (0 | 1 | 2), 0 -> 6.
      | 0, 1 -> 0.625
      | 1, 1 -> 0.75
      | 2, 1 -> 0.5
      | 3, 0 -> 6. *. 0x1p-18
      | 4, 0 -> 6. *. 0x1p-19
      | _ -> 0.)
  in
  let weight =
    probe ~rows:n ~f:(fun ~row ~column -> if row < 2 && row = column then 6. else 0.)
  in
  let ~value, ~dx:_, ~dw:_ = direct ~key ~weight ~cotangent:zero input in
  let expected = Array.make_matrix ~dimx:m ~dimy:n 0. in
  Array.iteri [| 3.; 4.5; 3. |] ~f:(fun i second ->
    expected.(i).(0) <- 36.;
    expected.(i).(1) <- second);
  expected.(3).(0) <- 36. *. 0x1p-18;
  check "four-over-six rounding" value ~expected ~tolerance:0.;
  (* Rotate the signed E2M1 levels across adjacent pairs and block boundaries. Six
     represents every level exactly. A diagonal weight exposes each column. *)
  let levels =
    [: 0.; 0.5; 1.; 1.5; 2.; 3.; 4.; 6.; -0.; -0.5; -1.; -1.5; -2.; -3.; -4.; -6. :]
  in
  let level ~column = levels.:((column + (column / 16)) % 16) in
  let input =
    probe ~rows:m ~f:(fun ~row ~column -> if row = m - 1 then level ~column else 0.)
  in
  let weight = probe ~rows:n ~f:(fun ~row ~column -> if row = column then 6. else 0.) in
  let ~value, ~dx:_, ~dw:_ = direct ~key ~weight ~cotangent:zero input in
  let expected = Array.make_matrix ~dimx:m ~dimy:n 0. in
  for column = 0 to k - 1 do
    expected.(m - 1).(column) <- 6. *. level ~column
  done;
  check "ordered E2M1 levels" value ~expected ~tolerance:0.
;;
