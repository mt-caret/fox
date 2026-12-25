open! Core

type t =
  { lhs : int iarray
  ; rhs : int iarray
  ; matrix_output : int iarray
  ; output : int iarray
  }

let create ~lhs ~rhs =
  let%bind.Result () =
    Result.ok_if_true
      (not (Iarray.is_empty lhs || Iarray.is_empty rhs))
      ~error:"infer_dims: Matmul: scalar operand"
  in
  let lhs, left_vector =
    match lhs with
    | [: k :] -> [: 1; k :], true
    | _ -> lhs, false
  in
  let rhs, right_vector =
    match rhs with
    | [: k :] -> [: k; 1 :], true
    | _ -> rhs, false
  in
  let left_rank = Iarray.length lhs
  and right_rank = Iarray.length rhs in
  let%bind.Result () =
    Result.ok_if_true
      (lhs.:(left_rank - 1) = rhs.:(right_rank - 2))
      ~error:"infer_dims: Matmul: dims mismatch"
  in
  let rank = Int.max left_rank right_rank in
  let batch_dim dims i =
    let j = i + Iarray.length dims - rank in
    if j < 0 then 1 else dims.:(j)
  in
  let pairs = Iarray.init (rank - 2) ~f:(fun i -> batch_dim lhs i, batch_dim rhs i) in
  let%map.Result () =
    Result.ok_if_true
      (Iarray.for_all pairs ~f:(fun (a, b) -> a = b || a = 1 || b = 1))
      ~error:"infer_dims: Matmul: incompatible batch dimensions"
  in
  let batch = Iarray.map pairs ~f:(fun (a, b) -> if a = 1 then b else a) in
  let m = lhs.:(left_rank - 2)
  and n = rhs.:(right_rank - 1) in
  let matrix_output = Iarray.append batch [: m; n :] in
  let output =
    match left_vector, right_vector with
    | false, false -> matrix_output
    | true, false -> Iarray.append batch [: n :]
    | false, true -> Iarray.append batch [: m :]
    | true, true -> [::]
  in
  { lhs; rhs; matrix_output; output }
;;

let create_exn ~lhs ~rhs = create ~lhs ~rhs |> Result.ok_or_failwith
