open! Core
open! Ox
open! Fox_core

type t =
  { bytes : string
  ; cut : int
  ; context : int
  ; batch : int
  }

let create ?split_byte bytes ~context ~batch =
  let length = String.length bytes in
  let cut = Option.value split_byte ~default:(length * 9 / 10) in
  if context < 1 || context >= cut || cut >= length || batch < 1
  then
    raise_s
      [%message
        "Invalid byte corpus"
          (length : int)
          ~split_byte:(cut : int)
          (context : int)
          (batch : int)];
  { bytes; cut; context; batch }
;;

let split_byte t = t.cut

let windows { bytes; context; batch; cut = _ } ~start =
  Tensor.Typed.I64.init_rows ~rows:batch ~columns:(context + 1) ~f:(fun ~row ->
    let pos = start row in
    fun ~column -> I64.of_int (Char.to_int bytes.[pos + column]))
  |> Value.of_typed_tensor
;;

let sample ({ cut; context; _ } as t) ~rng =
  windows t ~start:(fun _ -> Splittable_random.int rng ~lo:0 ~hi:(cut - context - 1))
;;

let validation ({ bytes; cut; context; batch } as t) ~batches =
  let available = String.length bytes - cut - 1 in
  if batches <= 0 || batches > available / context / batch
  then
    raise_s
      [%message
        "Not enough held-out bytes"
          (available : int)
          (context : int)
          (batch : int)
          (batches : int)];
  let stride = available / (batches * batch) in
  Iarray.init batches ~f:(fun i ->
    windows t ~start:(fun row -> cut + (((i * batch) + row) * stride)))
;;
