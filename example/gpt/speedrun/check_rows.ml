open! Core
open! Ox
open! Fox_core
open Speed_model

let exercise client ~host ~staging_rows =
  let table =
    Ngram.create
      ~client
      ~host
      ~staging_rows
      ~rows_per_channel:7
      ~normal:None
      ~model_width:4
      ~width:2
      ~seed:0
      ~peak:0.1
  in
  Exn.protect
    ~finally:(fun () -> Ngram.release table)
    ~f:(fun () ->
      let batch ~count ~offset =
        Tensor.Typed.I64.init_flat ~dims:[: count; 1; 5 :] ~f:(fun i ->
          I64.of_int ((i + offset + (i / 5)) % 5))
        |> Tensor.of_typed
        |> Ngram.prepare table
      in
      let update batch ~step =
        Ngram.update_table batch ~step ~rate:1. ~f:(fun embedding ->
          (* Small integers make the gradient sums exact in any scatter order. *)
          Tensor.Typed.create Bfloat16 ~dims:(Value.dims embedding) (Bfloat16.of_float 1.)
          |> Value.of_typed_tensor)
      in
      let read batch =
        Ngram.with_embedding batch ~f:(Value.to_typed_tensor_exn Bfloat16)
      in
      let small = batch ~count:1 ~offset:0 in
      let large = batch ~count:3 ~offset:2 in
      Ngram.prefetch small;
      (* Updating a different batch must discard the old lookup. *)
      update large ~step:1;
      let forwarded = read small in
      Ngram.prefetch small;
      update small ~step:2;
      Ngram.prefetch large;
      Ngram.wait table;
      update large ~step:5;
      let pending = read large in
      Ngram.wait table;
      let committed = read large in
      Ngram.prefetch small;
      ~forwarded, ~pending, ~committed)
;;

let () =
  let client =
    match Sys.get_argv () with
    | [| _ |] -> Openxla.Client.cpus ~count:1
    | [| _; "-cuda" |] -> Openxla.Client.gpu ~memory_fraction:0.1 ()
    | _ -> invalid_arg "Expected [-cuda]"
  in
  let check ~host ~device =
    Tensor.Typed.iteri device ~f:(fun index expected ->
      let actual = Tensor.Typed.get host index in
      if Bfloat16.to_bits actual <> Bfloat16.to_bits expected
      then
        raise_s
          [%message
            "Sparse embeddings differ"
              (index : int iarray)
              (expected : Bfloat16.t)
              (actual : Bfloat16.t)])
  in
  let ~forwarded, ~pending, ~committed =
    (* The first layout fits exactly in five slots. The second needs seven and falls back
       to its full capacity. Check forwarding in both directions. *)
    exercise
      client
      ~staging_rows:(Some 5)
      ~host:(Some (Ngram.Host_config.create ~threads:3 ~prefer_huge_pages:false))
  in
  let ~forwarded:first, ~pending:second, ~committed:last =
    exercise client ~host:None ~staging_rows:None
  in
  check ~host:forwarded ~device:first;
  check ~host:pending ~device:second;
  check ~host:committed ~device:last
;;
