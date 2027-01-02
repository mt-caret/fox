open! Core
open! Ox
open! Fox_core
open! Speed_model
module Decoder = Packed_decoder
module Optimizer = Fox_optim.Make (Decoder)

let%fox update
  ~(batch : Decoder.Batch.t)
  ~(schedule : (Value.t[@shape [ 3 ]]))
  (params : Decoder.t)
  (memory : (Value.t[@shape [ 1; batch; window - 1; width ]]))
  : params:Decoder.t * gradient:(Value.t[@shape [ 1; batch; window - 1; width ]])
  =
  let%fox objective
    (params : Decoder.t)
    (memory : (Value.t[@shape [ 1; batch; time; width ]]))
    : (Value.t[@shape []])
    =
    (Decoder.loss [@fox]) ~batch ~schedule params memory
  in
  let gradients, gradient = (Fox.grad objective [@fox]) params memory in
  let learning_rate = Value.of_float32 0.1s in
  let params = (Optimizer.sgd [@fox]) ~learning_rate ~gradients params in
  ~params, ~gradient
;;

let run client =
  let seed = 42 in
  let width = 8 in
  let params = ref (Decoder.create ~tokens:4 ~width ~seed) in
  let release params =
    Decoder.tree_of_t params |> Value_tree.flatten |> List.iter ~f:Fox_jit.release
  in
  let memory =
    Ngram.create
      ~host:false
      ~model_width:width
      ~client
      ~rows_per_channel:64
      ~normal:None
      ~width
      ~seed
      ~peak:0.02
  in
  Exn.protect
    ~finally:(fun () ->
      release !params;
      Ngram.release memory)
    ~f:(fun () ->
      let prepare rows =
        let windows = Tensor.of_list2_exn Int64 rows in
        let ~batch, ~targets = Decoder.prepare !params windows in
        let dims = Iarray.append [: 1 :] (Tensor.dims windows) in
        let table = Ngram.prepare_documents memory (Tensor.reshape windows ~dims) in
        ~batch, ~table, ~targets
      in
      let bos = Int64.of_int Prediction.bos in
      let ~batch, ~table, ~targets:train =
        prepare
          [ [ bos; 0L; 1L; 0L; bos; 2L; 3L; 2L; 3L ]
          ; [ 3L; 2L; bos; 3L; 2L; 3L; 2L; 3L; bos ]
          ]
      in
      let ~batch:held_out, ~table:lookup, ~targets:validation =
        prepare
          [ [ bos; 1L; 0L; 1L; 0L; 1L; bos; 2L; 3L ]
          ; [ 3L; 2L; 3L; bos; 0L; 1L; 0L; 1L; 0L ]
          ]
      in
      printf "next-token targets train=%d validation=%d\n" train validation;
      let step = Fox.jit ~client update in
      let evaluate = Fox.jit ~client ~result:`Host Decoder.loss in
      let score () =
        let schedule = Tensor.of_list Float32 [ 1.s; 0.s; 0.s ] |> Value.of_tensor in
        Ngram.with_embedding lookup ~f:(fun embedding ->
          evaluate ~batch:held_out ~schedule !params embedding |> Value.to_float_exn)
      in
      printf "initial validation loss %.3f\n" (score ());
      let steps = 8 in
      for i = 1 to steps do
        let schedule =
          Prediction.schedule ~count:1 ~steps ~step:i
          |> fun x -> eval ~f:(fun () -> Value.reshape x ~dims:[: 3 :])
        in
        Ngram.update_table table ~step:i ~rate:1. ~f:(fun embedding ->
          let ~params:next, ~gradient = step ~batch ~schedule !params embedding in
          release !params;
          params := next;
          gradient)
      done;
      printf "after %d updates validation loss %.3f\n" steps (score ()))
;;

let () =
  let client = Openxla.Client.cpu () in
  Exn.protect
    ~finally:(fun () -> Openxla.Client.shutdown client)
    ~f:(fun () -> run client)
;;
