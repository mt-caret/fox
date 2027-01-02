open! Core
open! Ox
open! Fox_core
open! Llama

let json_logits tensor =
  let flat = Tensor.reshape tensor ~dims:[: -1 :] |> Tensor.to_typed_exn Float32 in
  `List
    (List.init (Tensor.Typed.length flat) ~f:(fun i ->
       `Float (Tensor.Typed.get flat [: i :] |> Float32.to_float)))
;;

let command =
  Command.basic
    ~summary:"Generate token IDs with a local Llama checkpoint"
    (let%map_open.Command directory = anon ("DIRECTORY" %: string)
     and prompt =
       flag
         "-prompt"
         (required
            (Arg_type.create (fun s ->
               String.split s ~on:',' |> List.map ~f:Int.of_string)))
         ~doc:"IDS Comma-separated token IDs including any BOS token"
     and length =
       flag
         "-generate"
         (optional int)
         ~doc:"N Predict N greedy continuation IDs (default 8)"
     and scores =
       flag
         "-scores"
         no_arg
         ~doc:" Emit full and incremental logits for the reference check"
     and cuda = flag "-cuda" no_arg ~doc:" Use CUDA" in
     fun () ->
       if scores && Option.is_some length
       then invalid_arg "Use either -scores or -generate";
       let length = Option.value length ~default:8 in
       if length <= 0 then invalid_arg "-generate must be positive";
       if List.exists prompt ~f:(fun id -> id < 0)
       then invalid_arg "-prompt IDs must be nonnegative";
       let config, model = Model.load directory |> Or_error.ok_exn in
       let client = if cuda then Openxla.Client.gpu () else Openxla.Client.cpu () in
       if scores
       then (
         let ~full, ~cached = Decoder.compare_logits ~client config model ~ids:prompt in
         Yojson.Basic.to_channel
           Out_channel.stdout
           (`Assoc [ "full", json_logits full; "cached", json_logits cached ]))
       else (
         let ids = Decoder.generate ~client config model ~prompt ~length in
         print_endline (String.concat ~sep:"," (List.map ids ~f:Int.to_string))))
;;

let () = Command_unix.run command
