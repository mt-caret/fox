open! Core
open! Ox
open! Fox_core

module Config = struct
  type fp8 =
    | Disabled
    | Straight_through
    | Round_gradients of { scale : float }
  [@@deriving sexp_of]

  type compact =
    { positions : int iarray
    ; factor : int
    }
  [@@deriving sexp_of]

  type t =
    { width : int
    ; ngram_width : int option
    ; depth : int
    ; vocabulary : int
    ; block_layout : [ `Sequential | `Mixed9 ]
    ; layers : int
    ; mlp_factor : int
    ; compact : compact option
    ; value_embeddings : bool
    ; attention_layers : [ `All | `At of (int * [ `Wide | `Narrow ]) iarray ]
    ; narrow_window : int option
    ; fused : bool
    ; bf16 : bool
    ; online_loss : bool
    ; copy_window : Copy_head.Window.t
    ; fp8_head : fp8
    ; fp8_qkv : fp8
    ; fp8_project : fp8
    ; fp8_up : fp8
    ; fp8_down : fp8
    ; saturated_down_gradient : [ `Zero | `Straight_through ]
    }
  [@@deriving sexp_of]

  let reference =
    { width = 768
    ; ngram_width = None
    ; depth = 128
    ; vocabulary = 50_304
    ; block_layout = `Sequential
    ; layers = 12
    ; mlp_factor = 4
    ; compact = None
    ; value_embeddings = false
    ; attention_layers = `All
    ; narrow_window = None
    ; fused = true
    ; bf16 = true
    ; online_loss = true
    ; copy_window = Row
    ; fp8_head = Disabled
    ; fp8_qkv = Disabled
    ; fp8_project = Disabled
    ; fp8_up = Disabled
    ; fp8_down = Disabled
    ; saturated_down_gradient = `Zero
    }
  ;;

  let tiny =
    { width = 16
    ; ngram_width = None
    ; depth = 8
    ; vocabulary = 32
    ; block_layout = `Sequential
    ; layers = 2
    ; mlp_factor = 4
    ; compact = None
    ; value_embeddings = false
    ; attention_layers = `All
    ; narrow_window = None
    ; fused = false
    ; bf16 = false
    ; online_loss = false
    ; copy_window = Row
    ; fp8_head = Disabled
    ; fp8_qkv = Disabled
    ; fp8_project = Disabled
    ; fp8_up = Disabled
    ; fp8_down = Disabled
    ; saturated_down_gradient = `Zero
    }
  ;;

  (* ANVIL2 removes block 7 of the original twelve. Its attention blocks 0, 1, 2, 3, 5, 8
     and 10 become the following compact indices. *)
  let seven t =
    { t with
      layers = 11
    ; block_layout = `Sequential
    ; attention_layers = `At (Iarray.map [: 0; 1; 2; 3; 5; 7; 9 :] ~f:(fun i -> i, `Wide))
    }
  ;;

  let mixed_attention =
    [: 0, `Narrow; 1, `Narrow; 2, `Narrow; 3, `Wide; 5, `Narrow; 7, `Narrow; 9, `Wide :]
  ;;

  let mixed t =
    { t with
      layers = 11
    ; block_layout = `Sequential
    ; attention_layers = `At mixed_attention
    }
  ;;

  (* Omit the two MLP-only blocks that receive no sparse injection. *)
  let mixed9_sources = [: 0; 1; 2; 3; 4; 5; 7; 9; 10 :]

  let mixed9 t =
    let slots =
      Iarray.mapi mixed9_sources ~f:(fun i source -> source, i) |> Iarray.to_list
    in
    let attention =
      Iarray.map mixed_attention ~f:(fun (source, kind) ->
        List.Assoc.find_exn slots source ~equal:Int.equal, kind)
    in
    { t with
      layers = Iarray.length mixed9_sources
    ; block_layout = `Mixed9
    ; attention_layers = `At attention
    }
  ;;

  let attention_count t =
    match t.attention_layers with
    | `All -> t.layers
    | `At indices -> Iarray.length indices
  ;;

  let narrow_count t =
    match t.attention_layers with
    | `All -> 0
    | `At indices ->
      Iarray.count indices ~f:(function
        | _, `Narrow -> true
        | _, `Wide -> false)
  ;;

  let ordinary_count t =
    t.layers
    - Option.value_map t.compact ~default:0 ~f:(fun c -> Iarray.length c.positions)
  ;;

  let wide_count t = attention_count t - narrow_count t

  let enabled = function
    | Disabled -> false
    | Straight_through | Round_gradients _ -> true
  ;;

  let validate
    ({ width
     ; ngram_width
     ; depth
     ; vocabulary
     ; block_layout
     ; layers
     ; mlp_factor
     ; compact
     ; value_embeddings
     ; attention_layers
     ; narrow_window
     ; fused
     ; bf16
     ; online_loss
     ; copy_window = _
     ; fp8_head
     ; fp8_qkv
     ; fp8_project
     ; fp8_up
     ; fp8_down
     ; saturated_down_gradient = _
     } as t)
    =
    if depth < 8
       || depth % 4 <> 0
       || width <= 0
       || width > Int.max_value / 4
       || width % depth <> 0
       || Option.exists ngram_width ~f:(fun d -> d <= 0 || d > Int.max_value / width)
       || vocabulary <= 0
       || mlp_factor < 1
       || mlp_factor > 4
       || layers <= 0
       || layers > Int.max_value / 4
       || (match block_layout with
           | `Sequential -> false
           | `Mixed9 -> layers <> Iarray.length mixed9_sources)
       || ((fused
            || online_loss
            || List.exists [ fp8_head; fp8_qkv; fp8_project; fp8_up; fp8_down ] ~f:enabled
           )
           && not bf16)
    then raise_s [%message "Invalid speedrun architecture" (t : t)];
    (match value_embeddings with
     | false -> ()
     | true ->
       let expected =
         match block_layout with
         | `Sequential -> mixed t
         | `Mixed9 -> mixed9 t
       in
       if layers <> expected.layers
          || not
               ([%equal: [ `All | `At of (int * [ `Narrow | `Wide ]) iarray ]]
                  attention_layers
                  expected.attention_layers)
       then invalid_arg "Value embeddings require the mixed or mixed9 architecture");
    Option.iter narrow_window ~f:(fun window ->
      if window < 1 then invalid_arg "Expected a positive narrow attention window";
      if narrow_count t = 0
      then invalid_arg "A narrow window requires narrow attention layers");
    Option.iter compact ~f:(fun { positions; factor } ->
      if Iarray.is_empty positions || factor < 1 || factor >= 4
      then raise_s [%message "Expected compact layers and a factor of 1, 2 or 3" (t : t)];
      Iarray.iteri positions ~f:(fun i layer ->
        if layer < 0 || layer >= layers || (i > 0 && layer <= positions.:(i - 1))
        then raise_s [%message "Invalid compact layer order" (t : t)]));
    match attention_layers with
    | `All -> ()
    | `At indices ->
      if wide_count t = 0
      then invalid_arg "Expected at least one full-width attention layer";
      Iarray.iteri indices ~f:(fun i (layer, _) ->
        if layer < 0 || layer >= layers || (i > 0 && layer <= fst indices.:(i - 1))
        then raise_s [%message "Invalid attention layer order" (t : t)])
  ;;

  (* Physical attention slots are dense. A feed-forward-only block uses neither a
     projection nor a normalization gain for attention. *)
  let schedule t =
    let slots = Array.create ~len:t.layers None in
    (match t.attention_layers with
     | `All -> Array.iteri slots ~f:(fun i _ -> slots.(i) <- Some (`Wide i))
     | `At indices ->
       let wide, narrow =
         Iarray.partition_map indices ~f:(function
           | layer, `Wide -> First layer
           | layer, `Narrow -> Second layer)
       in
       Iarray.iteri wide ~f:(fun slot i -> slots.(i) <- Some (`Wide slot));
       Iarray.iteri narrow ~f:(fun slot i -> slots.(i) <- Some (`Narrow slot)));
    let compact = Array.create ~len:t.layers None in
    Option.iter t.compact ~f:(fun { positions; factor = _ } ->
      Iarray.iteri positions ~f:(fun slot i -> compact.(i) <- Some slot));
    let _, mlps =
      Array.fold_map compact ~init:0 ~f:(fun ordinary -> function
        | Some slot -> ordinary, `Compact slot
        | None -> ordinary + 1, `Mlp ordinary)
    in
    List.concat_mapi (Array.to_list slots) ~f:(fun layer slot ->
      let source =
        match t.block_layout with
        | `Sequential -> layer
        | `Mixed9 -> mixed9_sources.:(layer)
      in
      let inject = List.mem [ 0; 1; 4; 5; 9; 10 ] source ~equal:Int.equal in
      match slot with
      | Some slot -> [ layer = 0, slot; inject && layer <> 0, mlps.(layer) ]
      | None -> [ inject, mlps.(layer) ])
  ;;
end

module Matrices = struct
  module Narrow = struct
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels; width ]]
      ; project : Value.t [@shape [ narrow_layers; width; channels ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; compact :
        (Value.t option
        [@fox.spec
          Fox.Spec.option
            (Fox.Spec.tensor [ Var "compact_matrices"; Var "hidden"; Var "width" ])])
    ; up : Value.t [@shape [ layers; expansion; width ]]
    ; down : Value.t [@shape [ layers; width; expansion ]]
    }
  [@@deriving fox]
end

module Bias = struct
  module Narrow = struct
    type t =
      { qkv : Value.t [@shape [ 3 * narrow_layers; channels ]]
      ; project : Value.t [@shape [ narrow_layers; width ]]
      }
    [@@deriving fox]
  end

  type t =
    { attention : Value.t [@shape [ attention_projections; width ]]
    ; narrow :
        (Narrow.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Narrow))])
    ; up : Value.t [@shape [ layers; expansion ]]
    ; down : Value.t [@shape [ layers; width ]]
    ; head : Value.t [@shape [ vocabulary ]]
    }
  [@@deriving fox]
end

module Auxiliary = struct
  type t =
    { embedding : Value.t [@shape [ vocabulary; width ]]
    ; head : Value.t [@shape [ vocabulary; width ]]
    ; gains : Value.t [@shape [ norms; width ]]
    ; token_values :
        (Value.t option
        [@fox.spec
          Fox.Spec.option (Fox.Spec.tensor [ Var "vocabulary"; Var "value_features" ])])
    ; ngram_projection :
        (Value.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Var "width"; Var "memory_width" ])])
    ; pointer :
        (Copy_head.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Copy_head))])
    ; bias : (Bias.t option[@fox.spec Fox.Spec.option (Fox.Spec.tree (module Bias))])
    }
  [@@deriving fox]
end

type t =
  { matrices : Matrices.t
  ; auxiliary : Auxiliary.t
  }
[@@deriving fox]

let fill dims x = Tensor.Typed.F32.create ~dims (F32.unbox x) |> Value.of_typed_tensor

let create ~(config : Config.t) ~seed ~bias ~copy_head =
  Config.validate config;
  (match config.copy_window with
   | Row -> ()
   | Pairs | Tail _ ->
     if not copy_head then invalid_arg "Extending the copy window requires a copy head");
  let { Config.width
      ; ngram_width
      ; depth = _
      ; vocabulary
      ; block_layout
      ; layers
      ; mlp_factor
      ; compact
      ; value_embeddings
      ; attention_layers = _
      ; narrow_window = _
      ; fused = _
      ; bf16 = _
      ; online_loss = _
      ; copy_window = _
      ; fp8_head = _
      ; fp8_qkv = _
      ; fp8_project = _
      ; fp8_up = _
      ; fp8_down = _
      ; saturated_down_gradient = _
      }
    =
    config
  in
  let pointer =
    match copy_head with
    | false -> None
    | true -> Some (Copy_head.create ~width ~depth:config.depth ~seed)
  in
  let attention_layers = Config.wide_count config in
  let narrow_layers = Config.narrow_count config in
  let channels = width / 2 in
  let key = Fox_random.key seed in
  let sample ~std ~dims stream =
    Fox_random.normal ~type_:Float32 ~std ~dims (Fox_random.fold_in key stream)
  in
  let std = Float.sqrt (0.33 /. Float.of_int width) in
  let ngram_projection =
    (* Use a separate stream so changing the table width preserves all other weights. *)
    Option.map ngram_width ~f:(fun d ->
      sample ~std:(1. /. Float.sqrt (Float.of_int d)) ~dims:[: width; d :] 8)
  in
  let attention =
    let qkv = sample ~std ~dims:[: 3 * attention_layers; width; width :] 1 in
    let out = fill [: attention_layers; width; width :] 0.s in
    eval ~f:(fun () -> Value.concat [ qkv; out ] ~dim:0)
  in
  let narrow =
    if narrow_layers = 0
    then None
    else
      Some
        { Matrices.Narrow.qkv =
            sample ~std ~dims:[: 3 * narrow_layers; channels; width :] 4
        ; project = fill [: narrow_layers; width; channels :] 0.s
        }
  in
  (* Use the same prefix of each layer’s fourfold initialization at every width. *)
  let ordinary = Config.ordinary_count config in
  let expansion =
    let sample_up count = sample ~std ~dims:[: count; 4 * width; width :] 2 in
    match block_layout with
    | `Sequential -> sample_up layers
    | `Mixed9 ->
      let up = sample_up 11 in
      eval ~f:(fun () ->
        Value.gather up ~dim:0 ~indices:(Value.indices Config.mixed9_sources))
  in
  let ~up, ~compact =
    match compact with
    | None -> ~up:expansion, ~compact:None
    | Some { positions; factor } ->
      let other =
        Iarray.init layers ~f:Fn.id
        |> Iarray.filter ~f:(fun i -> not (Iarray.mem positions i ~equal:Int.equal))
      in
      let hidden = factor * width in
      let zeros = fill [: Iarray.length positions; hidden; width :] 0.s in
      eval ~f:(fun () ->
        let select rows = Value.gather expansion ~dim:0 ~indices:(Value.indices rows) in
        let short = Value.slice (select positions) ~dim:1 ~start:0 ~stop:hidden in
        let bank = Value.concat [ short; zeros ] ~dim:0 in
        ~up:(select other), ~compact:(Some bank))
  in
  let hidden = mlp_factor * width in
  let up =
    if mlp_factor = 4
    then up
    else eval ~f:(fun () -> Value.slice up ~dim:1 ~start:0 ~stop:hidden)
  in
  let down = fill [: ordinary; width; hidden :] 0.s in
  let embedding = sample ~std:1. ~dims:[: vocabulary; width :] 3 in
  (* A single gather and scatter cover three half-width slots and one full-width slot.
     Keep a separate random stream so the other parameters stay unchanged. *)
  let token_values =
    match value_embeddings with
    | false -> None
    | true -> Some (sample ~std:0.01 ~dims:[: vocabulary; 5 * channels :] 11)
  in
  let head = fill [: vocabulary; width :] 0.s in
  let gains = fill [: layers + attention_layers + narrow_layers + 2; width :] 1.s in
  let bias =
    match bias with
    | false -> None
    | true ->
      Some
        { Bias.attention = fill [: 4 * attention_layers; width :] 0.s
        ; narrow =
            Option.map narrow ~f:(fun _ ->
              { Bias.Narrow.qkv = fill [: 3 * narrow_layers; channels :] 0.s
              ; project = fill [: narrow_layers; width :] 0.s
              })
        ; up = fill [: ordinary; hidden :] 0.s
        ; down = fill [: ordinary; width :] 0.s
        ; head = fill [: vocabulary :] 0.s
        }
  in
  { matrices = { attention; narrow; compact; up; down }
  ; auxiliary = { embedding; head; gains; bias; pointer; token_values; ngram_projection }
  }
;;

(* Frequencies are negative for clockwise rotations. The remaining pairs carry content
   without any position dependence. *)
let positions ~time ~depth ~narrow =
  let frequencies =
    Iarray.init (depth / 2) ~f:(fun i ->
      let count = if narrow then depth / 2 else depth / 4 in
      if i >= count
      then 0.s
      else Float32.of_float Float.(-1. /. (1024. ** (of_int i /. of_int Int.(count - 1)))))
  in
  Fox_nn.Rotary.of_frequencies ~time frequencies
;;

let%fox round_activation ~(bf16 : (bool[@static])) (x : (Value.t[@shape dims]))
  : (Value.t[@shape dims])
  =
  match bf16 with
  | true -> Value.cast x Bfloat16
  | false -> x
;;

let%fox linear
  ~(bf16 : (bool[@static]))
  ?(fp8 : (Config.fp8[@static]) = Disabled)
  ?(input_scale : (float[@static]) = 8.)
  ?(saturated_input_gradient : ([ `Straight_through | `Zero ][@static]) =
    `Straight_through)
  (() : (unit[@static]))
  ?(bias : (Value.t[@shape [ outputs ]]) option)
  ~(weight : (Value.t[@shape [ outputs; inputs ]]))
  (x : (Value.t[@shape [ batch; time; inputs ]]))
  : (Value.t[@shape [ batch; time; outputs ]])
  =
  let round = round_activation ~bf16 [@fox] in
  let weight = Value.transpose (round weight) in
  let bias = Option.map bias ~f:round in
  let layer =
    match fp8 with
    | Disabled -> Fox_nn.linear ~precision:`Highest ()
    | Straight_through ->
      Fox_nn.fp8_linear ~input_scale ~weight_scale:512. ~saturated_input_gradient ()
    | Round_gradients { scale } ->
      Fox_nn.fp8_linear
        ~input_scale
        ~weight_scale:512.
        ~saturated_input_gradient
        ~gradient_scale:scale
        ()
  in
  (layer [@fox]) ?bias ~weight (round x)
;;

(* Keep both compact projections in the same [hidden; width] orientation for the
   optimizer. The second projection therefore needs a transpose on read. *)
let%fox compact_layer
  ~(bf16 : (bool[@static]))
  ~(up : (Value.t[@shape [ hidden; width ]]))
  ~(down : (Value.t[@shape [ hidden; width ]]))
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let project = linear ~bf16 () [@fox] in
  let h = project ~weight:up x |> (Fox_nn.relu [@fox]) in
  project ~weight:(Value.transpose down) (Value.mul h h)
;;

(* The contraction rounds squared ReLU outputs to E4M3FN. At a multiplier of two, a
   preactivation of 100 already gives the same input as 15. Continuing to differentiate
   its unbounded square would amplify the incoming gradient. *)
let%fox contraction
  ~(config : (Config.t[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(weight : (Value.t[@shape [ width; expansion ]]))
  (h : (Value.t[@shape [ batch; time; expansion ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  (linear
     ~bf16:config.bf16
     ~fp8:config.fp8_down
     ~input_scale:2.
     ~saturated_input_gradient:config.saturated_down_gradient
     () [@fox])
    ?bias
    ~weight
    (Value.mul h h)
;;

let%expect_test "only saturated squares stop propagating into the expansion" =
  let config =
    { Config.tiny with bf16 = true; fp8_down = Round_gradients { scale = 64. } }
  in
  let x = Tensor.of_list Float32 [ 1.s; 10.s; 15.s; 100.s ] |> Value.of_tensor in
  let run config =
    let%fox objective (x : (Value.t[@shape [ 4 ]])) : (Value.t[@shape []]) =
      let h = Value.cast x Bfloat16 |> Value.reshape ~dims:[: 1; 1; 4 :] in
      let weight = fill [: 1; 4 :] 0.5s in
      let y = (contraction ~config [@fox]) ?bias:None ~weight h in
      Value.sum (Value.cast y Float32)
    in
    let ~value, ~gradient = Fox.jit ~result:`Host (Fox.grad_and_value objective) x in
    let tensor = Value.to_tensor_exn in
    print_s
      [%message
        "" ~value:(tensor value : Tensor.t) ~gradient:(tensor gradient : Tensor.t)]
  in
  run config;
  [%expect {| ((value 272) (gradient (1 10 0 0))) |}];
  run { config with saturated_down_gradient = `Straight_through };
  [%expect {| ((value 272) (gradient (1 10 15 100))) |}]
;;

let%fox attention
  ~(narrow : (bool[@static]))
  ~(config : (Config.t[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(project : (Value.t[@shape [ width; channels ]]))
  (position : Fox_nn.Rotary.t)
  (qkv : (Value.t[@shape [ batch; time; 3 * channels ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let { Config.depth
      ; ngram_width = _
      ; width
      ; block_layout = _
      ; layers = _
      ; mlp_factor = _
      ; compact = _
      ; value_embeddings = _
      ; attention_layers = _
      ; narrow_window
      ; vocabulary = _
      ; fused
      ; bf16
      ; online_loss = _
      ; copy_window = _
      ; fp8_head = _
      ; fp8_qkv = _
      ; fp8_project
      ; fp8_up = _
      ; fp8_down = _
      ; saturated_down_gradient = _
      }
    =
    config
  in
  let heads = width / depth in
  let channels = (Value.dims project).:(1) in
  let depth = if narrow then depth / 2 else depth in
  let scale = if narrow then 0.13 else 0.12 in
  let dims = Value.dims qkv in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let window = if narrow then narrow_window else None in
  let query_scale = scale *. Float.sqrt (Float.of_int depth) in
  let eps = 0x1p-23 in
  let round = round_activation ~bf16 [@fox] in
  let unpack () =
    let split i =
      Value.slice qkv ~dim:2 ~start:(i * channels) ~stop:((i + 1) * channels)
      |> Value.reshape ~dims:[: batch; time; heads; depth :]
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
    in
    let normalize x =
      let weight = fill [: depth :] 1.s in
      (Fox_nn.rms_norm ~eps () [@fox]) ~weight (Value.cast x Float32)
      |> (Fox_nn.Rotary.apply ~layout:`Split_half [@fox]) position
    in
    ( ~query:(Value.scale (normalize (split 0)) query_scale)
    , ~key:(normalize (split 1))
    , ~value:(split 2) )
  in
  let y =
    match fused with
    | true ->
      let packed =
        if Int.is_pow2 depth && depth <= 256
        then
          Value.reshape qkv ~dims:[: batch; time; 3; heads; depth :]
          |> (Fox_nn.Rotary.fused_qkv ~eps ~query_scale position [@fox])
        else (
          let ~query, ~key, ~value = unpack () in
          let pack x =
            round x
            |> Value.permute ~axes:[: 0; 2; 1; 3 :]
            |> Value.reshape ~dims:[: batch; time; 1; heads; depth :]
          in
          Value.concat [ pack query; pack key; pack value ] ~dim:2)
      in
      (match window with
       | None -> (Fox_nn.fused_causal_attention ~dropout:0. [@fox]) packed
       | Some window -> (Fox_nn.fused_sliding_attention ~window ~dropout:0. [@fox]) packed)
    | false ->
      let ~query, ~key, ~value = unpack () in
      (Fox_nn.scaled_dot_product_attention
         ~causal:true
         ?window
         ~precision:`Highest
         () [@fox])
        ~query
        ~key
        ~value:(Value.cast value Float32)
      |> Value.permute ~axes:[: 0; 2; 1; 3 :]
      |> round
  in
  Value.reshape y ~dims:[: batch; time; channels :]
  |> (linear ~bf16 ~fp8:fp8_project ~input_scale:16. () [@fox]) ?bias ~weight:project
;;

(* Only the training loop sees these statistics. They are auxiliary outputs of
   differentiation and never contribute to the parameter gradients. *)
let%fox post_peak (x : (Value.t[@shape [ batch; time; expansion ]]))
  : (Value.t[@shape []])
  =
  Fox_effect.Private.custom_jvp
    ~primal:(fun x -> Value.cast (Value.max x) Float32)
    ~tangent:(fun ~input:_ ~primal _ -> Value.scalar_like primal 0.)
    x
;;

let%fox lagged_contraction
  ~(fp8 : (Config.fp8[@static]))
  ?(bias : (Value.t[@shape [ width ]]) option)
  ~(weight : (Value.t[@shape [ width; expansion ]]))
  ~(input_step : (Value.t[@shape []]))
  (x : (Value.t[@shape [ batch; time; expansion ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let gradient_scale =
    match fp8 with
    | Disabled -> invalid_arg "Lagged scaling requires FP8 contractions"
    | Straight_through -> None
    | Round_gradients { scale } -> Some scale
  in
  let weight = Value.transpose (Value.cast weight Bfloat16) in
  let bias = Option.map bias ~f:(fun b -> Value.cast b Bfloat16) in
  (Fox_nn.fp8_linear_step ~weight_scale:512. ?gradient_scale () [@fox])
    ~input_step
    ?bias
    ~weight
    x
;;

(* Index the projection banks so the same four source blocks get the same slices even
   after the two MLP-only blocks are removed in mixed9. *)
let value_plane = function
  | `Narrow 1 -> Some 0
  | `Narrow 2 -> Some 1
  | `Narrow 4 -> Some 2
  | `Wide 1 -> Some 3
  | `Narrow _ | `Wide _ -> None
;;

let%fox add_values
  ~(offset : (int[@static]))
  ~(bank : (Value.t[@shape [ batch; time; features ]]))
  (qkv : (Value.t[@shape [ batch; time; 3; channels ]]))
  : (Value.t[@shape [ batch; time; 3; channels ]])
  =
  let channels = (Value.dims qkv).:(3) in
  let qk = Value.slice qkv ~dim:2 ~start:0 ~stop:2 in
  let values = Value.slice qkv ~dim:2 ~start:2 ~stop:3 in
  let delta =
    Value.slice bank ~dim:2 ~start:offset ~stop:(offset + channels)
    |> Value.reshape ~dims:(Value.dims values)
  in
  Value.concat [ qk; Value.add values delta ] ~dim:2
;;

let%fox features_and_peaks
  ~(config : (Config.t[@static]))
  ?(memory : (Value.t[@shape [ batch; time; memory_width ]]) option)
  ?(post_steps : (Value.t[@shape [ layers ]]) option)
  ({ matrices = { attention = projections; narrow; compact; up; down }
   ; auxiliary =
       { embedding; head = _; gains; bias; pointer = _; token_values; ngram_projection }
   } :
    t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : hidden:(Value.t[@shape [ batch; time; width ]]) * peaks:(Value.t[@shape [ layers ]])
  =
  Config.validate config;
  let { Config.width
      ; ngram_width = _
      ; depth
      ; vocabulary = _
      ; block_layout = _
      ; layers = _
      ; mlp_factor = _
      ; compact = _
      ; value_embeddings = _
      ; attention_layers = _
      ; narrow_window = _
      ; fused = _
      ; bf16
      ; online_loss = _
      ; copy_window = _
      ; fp8_head = _
      ; fp8_qkv
      ; fp8_project = _
      ; fp8_up
      ; fp8_down
      ; saturated_down_gradient = _
      }
    =
    config
  in
  let attention_layers = Config.wide_count config in
  let schedule = Config.schedule config in
  let time = (Value.dims ids).:(1) in
  let narrow_positions =
    Option.map narrow ~f:(fun _ -> positions ~time ~depth:(depth / 2) ~narrow:true)
  in
  let positions = positions ~time ~depth ~narrow:false in
  let expand_layer = linear ~bf16 ~fp8:fp8_up () in
  let project_qkv = linear ~bf16 ~fp8:fp8_qkv ~input_scale:56. () [@fox] in
  let round = round_activation ~bf16 [@fox] in
  let slice ?(length = 1) x ~start ~dims =
    Value.slice x ~dim:0 ~start ~stop:(start + length) |> Value.reshape ~dims
  in
  let norm i x =
    let gain = slice gains ~start:i ~dims:[: width :] in
    if config.fused
    then (Fox_nn.fused_rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain x
    else
      (Fox_nn.rms_norm ~eps:0x1p-23 () [@fox]) ~weight:gain (Value.cast x Float32)
      |> round
  in
  let with_values =
    let bank =
      match config.value_embeddings, token_values with
      | false, None -> None
      | true, Some weight -> Some ((Fox_nn.embedding [@fox]) ~weight ids |> round)
      | _ -> invalid_arg "Value embeddings disagree with decoder configuration"
    in
    fun site qkv ->
      match bank, value_plane site with
      | None, _ | _, None -> qkv
      | Some bank, Some plane ->
        let dims = Value.dims qkv in
        let offset = plane * (width / 2) in
        Value.reshape qkv ~dims:[: dims.:(0); time; 3; dims.:(2) / 3 :]
        |> (add_values ~offset [@fox]) ~bank
        |> Value.reshape ~dims
  in
  let attend i x =
    let qkv = slice projections ~start:(3 * i) ~length:3 ~dims:[: 3 * width; width :] in
    let output = (3 * attention_layers) + i in
    let project = slice projections ~start:output ~dims:[: width; width :] in
    let qkv_bias =
      Option.map bias ~f:(fun b ->
        slice b.attention ~start:(3 * i) ~length:3 ~dims:[: 3 * width :])
    in
    let project_bias =
      Option.map bias ~f:(fun b -> slice b.attention ~start:output ~dims:[: width :])
    in
    project_qkv ?bias:qkv_bias ~weight:qkv x
    |> with_values (`Wide i)
    |> (attention ~config ~narrow:false [@fox]) ?bias:project_bias ~project positions
  in
  let attend_narrow i x =
    let { Matrices.Narrow.qkv; project } = Option.value_exn narrow in
    let positions = Option.value_exn narrow_positions in
    let channels = width / 2 in
    let qkv = slice qkv ~start:(3 * i) ~length:3 ~dims:[: 3 * channels; width :] in
    let project = slice project ~start:i ~dims:[: width; channels :] in
    let bias = Option.map bias ~f:(fun b -> Option.value_exn b.narrow) in
    let qkv_bias =
      Option.map bias ~f:(fun b ->
        slice b.qkv ~start:(3 * i) ~length:3 ~dims:[: 3 * channels :])
    in
    let project_bias =
      Option.map bias ~f:(fun b -> slice b.project ~start:i ~dims:[: width :])
    in
    project_qkv ?bias:qkv_bias ~weight:qkv x
    |> with_values (`Narrow i)
    |> (attention ~config ~narrow:true [@fox]) ?bias:project_bias ~project positions
  in
  let mlp i x =
    let hidden = config.mlp_factor * width in
    let expand = slice up ~start:i ~dims:[: hidden; width :] in
    let contract = slice down ~start:i ~dims:[: width; hidden :] in
    let up_bias = Option.map bias ~f:(fun b -> slice b.up ~start:i ~dims:[: hidden :]) in
    let down_bias =
      Option.map bias ~f:(fun b -> slice b.down ~start:i ~dims:[: width :])
    in
    let h =
      (expand_layer [@fox]) ?bias:up_bias ~weight:expand x |> (Fox_nn.relu [@fox])
    in
    match post_steps with
    | None ->
      let delta = (contraction ~config [@fox]) ?bias:down_bias ~weight:contract h in
      ~delta, ~peak:None
    | Some steps ->
      let input_step = slice steps ~start:i ~dims:[::] in
      let squared = Value.mul h h in
      let delta =
        (lagged_contraction ~fp8:fp8_down [@fox])
          ?bias:down_bias
          ~weight:contract
          ~input_step
          squared
      in
      let peak = (post_peak [@fox]) squared |> Value.reshape ~dims:[: 1 :] in
      ~delta, ~peak:(Some peak)
  in
  let compact_mlp i x =
    let bank = Option.value_exn compact in
    let dims = Value.dims bank in
    let projection start = slice bank ~start ~dims:[: dims.:(1); width :] in
    (compact_layer ~bf16 [@fox])
      ~up:(projection i)
      ~down:(projection (i + (dims.:(0) / 2)))
      x
  in
  let initial = (Fox_nn.embedding [@fox]) ~weight:embedding ids |> norm 0 in
  (* Keep the gain fixed at the initial value for the five gated injections and the
     dynamic injection of the reference model. Both mixed layouts use the same six source
     blocks. Block 0 injects before attention, the others before the MLP. *)
  let residual =
    Option.map memory ~f:(fun x ->
      let x =
        match ngram_projection with
        | None -> x
        | Some weight ->
          let x = Value.cast x Float32 |> round in
          (Fox_nn.linear ~precision:`Highest () [@fox])
            ~weight:(Value.transpose (round weight))
            x
      in
      Value.cast x Float32 |> fun x -> Value.scale x 0.05 |> round)
  in
  let x, peaks =
    List.foldi schedule ~init:(initial, []) ~f:(fun i (x, peaks) (inject, stage) ->
      let x =
        match inject, residual with
        | true, Some residual -> Value.add x residual
        | _ -> x
      in
      let normalized = norm (i + 1) x in
      let delta, peaks =
        match stage with
        | `Wide slot -> attend slot normalized, peaks
        | `Narrow slot -> attend_narrow slot normalized, peaks
        | `Compact slot -> compact_mlp slot normalized, peaks
        | `Mlp layer ->
          let ~delta, ~peak = mlp layer normalized in
          delta, Option.fold peak ~init:peaks ~f:(fun peaks peak -> peak :: peaks)
      in
      Value.add x delta, peaks)
  in
  let peaks =
    match List.rev peaks with
    | [] -> fill [: Config.ordinary_count config :] 0.s
    | p :: ps -> Value.concat (p :: ps) ~dim:0
  in
  ~hidden:(norm (List.length schedule + 1) x), ~peaks
;;

let%fox features
  ~(config : (Config.t[@static]))
  ?(memory : (Value.t[@shape [ batch; time; memory_width ]]) option)
  (params : t)
  (ids : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; width ]])
  =
  let ~hidden, ~peaks:_ = (features_and_peaks ~config [@fox]) ?memory params ids in
  hidden
;;

let%fox cap (logits : (Value.t[@shape [ batch; time; classes ]]))
  : (Value.t[@shape [ batch; time; classes ]])
  =
  let denominator x =
    let base = Value.scalar_like x 225. |> Value.broadcast ~dims:(Value.dims x) in
    Value.sqrt (Value.add base (Value.mul x x))
  in
  (* For f(x) = 15x / sqrt(225 + x²), f'(x) = (15 / sqrt(225 + x²))³. This gives a single
     path from each output cotangent to its logit. The quotient rule otherwise builds two
     terms over the whole vocabulary. *)
  Fox_effect.Private.custom_jvp
    (Value.cast logits Float32)
    ~primal:(fun x -> Value.div (Value.scale x 15.) (denominator x))
    ~tangent:(fun ~input ~primal:_ dx ->
      let limit =
        Value.scalar_like input 15. |> Value.broadcast ~dims:(Value.dims input)
      in
      let scale = Value.div limit (denominator input) in
      Value.mul (Value.mul (Value.mul scale scale) scale) dx)
;;

let%expect_test "the slope of the smooth bound falls symmetrically away from zero" =
  let%fox objective (x : (Value.t[@shape [ batch; time; classes ]]))
    : (Value.t[@shape []])
    =
    Value.sum ((cap [@fox]) x)
  in
  let input =
    Tensor.of_list Float32 [ -20.s; 0.s; 20.s ]
    |> Tensor.reshape ~dims:[: 1; 1; 3 :]
    |> Value.of_tensor
  in
  let show x =
    let t = Value.to_tensor_exn x in
    List.init 3 ~f:(fun i ->
      Tensor.get_exn Float32 t [: 0; 0; i :]
      |> Float32.to_float
      |> Float.round_significant ~significant_digits:4)
    |> [%sexp_of: float list]
    |> print_s
  in
  show (Fox.jit ~result:`Host cap input);
  [%expect {| (-12 0 12) |}];
  show (Fox.jit ~result:`Host (Fox.grad objective) input);
  [%expect {| (0.216 1 0.216) |}]
;;

let%fox sampled_logits
  ~(config : (Config.t[@static]))
  ~(classes : (Value.t[@shape [ selected ]]))
  (params : t)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; selected ]])
  =
  let select rows = Value.gather rows ~dim:0 ~indices:classes in
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> select b.head) in
  let weight = select params.auxiliary.head in
  (linear ~bf16:config.bf16 ~fp8:config.fp8_head () [@fox]) ?bias ~weight x
;;

let%fox grouped_logits
  ~(config : (Config.t[@static]))
  ~(classes : (Value.t[@shape [ groups; selected ]]))
  (params : t)
  (hidden : (Value.t[@shape [ groups; rows; width ]]))
  : (Value.t[@shape [ groups; rows; selected ]])
  =
  let round = round_activation ~bf16:config.bf16 [@fox] in
  let select table = Value.gather table ~dim:0 ~indices:classes |> round in
  let weight = select params.auxiliary.head |> Value.transpose in
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> select b.head) in
  let x = round hidden in
  let project ?gradient_scale () =
    (Fox_nn.fp8_batched_linear
       ~input_scale:8.
       ~weight_scale:512.
       ?gradient_scale
       () [@fox])
      ?bias
      ~weight
      x
  in
  match config.fp8_head with
  | Disabled ->
    let y = Value.matmul ~precision:`Highest x weight in
    (match bias with
     | None -> y
     | Some b ->
       let dims = Iarray.set (Value.dims y) 1 1 in
       let b = Value.reshape b ~dims |> Value.broadcast ~dims:(Value.dims y) in
       Value.add y b)
  | Straight_through -> project ()
  | Round_gradients { scale } -> project ~gradient_scale:scale ()
;;

let%fox raw_logits
  ~(config : (Config.t[@static]))
  (params : t)
  (x : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  let bias = Option.map params.auxiliary.bias ~f:(fun b -> b.head) in
  (linear ~bf16:config.bf16 ~fp8:config.fp8_head () [@fox])
    ?bias
    ~weight:params.auxiliary.head
    x
;;

let%fox classify
  ~(config : (Config.t[@static]))
  (params : t)
  (hidden : (Value.t[@shape [ batch; time; width ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  (raw_logits ~config [@fox]) params hidden |> (cap [@fox])
;;

let%fox forward
  ~(config : (Config.t[@static]))
  (params : t)
  (inputs : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape [ batch; time; vocabulary ]])
  =
  (features ~config [@fox]) params inputs |> (classify ~config [@fox]) params
;;

let%fox loss_and_peaks
  ~(config : (Config.t[@static]))
  ~(first_order : (bool[@static]))
  ?(memory : (Value.t[@shape [ batch; time; memory_width ]]) option)
  ?(post_steps : (Value.t[@shape [ layers ]]) option)
  ?(classes : (Value.t[@shape [ groups; selected ]]) option)
  ?(log_inverse : (Value.t[@shape [ groups; selected ]]) option)
  ?(prediction : (Value.t[@shape [ 3 ]]) option)
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : loss:(Value.t[@shape []]) * peaks:(Value.t[@shape [ layers ]])
  =
  let ~hidden, ~peaks =
    (features_and_peaks ~config [@fox]) ?memory ?post_steps params inputs
  in
  let dims = Value.dims inputs in
  let batch = dims.:(0) in
  let time = dims.:(1) in
  let groups = Option.value_map classes ~default:1 ~f:(fun x -> (Value.dims x).:(0)) in
  if groups < 1 || batch % groups <> 0
  then
    raise_s [%message "Cannot split the batch into groups" (batch : int) (groups : int)];
  Copy_head.Window.check config.copy_window ~batch ~time ~sample_groups:groups;
  (* Keep the original shapes for the ordinary classifier. Only the row and sequence axes
     change when assigning entire sequences to separate classification tables. *)
  let layout x =
    if groups = 1
    then x
    else (
      let dims = Value.dims x in
      let dims = Iarray.set dims 0 groups in
      Value.reshape x ~dims:(Iarray.set dims 1 (batch / groups * time)))
  in
  let vector x = Value.reshape x ~dims:[: (Value.dims x).:(1) :] in
  let raw =
    match classes with
    | None ->
      if Option.is_some log_inverse
      then invalid_arg "A sampling correction requires selected classes";
      (raw_logits ~config [@fox]) params hidden
    | Some ids when groups = 1 ->
      (sampled_logits ~config [@fox]) ~classes:(vector ids) params hidden
    | Some classes -> (grouped_logits ~config [@fox]) ~classes params (layout hidden)
  in
  let log_inverse =
    Option.map log_inverse ~f:(fun offsets ->
      if groups = 1
      then vector offsets
      else Value.reshape offsets ~dims:(Iarray.set (Value.dims raw) 1 1))
  in
  (* Estimate the partition after the smooth bound. The inverse inclusion probability
     scales exp(score) only in the denominator. Every possible positive label is included
     with weight one. *)
  let ~logits, ~online =
    match log_inverse, config.online_loss with
    | None, true -> ~logits:raw, ~online:true
    | None, false -> ~logits:((cap [@fox]) raw), ~online:false
    | Some log_inverse, online ->
      let capped =
        match online with
        | false -> (cap [@fox]) raw
        | true ->
          Value.cast (Value.For_backend.soft_cap raw ~limit:15. ~part:`Value) Float32
      in
      let logits =
        Value.add capped (Value.broadcast log_inverse ~dims:(Value.dims raw))
      in
      ~logits, ~online:false
  in
  (* Compute multi-token labels within each original sequence, before flattening multiple
     sequences into one classifier group. Only the pointer can read an earlier row. Its
     keys use raw input IDs and never the classifier indices. *)
  let aligned schedule =
    let ~labels, ~weights = (Prediction.align [@fox]) ~inputs ~targets ~schedule in
    ~labels:(layout labels), ~weights:(layout weights)
  in
  let targets = layout targets in
  let standard () =
    match prediction with
    | None ->
      (match online with
       | true ->
         (Fox_loss.Sparse.online_cross_entropy ~soft_cap:15. () [@fox]) ~targets logits
       | false -> (Fox_loss.Sparse.cross_entropy () [@fox]) ~targets logits)
    | Some schedule ->
      let ~labels, ~weights = aligned schedule in
      let soft_cap = Option.some_if online 15. in
      (Fox_loss.Sparse.weighted_cross_entropy ~online ?soft_cap () [@fox])
        ~targets:labels
        ~weights
        logits
  in
  let loss =
    match params.auxiliary.pointer with
    | None -> standard ()
    | Some head ->
      let observed =
        match classes with
        | None -> targets
        | Some ids when groups = 1 -> Value.gather (vector ids) ~dim:0 ~indices:targets
        | Some ids ->
          Value.take_along_axis ids ~dim:1 ~indices:targets
          |> Value.reshape ~dims:(Value.dims inputs)
      in
      let probability =
        (Copy_head.probability ~window:config.copy_window ~bf16:config.bf16 [@fox])
          ~inputs
          ~observed
          head
          hidden
      in
      (match config.online_loss && first_order with
       | true ->
         let ~labels, ~weights =
           match prediction with
           | Some schedule -> aligned schedule
           | None ->
             let dims = Iarray.set (Value.dims logits) 2 1 in
             let labels = Value.reshape targets ~dims in
             let weights = Value.broadcast (Value.scalar_like probability 1.) ~dims in
             ~labels, ~weights
         in
         let raw = Option.map log_inverse ~f:(fun _ -> raw) in
         let joint =
           if groups = 1 then Copy_head.joint_loss else Copy_head.grouped_joint_loss
         in
         (joint ~online [@fox]) ?raw ~probability ~labels ~weights logits
       | false ->
         let probability = layout probability in
         let bonus = (Copy_head.bonus ~online [@fox]) ~targets ~probability logits in
         let bonus =
           match prediction with
           | None -> bonus
           | Some schedule ->
             let primary =
               Value.slice schedule ~dim:0 ~start:0 ~stop:1 |> Value.reshape ~dims:[::]
             in
             Value.mul bonus primary
         in
         Value.sub (standard ()) bonus)
  in
  ~loss, ~peaks
;;

let%fox loss
  ~(config : (Config.t[@static]))
  ?(classes : (Value.t[@shape [ selected ]]) option)
  ?(prediction : (Value.t[@shape [ 3 ]]) option)
  (params : t)
  ~(inputs : (Value.t[@shape [ batch; time ]]))
  ~(targets : (Value.t[@shape [ batch; time ]]))
  : (Value.t[@shape []])
  =
  (* Only a classifier that rounds its cotangents already requires first-order AD. *)
  let first_order =
    match config.fp8_head with
    | Round_gradients _ -> true
    | Disabled | Straight_through -> false
  in
  let classes =
    Option.map classes ~f:(fun ids ->
      Value.reshape ids ~dims:[: 1; (Value.dims ids).:(0) :])
  in
  let ~loss, ~peaks:_ =
    (loss_and_peaks ~config ~first_order [@fox])
      ?classes
      ?prediction
      params
      ~inputs
      ~targets
  in
  loss
;;

let%expect_test "token-specific values preserve the query and key, taking only the \
                 selected features"
  =
  let row width =
    Tensor.Typed.F32.init_flat ~dims:[: 1; 1; width :] ~f:(fun i ->
      F32.of_f64 (F64.unbox (Float.of_int (i + 1))))
    |> Value.of_typed_tensor
  in
  let bank = row 5 in
  let qkv = eval ~f:(fun () -> Value.reshape (row 6) ~dims:[: 1; 1; 3; 2 :]) in
  let show offset =
    let f = add_values ~offset in
    let%fox objective
      ~(bank : (Value.t[@shape [ 1; 1; 5 ]]))
      (qkv : (Value.t[@shape [ 1; 1; 3; 2 ]]))
      : (Value.t[@shape []])
      =
      let packed = (f [@fox]) ~bank qkv in
      Value.mul packed packed |> Value.sum
    in
    let ~bank:embedding, qkv = Fox.jit ~result:`Host (Fox.grad objective) ~bank qkv in
    print_s [%message (qkv : Value.t) (embedding : Value.t)]
  in
  show 0;
  [%expect
    {|
    ((qkv (Tensor ((((2 4) (6 8) (12 16)))) (dims (1 1 3 2)) (type_ Float32)))
     (embedding (Tensor (((12 16 0 0 0))) (dims (1 1 5)) (type_ Float32))))
    |}];
  show 3;
  [%expect
    {|
    ((qkv (Tensor ((((2 4) (6 8) (18 22)))) (dims (1 1 3 2)) (type_ Float32)))
     (embedding (Tensor (((0 0 0 18 22))) (dims (1 1 5)) (type_ Float32))))
    |}]
;;

let%expect_test "value slices follow source blocks across the two layouts" =
  let show config =
    let _, sites =
      Config.schedule config
      |> List.fold_map ~init:0 ~f:(fun block (_, stage) ->
        match stage with
        | `Compact _ | `Mlp _ -> block + 1, None
        | (`Narrow _ | `Wide _) as site ->
          ( block
          , Option.map (value_plane site) ~f:(fun plane ->
              [%message (block : int) (plane : int)]) ))
    in
    List.iter (List.filter_opt sites) ~f:print_s
  in
  show (Config.mixed Config.tiny);
  [%expect
    {|
    ((block 1) (plane 0))
    ((block 2) (plane 1))
    ((block 7) (plane 2))
    ((block 9) (plane 3))
    |}];
  show (Config.mixed9 Config.tiny);
  [%expect
    {|
    ((block 1) (plane 0))
    ((block 2) (plane 1))
    ((block 6) (plane 2))
    ((block 7) (plane 3))
    |}]
;;
