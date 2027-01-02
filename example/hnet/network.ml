open! Core
open! Ox
open! Fox_core

module Config = struct
  type architecture =
    | Hnet
    | Transformer_outer
    | Flat
  [@@deriving sexp_of]

  type t =
    { architecture : architecture
    ; outer_width : int
    ; outer_layers : int
    ; width : int
    ; layers : int
    ; heads : int
    ; state : int
    ; depth : int
    ; block : int
    ; target : float
    ; products : Layers.products
    ; fused_attention : bool
    }
  [@@deriving sexp_of]

  let large =
    { architecture = Hnet
    ; outer_width = 1024
    ; outer_layers = 4
    ; width = 1536
    ; layers = 22
    ; heads = 16
    ; state = 128
    ; depth = 64
    ; block = 256
    ; target = 6.
    ; products = Float32
    ; fused_attention = false
    }
  ;;

  let medium =
    { large with
      outer_width = 256
    ; outer_layers = 2
    ; width = 384
    ; layers = 10
    ; heads = 6
    ; state = 32
    ; block = 128
    }
  ;;

  let small =
    { large with
      outer_width = 64
    ; outer_layers = 2
    ; width = 96
    ; layers = 6
    ; heads = 4
    ; state = 16
    ; depth = 16
    ; block = 64
    }
  ;;

  let tiny =
    { large with
      outer_width = 16
    ; outer_layers = 1
    ; width = 24
    ; layers = 2
    ; heads = 2
    ; state = 4
    ; depth = 8
    ; block = 8
    }
  ;;

  let validate
    ({ architecture
     ; outer_width
     ; outer_layers
     ; width
     ; layers
     ; heads
     ; state
     ; depth
     ; block
     ; target
     ; products
     ; fused_attention
     } as config)
    =
    let valid_depth d = d > 0 && (d % if fused_attention then 8 else 4) = 0 in
    let valid_heads = heads > 0 && width % heads = 0 && valid_depth (width / heads) in
    let hierarchical =
      outer_width > 0
      && outer_width < width
      && outer_layers > 0
      && Float.(is_finite target && target > 1.)
    in
    let valid_outer =
      match architecture with
      | Flat -> true
      | Hnet ->
        hierarchical && state > 0 && depth > 0 && 2 * outer_width % depth = 0 && block > 0
      | Transformer_outer -> hierarchical && valid_depth depth && outer_width % depth = 0
    in
    let uses_bfloat16 =
      match products with
      | Float32 -> false
      | Bfloat16_inputs | Bfloat16_products | Bfloat16_mixed_ssd -> true
    in
    if width <= 0
       || layers <= 0
       || (not (valid_heads && valid_outer))
       || (fused_attention && not uses_bfloat16)
    then raise_s [%message "Invalid H-Net configuration" (config : t)]
  ;;
end

module Stack = struct
  module Mixers = Layers.Stack (Mamba2)
  module Blocks = Layers.Stack (Transformer)

  type t =
    { mixers : Mixers.t
    ; blocks : Blocks.t
    ; gain : Value.t [@shape [ width ]]
    }
  [@@deriving fox]

  let create ~config ~width ~mixers ~blocks ~residuals rng =
    let mixers =
      Iarray.init mixers ~f:(fun _ ->
        Mamba2.create ~width ~depth:config.Config.depth ~state:config.state ~residuals rng)
    in
    let blocks =
      Iarray.init blocks ~f:(fun _ -> Transformer.create ~width ~residuals rng)
    in
    { mixers = Mixers.create mixers
    ; blocks = Blocks.create blocks
    ; gain = Layers.gain width
    }
  ;;

  let%fox forward
    ~(config : (Config.t[@static]))
    ({ mixers; blocks; gain } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let { Config.products; fused_attention; heads; block; _ } = config in
    let x =
      Mixers.fold mixers ~layers:config.outer_layers ~init:x ~f:(fun x m ->
        (Mamba2.forward ~products ~block [@fox]) m x)
    in
    let x =
      if Blocks.is_empty blocks
      then x
      else (
        let dims = Value.dims x in
        let heads =
          if dims.:(2) = config.width then heads else dims.:(2) / config.depth
        in
        let rotary =
          Fox_nn.Rotary.create ~time:dims.:(1) ~depth:(dims.:(2) / heads / 2) ()
        in
        let layers =
          if dims.:(2) = config.width then config.layers else config.outer_layers
        in
        Blocks.fold blocks ~layers ~init:x ~f:(fun x layer ->
          (Transformer.forward ~products ~heads ~fused_attention [@fox]) ~rotary layer x))
    in
    (Layers.norm [@fox]) ~weight:gain x
  ;;
end

module Hierarchy = struct
  type t =
    { encoder : Stack.t
    ; router : Chunking.Router.t
    ; residual : Value.t [@shape [ width; width ]]
    ; bias : Value.t [@shape [ width ]]
    ; decoder : Stack.t
    }
  [@@deriving fox]
end

module Outer = struct
  type t =
    { embedding : Value.t [@shape [ 256; width ]]
    ; hierarchy : (Hierarchy.t option[@fox.spec Fox.Spec.option Hierarchy.fox_spec])
    ; output : Value.t [@shape [ width; 256 ]]
    }
  [@@deriving fox]
end

module Inner = struct
  type t =
    { padding :
        (Value.t option
        [@fox.spec Fox.Spec.option (Fox.Spec.tensor [ Fox.Dim.var "extra" ])]
        (* The main network has its own width, checked by [Stack.forward]. *))
    ; stack : (Stack.t[@fox.spec Fox.Spec.tree (module Stack)])
    }
  [@@deriving fox]

  let%fox forward
    ~(config : (Config.t[@static]))
    ({ padding; stack } : t)
    (x : (Value.t[@shape [ batch; time; width ]]))
    : (Value.t[@shape [ batch; time; width ]])
    =
    let dims = Value.dims x in
    let x =
      match padding with
      | None -> x
      | Some pad ->
        let extra = (Value.dims pad).:(0) in
        let pad = Value.broadcast pad ~dims:[: dims.:(0); dims.:(1); extra :] in
        Value.concat [ x; pad ] ~dim:2
    in
    (Stack.forward ~config [@fox]) stack x |> Value.slice ~dim:2 ~start:0 ~stop:dims.:(2)
  ;;
end

type t =
  { outer : Outer.t
  ; inner : Inner.t
  }
[@@deriving fox]

let create ~config ~seed =
  Config.validate config;
  let { Config.architecture; outer_width; outer_layers; width; layers; _ } = config in
  let rng = Splittable_random.of_int seed in
  let backbone_rng = Splittable_random.split rng in
  let ~byte_width, ~mixers, ~blocks =
    match architecture with
    | Flat -> ~byte_width:width, ~mixers:0, ~blocks:0
    | Hnet -> ~byte_width:outer_width, ~mixers:outer_layers, ~blocks:0
    | Transformer_outer -> ~byte_width:outer_width, ~mixers:0, ~blocks:outer_layers
  in
  let residuals = 2 * (mixers + (2 * blocks)) in
  let hierarchy, padding =
    match architecture with
    | Flat -> None, None
    | Hnet | Transformer_outer ->
      let outer () =
        Stack.create ~config ~width:byte_width ~mixers ~blocks ~residuals rng
      in
      let encoder = outer () in
      let hierarchy : Hierarchy.t =
        { encoder
        ; router = Chunking.Router.create ~width:byte_width
        ; residual = Layers.zeros [: byte_width; byte_width :]
        ; bias = Layers.zeros [: byte_width :]
        ; decoder = outer ()
        }
      in
      Some hierarchy, Some (Layers.zeros [: width - byte_width :])
  in
  let stack =
    Stack.create
      ~config
      ~width
      ~mixers:0
      ~blocks:layers
      ~residuals:(residuals + (2 * layers))
      backbone_rng
  in
  let outer : Outer.t =
    { embedding = Layers.weight ~inputs:256 ~outputs:byte_width rng
    ; hierarchy
    ; output = Layers.weight ~inputs:byte_width ~outputs:256 rng
    }
  in
  { outer; inner = { padding; stack } }
;;

let%fox encode
  ~(config : (Config.t[@static]))
  ({ Hierarchy.encoder; router; _ } : Hierarchy.t)
  (x : (Value.t[@shape [ batch; bytes; width ]]))
  : features:(Value.t[@shape [ batch; bytes; width ]])
    * probabilities:(Value.t[@shape [ batch; bytes ]])
  =
  let features = (Stack.forward ~config [@fox]) encoder x in
  let probabilities = (Chunking.Router.probabilities [@fox]) router features in
  ~features, ~probabilities
;;

let%fox plan
  ~(config : (Config.t[@static]))
  ({ embedding; hierarchy; output = _ } : Outer.t)
  (tokens : (Value.t[@shape [ batch; bytes ]]))
  : boundaries:(Value.t[@shape [ batch; bytes ]]) * required:(Value.t[@shape []])
  =
  let hierarchy =
    Option.value_exn hierarchy ~message:"Flat byte models have no routing plan"
  in
  let x = (Fox_nn.embedding [@fox]) ~weight:embedding tokens in
  let ~features:_, ~probabilities = (encode ~config [@fox]) hierarchy x in
  let boundaries = (Chunking.boundaries [@fox]) probabilities in
  ~boundaries, ~required:((Chunking.required_slots [@fox]) boundaries)
;;

let%fox forward
  ~(config : (Config.t[@static]))
  ~(slots : (int[@static]))
  ?(boundaries : (Value.t[@shape [ batch; bytes ]]) option)
  ({ outer = { embedding; hierarchy; output }; inner } : t)
  (tokens : (Value.t[@shape [ batch; bytes ]]))
  : logits:(Value.t[@shape [ batch; bytes; 256 ]])
    * ratio:(Value.t[@shape []])
    * fraction:(Value.t[@shape []])
  =
  let x = (Fox_nn.embedding [@fox]) ~weight:embedding tokens in
  let bytes = (Value.dims tokens).:(1) in
  if slots < 1 || slots > bytes || (slots <> bytes && Option.is_none boundaries)
  then invalid_arg "H-Net needs a routing plan to use fewer slots than bytes";
  let ~decoded, ~ratio, ~fraction =
    match hierarchy with
    | None ->
      if Option.is_some boundaries
      then invalid_arg "Flat byte models have no routing plan";
      let decoded = (Inner.forward ~config [@fox]) inner x in
      ~decoded, ~ratio:(Value.of_float32 0.s), ~fraction:(Value.of_float32 1.s)
    | Some ({ residual; bias; decoder; _ } as hierarchy) ->
      let ~features, ~probabilities = (encode ~config [@fox]) hierarchy x in
      let boundaries =
        Option.value_or_thunk boundaries ~default:(fun () ->
          (Chunking.boundaries [@fox]) probabilities)
      in
      let ratio =
        (Chunking.ratio_loss ~target:config.target [@fox]) ~boundaries probabilities
      in
      let fraction = Value.cast boundaries Float32 |> Value.mean in
      let ~routing, ~chunks =
        (Chunking.compact ~slots [@fox]) ~boundaries ~probabilities features
      in
      let chunks = (Inner.forward ~config [@fox]) inner chunks in
      let skip =
        (Fox_nn.linear ~precision:`Highest () [@fox]) ~weight:residual ~bias features
      in
      let decoded =
        (Chunking.expand [@fox]) routing chunks
        |> Value.add skip
        |> (Stack.forward ~config [@fox]) decoder
      in
      ~decoded, ~ratio, ~fraction
  in
  let logits = (Layers.linear ~products:config.products [@fox]) ~weight:output decoded in
  ~logits, ~ratio, ~fraction
;;
