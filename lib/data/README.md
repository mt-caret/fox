# Resuming token input

Add `fox.data` to your Dune libraries. Map shards once and keep the files
unchanged until you finish reading. A FineWeb file has a 1024-byte header.
Choose `Uint16_le` for headerless little-endian tokens.

```ocaml
open! Core

let training_data ~seed ~replicas ~replica paths =
  let shards = Iarray.map paths ~f:(Fox_data.map_file_exn ~format:Fineweb) in
  Fox_data.create_exn
    ~split:`Train
    ~order:(Random { seed })
    ~batch_size:32
    ~context:1024
    ~vocabulary:50_257
    ~replicas
    ~replica
    shards
;;

let update ~data ~step ~state ~apply =
  let { Fox_data.windows; next_step; step = _ } =
    Fox_data.read_exn data ~step ~count:2
  in
  let state = apply state windows in
  ~state, ~next_step
;;
```

Each call to `update` reads two global microbatches. Each replica gets
its own contiguous slice from each, stacked in order. With two replicas,
replica 1 gets rows 16–31 of each global draw, yielding a local Int64
tensor of shape `[32; 1025]`. The first 1024 tokens of each row are the
inputs and the last 1024 are their next-token labels.

Start at `step = 0`. Persist `next_step` **only after applying both
microbatches**, alongside the state and seed. If you use
`Fox_checkpoint.step` for optimizer updates, save the data cursor in
your state tree or derive it from the sum of the committed microbatch
counts. Read-ahead, retries and changes in replica count do not change
the global draws. Restore the same shard order and contents, split,
seed, global batch size and context. See the
[checkpoint and replica test](../../test/data/test_fox_data.ml).

Use `Sequential` for a deterministic pass and `Fox_data.steps` to
find the number of complete microbatches. Shards concatenate without
padding, each global row advances by the context length, and a label
at the end of a row becomes the first input of the next. There is no
automatic document reset. A partial tail is omitted. A read past the
last whole batch fails, including grouped reads.
