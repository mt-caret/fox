Train on local text so the test never downloads Tiny Shakespeare.

  $ for i in $(seq 1 100); do printf 'abbcacaabc'; done > corpus.txt
  $ train () { ./train.exe -data corpus.txt -steps 2 "$@"; }

Reject bad options before starting training, including an unknown byte that
would fall outside the generation context.

  $ reject () {
  >   if train "$@" > out 2> err; then return 1; fi
  >   test ! -s out && sed -n '/^  (/,$ { /^$/q; s/^  //p; }' err
  > }
  $ reject -generate -1
  (Invalid_argument "-generate must be nonnegative")
  $ reject -generate 1 -prompt ""
  (Invalid_argument "-prompt cannot be empty when generating")
  $ reject -generate 1 -prompt "?$(cat corpus.txt)"
  (Invalid_argument "-prompt byte '?' at offset 0 is absent from training")
  $ reject -checkpoint missing/gpt.bin
  (src/exn.ml.Reraised "Cannot write -checkpoint in \"missing\""
   (Unix.Unix_error "No such file or directory" stat "((filename missing))"))

  $ reject -checkpoint .
  (Invalid_argument "-checkpoint \".\" is not a regular file")
  $ reject -checkpoint corpus.txt/gpt.bin
  (src/exn.ml.Reraised "Cannot write -checkpoint in \"corpus.txt\""
   (Invalid_argument "Not a directory"))

On CPU the optimizer moments and weights must match byte-for-byte after resume.

  $ train -checkpoint continuous.bin > /dev/null
  $ train -stop-after 1 -checkpoint resumed.bin > /dev/null
  $ train -resume resumed.bin -checkpoint resumed.bin > /dev/null
  $ cmp continuous.bin resumed.bin

Sampling from a finished checkpoint validates once and generates one byte.

  $ train -resume resumed.bin -generate 1 -prompt ab > sample
  $ grep -c Validation sample
  1
  $ tail -n 1 sample | grep -Eq '^ab[abc]$'

Mixed precision changes the updates and keeps checkpoints readable in Float32.

  $ train -bf16 -checkpoint mixed.bin > mixed
  $ grep -c Training mixed
  2
  $ cmp -s continuous.bin mixed.bin
  [1]
  $ train -resume mixed.bin -generate 1 -prompt ab > sample
  $ tail -n 1 sample | grep -Eq '^ab[abc]$'
