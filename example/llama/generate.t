Validate options before opening a checkpoint or initializing the backend.

  $ reject () {
  >   if ./generate.exe missing "$@" > out 2> err; then return 1; fi
  >   test ! -s out && sed -n '/^  (/,$ { /^$/q; s/^  //p; }' err
  > }
  $ reject -prompt 1 -scores -generate 1
  (Invalid_argument "Use either -scores or -generate")
  $ reject -prompt 1 -generate 0
  (Invalid_argument "-generate must be positive")
  $ reject -prompt 1,-2
  (Invalid_argument "-prompt IDs must be nonnegative")
