Train the same number of sequences on one and two replicas. Use small
tables so both hash collisions and the reserved rows contribute gradients.

  $ run_ngram () {
  >   ./train.exe -tiny -devices "$1" -batch "$2" -context 11 -accumulation 2 \
  >     -ngram-rows 16 -ngram-width 8 -ngram-lr 0.56 -steps 10 -gap 5 >ngram.log &&
  >   awk -F'[ =]' '/^validation / { printf "%d %.4f\n", $3, $5 }' ngram.log
  > }

  $ run_ngram 1 4
  0 3.4657
  5 3.1595
  10 3.0101

  $ run_ngram 2 2
  0 3.4657
  5 3.1595
  10 3.0101
