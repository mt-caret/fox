Small differences in reciprocal square roots can change how later weights
round to Bfloat16. Limit CPU code generation to AVX2 and use 1 / sqrt(x)
in this transcript to compare validation loss to four decimal places.

  $ export XLA_FLAGS="--xla_cpu_max_isa=AVX2 --xla_cpu_enable_platform_dependent_math=false"

A pair of replicas reads the same batch as one, split across two devices.
Use a context that does not divide the vocabulary so overlapping rows change
the synthetic sequence. Compare losses after updating both optimizers.

  $ train () {
  >   devices=$1
  >   batch=$2
  >   shift 2
  >   ./train.exe -tiny -devices "$devices" -batch "$batch" -context 11 -accumulation 2 \
  >     -steps 10 -gap 5 "$@" >training.log &&
  >   awk -F'[ =]' '/^validation / { printf "%d %.4f\n", $3, $5 }' training.log
  > }

  $ train 1 4
  0 3.4657
  5 3.1596
  10 3.0098

  $ train 2 2
  0 3.4657
  5 3.1596
  10 3.0098

Both NorMuon variants update the hidden projections. Select the auxiliary
rates independently of the matrix optimizer.

  $ train 1 4 -optimizer normuon
  0 3.4657
  5 3.1595
  10 3.0099

  $ train 2 2 -optimizer normuon12 -record-rates
  0 3.4657
  5 3.2267
  10 3.1132

Train biases for all projections, including the classifier.

  $ train 2 2 -optimizer normuon12 -record-rates -bias
  0 3.4657
  5 3.2230
  10 3.1096

Eleven feed-forward blocks share the sequence with seven attention sublayers.

  $ train 1 4 -architecture seven -optimizer normuon12 -record-rates -bias
  0 3.4657
  5 3.2257
  10 3.1120

Narrow attention in five of the blocks, keeping the same feed-forward widths.

  $ train 1 4 -architecture mixed -optimizer normuon12 -record-rates -bias
  0 3.4657
  5 3.2257
  10 3.1118

  $ train 1 4 -architecture mixed
  0 3.4657
  5 3.1604
  10 3.0112
