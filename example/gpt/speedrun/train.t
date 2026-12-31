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

For six updates train on 24 classes per microbatch. The first training loss
is log 24. Validation scores all 32 classes even before the switch.

  $ train 2 2 -bias -sampled-classes 24 -sampled-updates 6
  0 3.4657
  5 3.1611
  10 3.0115
  $ awk -F'[ =]' '/^update step=1 / { printf "%.5f\n", $5 }' training.log
  3.17805

Selecting every row in a different order recovers the original training curve.

  $ train 2 2 -bias -sampled-classes 32 -sampled-updates 6
  0 3.4657
  5 3.1546
  10 3.0053
  $ train 2 2 -bias
  0 3.4657
  5 3.1546
  10 3.0053

Grow the sampled classifier twice. The final stage sees all 32 classes.

  $ train 2 2 -bias -sampled-stage 1,22 -sampled-stage 4,26 -sampled-stage 7,full
  0 3.4657
  5 3.1616
  10 3.0126
