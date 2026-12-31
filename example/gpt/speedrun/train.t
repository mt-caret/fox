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

Train the classifier with straight-through gradients, then train both
projection families with rounded cotangents on two replicas. Each run
evaluates the learned weights with the ordinary Bfloat16 projections.

  $ train 1 4 -optimizer normuon12 -record-rates -bias -fp8-head ste
  0 3.4657
  5 3.2232
  10 3.1102

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-dscale 64
  0 3.4657
  5 3.2233
  10 3.1099

Switch after the fifth update. The first validation matches the all-FP8
run above and the second reflects five Bfloat16 updates. Setting the
prefix length to zero also runs the first five updates in Bfloat16.

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-updates 5
  0 3.4657
  5 3.2233
  10 3.1097

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-updates 0
  0 3.4657
  5 3.2229
  10 3.1096

Use the preceding update's MLP ranges on each replica. Both runs see the
same prefix. The second changes to Bfloat16 after five FP8 updates.

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-lagged
  0 3.4657
  5 3.2233
  10 3.1098

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-lagged -fp8-updates 5
  0 3.4657
  5 3.2233
  10 3.1095
