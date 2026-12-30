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

Change the accumulation count and rate on the same updates with one or
two replicas. Each row of the report shows the cumulative token count.

  $ growing () {
  >   ./train.exe -tiny -devices "$1" -batch "$2" -context 11 -accumulation 1 \
  >     -stage 3,2,1.5 -stage 5,4 -steps 6 -gap 2 >training.log &&
  >   awk -F'[ =]' '
  >     /^update / {print $3, $7, $9, $11}
  >     /^validation / {printf "loss %.4f\n", $5}
  >   ' training.log
  > }

  $ growing 1 4
  loss 3.4657
  1 44 1 1
  2 88 1 1
  loss 3.3494
  4 264 2 1.5
  loss 3.1948
  6 616 4 1
  loss 3.1451

  $ growing 2 2
  loss 3.4657
  1 44 1 1
  2 88 1 1
  loss 3.3494
  4 264 2 1.5
  loss 3.1948
  6 616 4 1
  loss 3.1451
