Small differences in reciprocal square roots can change how later weights
round to Bfloat16. Limit CPU code generation to AVX2 and use 1 / sqrt(x)
in this transcript to compare validation loss to four decimal places.

  $ export XLA_FLAGS="--xla_cpu_max_isa=AVX2 --xla_cpu_enable_platform_dependent_math=false"

Check the reservation before preparing data or initializing CUDA.
Hide backtraces and remove the empty lines in the exception printer.

  $ OCAMLRUNPARAM=b=0 ./train.exe -tiny -memory-fraction 0.35 2>message
  [1]
  $ sed '/^ *$/d' message
  Uncaught exception:
    (Invalid_argument "-memory-fraction requires -cuda")

  $ OCAMLRUNPARAM=b=0 ./train.exe -tiny -cuda -memory-fraction nan 2>message
  [1]
  $ sed '/^ *$/d' message
  Uncaught exception:
    (Invalid_argument "-memory-fraction must be in (0, 1]")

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

Reduce the momentum of NorMuon and Muon from 0.95 to 0.90.
The auxiliary parameters keep the same AdamW settings.

  $ train 1 4 -optimizer normuon12 -record-rates -momentum 0.9
  0 3.4657
  5 3.2266
  10 3.1131

  $ train 1 4 -optimizer muon -record-rates
  0 3.4657
  5 3.2265
  10 3.1130

  $ train 1 4 -optimizer muon -record-rates -momentum 0.9
  0 3.4657
  5 3.2264
  10 3.1129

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

Use half as many hidden units in both MLPs. NorMuon tracks the new
dimensions while the expansion and contraction keep their own biases.

  $ train 1 4 -optimizer normuon -record-rates -bias -mlp-factor 2 -seed 42
  0 3.4657
  5 3.2241
  10 3.1114

Train biases for all projections, including the classifier.

  $ train 2 2 -optimizer normuon12 -record-rates -bias
  0 3.4657
  5 3.2230
  10 3.1096

Keep the output and input tables tied at the first evaluation. Untie
them after step five in the second run, retaining the Adam moments.

  $ train 1 4 -optimizer normuon12 -record-rates -bias -tie-steps 10
  0 3.4712
  5 3.2785
  10 3.1822

  $ train 2 2 -optimizer normuon12 -record-rates -bias -tie-steps 5
  0 3.4712
  5 3.2785
  10 3.1792

  $ check_close () {
  >   tol=$1
  >   actual=$2
  >   awk -v tol="$tol" '
  >     NR == FNR { expected[NR] = $0; n = NR; next }
  >     {
  >       m++
  >       nf = split(expected[m], e)
  >       if (NF != nf) { print "line", m, "fields:", $0, "vs", expected[m]; err = 1; next }
  >       for (i = 1; i <= NF; i++) {
  >         if (i == NF && $i ~ /^-?[0-9]+\.[0-9]+$/) {
  >           d = $i - e[i]; if (d < 0) d = -d
  >           if (d > tol) { printf "line %d: got %s expected %s (diff %.6f > %.6f)\n", m, $0, expected[m], d, tol; err = 1 }
  >         } else if ($i != e[i]) {
  >           print "line", m, "got:", $0, "expected:", expected[m]; err = 1
  >         }
  >       }
  >     }
  >     END { if (m != n) { print "lines:", m, "vs", n; err = 1 }; if (!err) print "ok"; exit err }
  >   ' - "$actual"
  > }

Train the classifier with straight-through gradients, then train both
projection families with rounded cotangents on two replicas. Each run
evaluates the learned weights with the ordinary Bfloat16 projections.
FP8 quantization sits near rounding boundaries across CPU ISAs, so check
losses within 5e-4 while comparing paired runs directly.

  $ train 1 4 -optimizer normuon12 -record-rates -bias -fp8-head ste >fp8.out
  $ check_close 0.0005 fp8.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1099
  > EOF
  ok

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-dscale 64 >fp8_joint.out
  $ check_close 0.0005 fp8_joint.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1097
  > EOF
  ok

Enabling both projections separately reproduces the joint flag. Enabling
only the expansion keeps the contraction in Bfloat16. The
contraction alone can use peaks from the preceding update.

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp-up full -fp8-mlp-down full -fp8-dscale 64 >fp8_separate.out
  $ diff -u fp8_joint.out fp8_separate.out

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp-up full -fp8-dscale 64 >fp8.out
  $ check_close 0.0005 fp8.out <<'EOF'
  > 0 3.4657
  > 5 3.2234
  > 10 3.1098
  > EOF
  ok

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp-down full -fp8-lagged >fp8.out
  $ check_close 0.0005 fp8.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1096
  > EOF
  ok

Switch after the fifth update. The first validation matches the all-FP8
run above and the second reflects five Bfloat16 updates. Setting the
prefix length to zero also runs the first five updates in Bfloat16.

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-updates 5 >fp8_switch.out
  $ check_close 0.0005 fp8_switch.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1094
  > EOF
  ok

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-updates 0 >fp8.out
  $ check_close 0.0005 fp8.out <<'EOF'
  > 0 3.4657
  > 5 3.2229
  > 10 3.1095
  > EOF
  ok

Use the preceding update's MLP ranges on each replica. Both runs see the
same prefix. The second changes to Bfloat16 after five FP8 updates.

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-lagged >fp8_lagged.out
  $ check_close 0.0005 fp8_lagged.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1098
  > EOF
  ok

  $ train 2 2 -optimizer normuon12 -record-rates -bias -fp8-head full -fp8-mlp full -fp8-lagged -fp8-updates 5 >fp8_lagged_switch.out
  $ head -n 2 fp8_lagged.out >fp8_lagged_prefix.out
  $ head -n 2 fp8_lagged_switch.out >fp8_lagged_switch_prefix.out
  $ diff -u fp8_lagged_prefix.out fp8_lagged_switch_prefix.out
  $ check_close 0.0005 fp8_lagged_switch.out <<'EOF'
  > 0 3.4657
  > 5 3.2233
  > 10 3.1094
  > EOF
  ok

For six updates train on 24 classes per microbatch. The first training loss
is log 24. Validation scores all 32 classes even before the switch.

  $ train 2 2 -bias -sampled-classes 24 -sampled-updates 6
  0 3.4657
  5 3.1611
  10 3.0115
  $ awk -F'[ =]' '/^update step=1 / { printf "%.4f\n", $5 }' training.log
  3.1781

Weighting the sampled negatives by inverse inclusion probabilities recovers
the full partition for uniform scores. There are 22 exact positive classes
in each local batch in this example.

  $ train 2 2 -sampled-classes 24 -sampled-updates 10 -sampling corrected
  0 3.4657
  5 3.1661
  10 3.0162
  $ awk -F'[ =]' '/^update step=1 / { printf "%.5f\n", $5 }' training.log
  3.46574

Selecting every row in a different order recovers the original training curve.

  $ train 2 2 -bias -sampled-classes 32 -sampled-updates 6
  0 3.4657
  5 3.1546
  10 3.0053
  $ train 2 2 -bias
  0 3.4657
  5 3.1546
  10 3.0053

Draw on the same pairs of sequences, first with separate microbatches,
then with two classifier groups in a single decoder pass and prefetch
enabled. The copy head uses the token IDs from the corresponding group.
Both runs finish with the full classifier.

  $ grouped () {
  >   policy=$1
  >   shift
  >   batch=$1
  >   count=$2
  >   groups=$3
  >   shift 3
  >   ./train.exe -tiny -devices 1 -context 11 -batch "$batch" -accumulation "$count" \
  >     -sample-groups "$groups" -validation "$count" -steps 10 -gap 5 -sampling "$policy" \
  >     -copy-head -bias -sampled-stage 1,28 -sampled-stage 7,full \
  >     -mtp-schedule-steps 10 "$@" >group.log &&
  >   awk -F'[ =]' '/^validation / { printf "%d %.4f\n", $3, $5 }' group.log
  > }
  $ grouped corrected 2 2 1
  0 3.4965
  5 3.2296
  10 3.0772
  $ grouped corrected 4 1 2 -prefetch
  0 3.4965
  5 3.2296
  10 3.0772

Stratified sampling counts the first 32 training labels in tiny mode. The
two runs cross that boundary on the same update. They freeze the same
ranking even though only the second run prefetches its next batch.

  $ grouped stratified 2 2 1
  0 3.4965
  5 3.2304
  10 3.0782
  $ grouped stratified 4 1 2 -prefetch
  0 3.4965
  5 3.2304
  10 3.0782

Prefetch across both classifier transitions. The final stage sees all 32 classes.

  $ train 2 2 -prefetch -bias -sampled-stage 1,22 -sampled-stage 4,26 -sampled-stage 7,full
  0 3.4657
  5 3.1616
  10 3.0126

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

Keep the full causal prefix in two layers. Train and evaluate with only
the three most recent keys in the other five attention layers.

  $ train 1 4 -architecture mixed -narrow-window 3
  0 3.4657
  5 3.1603
  10 3.0111
  $ grep '^narrow_window=' training.log
  narrow_window=3

Use nine feed-forward blocks with five compact layers. Physical indices 6
and 7 denote the last narrow and full-width attention blocks respectively.

  $ train 1 4 -architecture mixed9 -narrow-window 3 -compact-factor 2 \
  >   -compact-mlp 1 -compact-mlp 3 -compact-mlp 5 -compact-mlp 6 -compact-mlp 7 \
  >   -optimizer normuon12 -record-rates -bias -ngram-rows 256 -validation-f32
  0 3.4657
  5 3.2294
  10 3.1140
  $ grep -E '^(architecture|narrow_window|compact_mlps)=' training.log
  architecture=mixed9 mlps=9 attention=7 narrowed=5 parameters=19912 width=16 heads=2
  narrow_window=3
  compact_mlps=1,3,5,6,7 hidden=32

Enable the four independent value embeddings. The vocabulary has
32 input IDs and the slices take 8 + 8 + 8 + 16 channels per ID.

  $ train 1 4 -architecture mixed9 -value-embeddings -bias
  0 3.4657
  5 3.1559
  10 3.0062
  $ grep -E '^(architecture|value_embeddings)=' training.log
  architecture=mixed9 mlps=9 attention=7 narrowed=5 parameters=26712 width=16 heads=2
  value_embeddings=true

A 24-wide tiny decoder has three heads, including in its narrow blocks.
The hidden projection in each feed-forward sublayer is 96-wide.

  $ train 1 4 -architecture mixed -width 24
  0 3.4657
  5 3.0114
  10 2.7924
  $ grep '^architecture=' training.log
  architecture=mixed mlps=11 attention=7 narrowed=5 parameters=63072 width=24 heads=3

Supervise three horizons during early training. The initial validation
still measures ordinary next-token cross entropy. Each replica receives
the same weights at every step.

  $ train 1 4 -mtp-schedule-steps 10
  0 3.4657
  5 3.1845
  10 3.0272

  $ train 2 2 -mtp-schedule-steps 10
  0 3.4657
  5 3.1845
  10 3.0272

Use straight-through QKV gradients and rounded attention output gradients.
Each precision and microbatch count gets a separate scan. Three
microbatches make an incorrect FP8 gradient multiplier visible even when
a factor of two would leave the quantized result unchanged. Revisit one
microbatch with a full vocabulary, then switch to Bfloat16 at count three.

  $ ./train.exe -tiny -devices 2 -batch 2 -context 11 -steps 8 -gap 2 \
  >   -accumulation 1 -stage 3,3,1.5 -stage 5,1 -stage 7,3 \
  >   -sampled-stage 1,22 -sampled-stage 3,26 -sampled-stage 5,full \
  >   -mtp-schedule-steps 6 -optimizer normuon12 -record-rates -bias \
  >   -architecture mixed -fp8-head full -fp8-mlp full -fp8-lagged \
  >   -fp8-qkv ste -fp8-attention-output full -fp8-updates 6 -seed 1337 >training.log
  $ awk -F'[ =]' '
  >   /^update / {print $3, $7, $9}
  >   /^validation / {printf "loss %.4f\n", $5}
  > ' training.log
  loss 3.4657
  1 44 1
  2 88 1
  loss 3.3859
  4 352 3
  loss 3.2577
  6 440 1
  loss 3.1876
  8 704 3
  loss 3.1592

Round both attention projections, including the projection cotangents.

  $ train 1 4 -optimizer normuon12 -record-rates -bias -fp8-qkv full -fp8-attention-output full >fp8.out
  $ check_close 0.0005 fp8.out <<'EOF'
  > 0 3.4657
  > 5 3.2230
  > 10 3.1095
  > EOF
  ok

One copy gate belongs to the classifier in every replica. Repeated input
tokens become useful once the 32-token synthetic stream wraps around.

  $ score () {
  >   ./train.exe -tiny -copy-head -validation-f32 -bias -accumulation 2 \
  >     -steps 6 -gap 3 "$@" >training.log &&
  >   awk -F'[ =]' '/^validation / { printf "%d %.4f\n", $3, $5 }' training.log
  > }
  $ score -context 40 -devices 1 -batch 4
  0 3.4886
  3 3.3183
  6 3.2302
  $ score -context 40 -devices 2 -batch 2
  0 3.4886
  3 3.3183
  6 3.2302

Pair consecutive rows only for copying. The 24-token transformer rows
are too short to see a repeated token. Each 48-token copy window sees
the wrap. Each sampled group on the two replicas draws the full
vocabulary with its own local numbering.

  $ score -context 24 -devices 1 -batch 8 -copy-rows 2
  0 3.4850
  3 3.3100
  6 3.2223
  $ score -context 24 -devices 2 -batch 4 -copy-rows 2 \
  >   -sampled-stage 1,33 -sample-groups 2 -sampling corrected
  0 3.4850
  3 3.3100
  6 3.2223

A full-row tail in groups of two is equivalent to disjoint pairs.
Giving each group its own sampled classifier preserves both that
boundary and the full-vocabulary validation score.

  $ score -context 24 -devices 2 -batch 4 -copy-tail 24 \
  >   -sampled-stage 1,33 -sample-groups 2 -sampling corrected
  0 3.4850
  3 3.3100
  6 3.2223

Reserve the copy gate in the sampled classifier too. Switch back to full
vocabulary while the model continues to predict multiple horizons.

  $ score -context 9 -devices 2 -batch 1 -sampled-classes 20 -sampled-updates 2 -mtp-schedule-steps 6
  0 3.4965
  3 3.3464
  6 3.2499

Shorter validation rows change the copy history without moving any training
or scoring targets. Each invocation scores two global microbatches.

  $ score_context () {
  >   ./train.exe -tiny -steps 2 -gap 2 -validation 2 -validation-f32 \
  >     -accumulation 2 -copy-head -bias "$@" >context.log &&
  >   awk -F'[ =]' '
  >     /^speedrun / {print $8, $9, $10, $11}
  >     /^validation_plan / {print}
  >     /^(validation|overlap) / {printf "%s %d %.4f\n", $1, $3, $5}
  >     /^update step=2 / {printf "%s %d %.4f %s %d\n", $1, $3, $5, $6, $7}
  >   ' context.log
  > }

  $ score_context -context 40 -devices 2 -batch 1
  tokens_per_update 160 eval_tokens 160
  validation 0 3.4886
  update 2 3.4357 tokens 320
  validation 2 3.3897

  $ score_context -context 40 -devices 2 -batch 1 -validation-context 20
  tokens_per_update 160 eval_tokens 160
  validation_plan context=20 batch=2 first_eligible=1
  validation 0 3.4965
  update 2 3.4357 tokens 320
  validation 2 3.4139

Build fresh n-gram histories for the longer validation rows on one device.

  $ score_context -context 40 -devices 1 -batch 2 -ngram-rows 256 -validation-context 80
  tokens_per_update 160 eval_tokens 160
  validation_plan context=80 batch=1 first_eligible=1
  validation 0 3.4774
  update 2 3.4384 tokens 320
  validation 2 3.3555

The overlap score splits validation rows in half. Nine-token training rows
are fine when validation uses eighteen. Only the pointer spans each pair.

  $ score_context -context 9 -devices 2 -batch 4 -copy-rows 2 -validation-context 18 -score-overlap
  tokens_per_update 144 eval_tokens 144
  validation_plan context=18 batch=2 first_eligible=1
  overlap 0 3.4887
  validation 0 3.4912
  update 2 3.4466 tokens 288
  overlap 2 3.3848
  validation 2 3.3867

Two groups per replica at training time become two groups of three rows
when scoring. Moving the second group to another replica must preserve the
first complete group, then shift even the first row of that next replica.
The classifier switches to full vocabulary on update two.

  $ score_context -context 18 -batch 8 -devices 1 -sample-groups 2 \
  >   -validation-context 24 -copy-tail 12 -score-overlap \
  >   -sampled-stage 1,33 -sampled-stage 2,full -sampling corrected
  tokens_per_update 288 eval_tokens 288
  validation_plan context=24 batch=6 first_eligible=1
  overlap 0 3.4873
  validation 0 3.4908
  update 2 3.4443 tokens 576
  overlap 2 3.3829
  validation 2 3.3863

  $ score_context -context 18 -batch 4 -devices 2 \
  >   -validation-context 24 -copy-tail 12 -score-overlap \
  >   -sampled-stage 1,33 -sampled-stage 2,full -sampling corrected
  tokens_per_update 288 eval_tokens 288
  validation_plan context=24 batch=3 first_eligible=1
  overlap 0 3.4873
  validation 0 3.4908
  update 2 3.4443 tokens 576
  overlap 2 3.3829
  validation 2 3.3863

An 80-token row cannot straddle two replicas. A paired copy window also
needs two complete rows on each replica.

  $ reject_context () {
  >   if ./train.exe -tiny -devices 2 -context 40 -validation-context 80 "$@" >out 2>err; then
  >     return 1
  >   fi
  >   test ! -s out && sed -n '/^  (/,$ { /^$/q; s/^  //p; }' err
  > }
  $ reject_context -batch 1
  (Invalid_argument
   "-validation-context must be a positive divisor of -batch * -context")

  $ reject_context -batch 2 -copy-head -copy-rows 2
  (Invalid_argument
   "-validation-context leaves an incomplete copy window on each device")

A tail can fit the training groups but leave only one row in each
validation group.

  $ reject_context -batch 4 -copy-head -copy-tail 20 -sample-groups 2
  (Invalid_argument "A copy tail needs at least two rows per group")

On a ten-step run check the start of the last quarter at update eight,
even when the learning rate schedule is longer. Keep all update logs and
the final score between multiples of the gap.

  $ cadence () {
  >   ./train.exe -tiny -steps 10 -schedule-steps 40 -gap 4 -validation 2 \
  >     -devices 1 -batch 4 -context 8 -accumulation 2 -validation-f32 \
  >     -ngram-rows 256 -prefetch -ngram-prefetch "$@" >cadence.log &&
  >   awk -F'[ =]' '
  >     /^validation_plan / {print}
  >     /^(update|validation) / {printf "%s %d %.4f\n", $1, $3, $5}
  >   ' cadence.log
  > }
  $ cadence
  validation 0 3.4657
  update 1 3.4657
  update 4 3.2794
  validation 4 3.2133
  update 8 3.0070
  validation 8 2.9363
  update 10 2.8638
  validation 10 2.7877

  $ cadence -late-validation
  validation_plan context=8 batch=4 first_eligible=8
  validation 0 3.4657
  update 1 3.4657
  update 4 3.2794
  update 8 3.0070
  validation 8 2.9363
  update 10 2.8638
  validation 10 2.7877

Train with every MLP compact. There are no ordinary projections or
FP8 calibration slots to update.

  $ ./train.exe -tiny -compact-mlp 0 -compact-mlp 1 -compact-factor 3 \
  >   -batch 2 -context 8 -steps 8 -gap 4 -accumulation 2 \
  >   -optimizer normuon12 -record-rates -bias -fp8-mlp full -fp8-lagged >compact.log
  $ awk -F'[ =]' '/^compact_mlps/ {print} /^validation/ {printf "%d %.4f\n", $3, $5}' compact.log >compact.out
  $ check_close 0.0005 compact.out <<'EOF'
  > compact_mlps=0,1 hidden=48
  > 0 3.4657
  > 4 3.2744
  > 8 3.1813
  > EOF
  ok

The suffix predictor changes only validation. Its output stays separate
from the learned model's loss, even when both use the copy head.

  $ ./train.exe -tiny -copy-head -validation-f32 -bias -accumulation 2 \
  >   -steps 6 -gap 3 -context 40 -devices 2 -batch 2 -score-suffix >suffix.log
  $ awk -F'[ =]' '/^(suffix|validation) / {printf "%s %d %.4f\n", $1,$3,$5}' suffix.log
  suffix 0 3.3748
  validation 0 3.4886
  suffix 3 3.2213
  validation 3 3.3183
  suffix 6 3.1393
  validation 6 3.2302

Combine a compact block, an exact copy gate, two extra horizons and a
sampled classifier. Cross the switch to full vocabulary and then use a
Bfloat16 tail. Report both scores without adding predictions to the count
of training targets.

  $ ./train.exe -tiny -width 32 -batch 2 -context 9 -devices 2 -steps 9 -gap 3 \
  >   -accumulation 1 -stage 4,2 -architecture mixed -compact-mlp 3 -compact-factor 2 \
  >   -copy-head -validation-f32 -score-suffix -sampled-stage 1,22 -sampled-stage 4,full \
  >   -sampling corrected -mtp-schedule-steps 9 -optimizer normuon12 -record-rates -bias \
  >   -fp8-head full -fp8-mlp full -fp8-lagged -fp8-qkv full -fp8-attention-output full \
  >   -fp8-updates 6 -seed 1337 >combined.log
  $ awk -F'[ =]' '
  >   /^(suffix|validation) / {printf "%s %d %.4f\n", $1,$3,$5}
  >   /^update step=9 / {print $6,$7}
  > ' combined.log >combined.out
  $ check_close 0.0005 combined.out <<'EOF'
  > suffix 0 3.4965
  > validation 0 3.4965
  > suffix 3 3.2565
  > validation 3 3.2565
  > suffix 6 3.0249
  > validation 6 3.0249
  > tokens 540
  > suffix 9 2.9285
  > validation 9 2.9285
  > EOF
  ok

Track the late projection average on both replicas. Replacing the donated
accumulator three times must leave the ordinary validation path intact.

  $ ./train.exe -tiny -copy-head -bias -devices 2 -steps 9 -gap 3 -context 18 \
  >   -batch 2 -score-suffix -tail-window 9 -validation-f32 -accumulation 2 >average.log
  $ awk -F'[ =]' '/^(validation|averaged|averaged_suffix) / {printf "%s %d %.4f\n", $1,$3,$5}' average.log
  validation 0 3.4965
  validation 3 3.3080
  validation 6 3.1487
  validation 9 3.0812
  averaged_suffix 9 3.0924
  averaged 9 3.0924

Keep ordinary windows for training and score the same validation prefix
at half stride. The second run carries the preceding row across both
replicas and batches. Suffix scores still use ordinary windows.

  $ compare () {
  >   ./train.exe -tiny -copy-head -validation-f32 -bias -accumulation 2 \
  >     -steps 6 -gap 3 -context 40 -validation 3 -score-overlap "$@" >overlap.log &&
  >   awk -F'[ =]' '/^(overlap|suffix|validation) / {printf "%s %d %.3f\n", $1,$3,$5}' overlap.log
  > }
  $ compare -devices 1 -batch 4
  overlap 0 3.481
  validation 0 3.489
  overlap 3 3.295
  validation 3 3.318
  overlap 6 3.208
  validation 6 3.230
  $ compare -devices 2 -batch 2 -score-suffix
  overlap 0 3.481
  suffix 0 3.375
  validation 0 3.489
  overlap 3 3.295
  suffix 3 3.221
  validation 3 3.318
  overlap 6 3.208
  suffix 6 3.139
  validation 6 3.230

The same synthetic rows can train a sparse table across two accumulated
microbatches. Prefetch can also queue the next lookup. Both modes see
the same updated rows.

  $ train 1 4 -ngram-rows 256 -validation-f32 -prefetch
  0 3.4657
  5 3.1587
  10 3.0098

  $ train 1 4 -ngram-rows 256 -validation-f32 -prefetch -ngram-prefetch
  0 3.4657
  5 3.1587
  10 3.0098

A seven-coordinate table feeds a sixteen-wide decoder. The lookup
prefetch and both accumulated microbatches use the smaller shape.

  $ train 1 4 -ngram-rows 256 -ngram-width 7 -validation-f32 -prefetch -ngram-prefetch
  0 3.4657
  5 3.1609
  10 3.0105
  $ grep '^ngram_projection=' training.log
  ngram_projection=7x16

Keeping the same table in host memory preserves the projected embeddings.
Train with prefetched lookups and flush the pending writes before validation.

  $ train 1 4 -ngram-rows 256 -ngram-width 7 -validation-f32 -prefetch -ngram-prefetch -ngram-host
  0 3.4657
  5 3.1609
  10 3.0105
  $ grep '^ngram_host=' training.log
  ngram_host=true

Score three validation batches at every check. Each pass starts at the
first window and queues one lookup ahead. The table on the host and
the table on the device see the same labels after each update, including
when training also prefetches rows.

  $ train 1 4 -ngram-rows 256 -ngram-width 7 -validation-f32 -validation 3
  0 3.4657
  5 3.1612
  10 3.0108

  $ train 1 4 -ngram-rows 256 -ngram-width 7 -validation-f32 -validation 3 -ngram-host -prefetch -ngram-prefetch
  0 3.4657
  5 3.1612
  10 3.0108
