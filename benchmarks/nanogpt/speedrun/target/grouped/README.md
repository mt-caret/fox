# Reducing the cost of training a decoder to 3.28

Our 12-block Fox decoder reached **3.27128 nats per token in 0.204
B300-hours** with 2,048-token rows and 24 GiB of trainable bigram
and trigram tables. The timer includes initialization, compilation and
validation. It had seen 718,012,416 training labels at that check.
The preceding check was 3.30506. Each setting below uses one seed.
The 0.204 B300-hours cover the first 2,739 of 2,988 updates.

[Reproduce a run](replay.md) · [Commands](runs.csv) · [Every evaluation](curves.csv) · [First crossings](summary.csv)

## What the extra memory bought

We ran the same executable twice on the same B300 with the same model,
seed, optimizer and data. The only change was enabling the learned
tables. Both runs used 1,024-token rows.

| Measure | Without tables | With tables |
|---|---:|---:|
| Warm targets per second | 1,354,897 | 1,273,241 |
| Seconds to 3.50 | 659.4 | 553.5 |
| Seconds to 3.40 | 866.3 | 718.3 |
| Seconds to 3.35 | 1,033.9 | 832.5 |
| Seconds to 3.28 | Missed | 1,003.9 |
| Loss at 2,125 updates | 3.37246 | 3.26849 |
| Loss at 2,650 updates | 3.30472 | 3.20832 |
| Seconds for 2,650 updates | 1,162.2 | 1,273.9 |

The additional rows lowered warm throughput by 6.0%. To reach 3.40 we
needed 1,500 updates with the tables and 2,000 without. That saved
**17.1% of elapsed GPU time**. At 3.28 we can only report that the
control missed. We evaluated every 125 updates and at the scheduled end.

The [earlier 3,000-update recipe](../README.md) took 0.391 B300-hours
and 1,507,328,000 targets to reach 3.28. The 524,288-target run used 1,114,112,000
targets through the first crossing, saving 26.1% of the labels and
28.8% of elapsed GPU time. Those runs also used different momentum,
vocabulary groups and schedules on different machines.


## Runs on one B300

All runs start from seed 1337. The first row adds 24 GiB of trainable
tables to the second. All later runs keep the tables. The three 2,988-update
history variants also submit the next sparse lookup early.

| Experiment | Targets/update | Updates | Final loss | Warm targets/s | Update at ≤3.28 | Train GPU-h | Elapsed GPU-h |
|---|---:|---:|---:|---:|---:|---:|---:|
| With tables | 524,288 | 2,650 | 3.20832 | 1,273,241 | 2,125 | 0.2407 | 0.2788 |
| No tables | 524,288 | 2,650 | 3.30472 | 1,354,897 | — | — | — |
| Three microbatches | 393,216 | 2,650 | 3.24815 | 1,272,402 | 2,490 | 0.2171 | 0.2512 |
| Two microbatches | 262,144 | 3,975 | 3.24339 | 1,254,073 | 3,735 | 0.2203 | 0.2555 |
| Short-track sizes | Variable | 1,495 | 3.42412 | 1,150,210 | — | — | — |
| 1,024 history | 262,144 | 2,988 | 3.29354 | 1,270,718 | — | — | — |
| 2,048 history | 262,144 | 2,988 | 3.25028 | 1,170,056 | 2,739 | 0.1738 | 0.2041 |
| Paired pointer | 262,144 | 2,988 | 3.27538 | 1,245,881 | 2,988 | 0.1794 | 0.2110 |
| Fixed at 410M | 262,144 | 1,564 | 3.41833 | 1,241,820 | — | — | — |

The first crossing is the first measured validation at or below 3.28
nats per token. We kept training to the scheduled end. A dash means
the run never recorded such a score. Both GPU-hour columns stop at
the crossing. Training time includes compilation of the update.
Elapsed time includes startup and validation. Rates cover update 26
to the end, including later changes of precision and classifier size.

## How many targets per update?

We tried two smaller update sizes on the same B300. Each arm
trains on **1,042,022,400 next-token labels** and evaluates at the
same 16 positions after startup. It draws the same classifier samples,
changes precision at the same token count and uses the same table
capacity. Each update aggregates fewer targets with two microbatches,
so the dense and sparse optimizers run 50% more often.

| Training targets so far | Three microbatches | Two microbatches |
|---:|---:|---:|
| 65,273,856 | 4.14036 | 4.06998 |
| 391,643,136 | 3.55791 | 3.55788 |
| 913,833,984 | 3.28117 | 3.28247 |
| 979,107,840 | 3.25977 | 3.25744 |

The early advantage of two microbatches had disappeared by 392 million
targets. Both reached 3.28 at the same checkpoint. Three took 904.2 s
and two took 919.6 s. The 1.7% difference is small for one pair. The
previous evaluation in each arm missed by under 0.003 nats.

The three-microbatch run used 9.9% less elapsed time than the original
four-microbatch run to reach 3.28. Both schedules had 2,650 updates.
The four-microbatch run used more training targets, skipped different
shard tails and switched precision later in the token stream. Its loss
was still above 3.28 after 946.7 s.

## Matching the short-track training budget

We kept the Fox architecture and matched the number of training targets
at **every update** of [the 24.97-second submission](https://github.com/KellerJordan/modded-nanogpt/pull/461).
This gives the following schedule for a microbatch of 64 × 1,024.

| Updates | Microbatches | Targets per update |
|---|---:|---:|
| 1–416 | 2 | 131,072 |
| 417–883 | 4 | 262,144 |
| 884–1,439 | 6 | 393,216 |
| 1,440–1,475 | 5 | 327,680 |
| 1,476–1,495 | 2 | 131,072 |

The total comes to 409,993,216 predictions. The upstream run packs
documents differently and uses its own architecture, training
objective and validation procedure. Only the target counts are shared.

Fox scored **3.42412** after 373.3 training seconds and 472.3 elapsed
seconds. At the preceding check, it scored 3.43078. Matching the update
sizes alone leaves a gap of 0.146 nats to the submission’s mean of
3.27817 across 16 seeds.

For a fixed-size control, we trained on the same 409,993,216
labels in 1,564 updates of 262,144, using matching classifier draws.
The final loss was 3.41833 in 342.7 training seconds and 427.4
elapsed seconds. That is 0.00580 nats lower than the variable schedule.
The fixed schedule used 9.5% less elapsed time and 8.2% less training
time. Both increase the classifier size after 226,492,416 labels and
switch precision and untie the weights after 332,660,736 labels.
The microbatch shapes and optimizer step numbers differ. Both scored
eight times, including startup. Neither reached 3.28.

## How much history to give the decoder

In the 2,988-update comparison, each model trains on 783,286,272
targets. We evaluate every 65,273,856 targets. Each update has two
microbatches of 131,072 labels each. The first 1,652 updates sample
6,144 output classes per group and the rest sample 12,288. The
precision and weight sharing change after step 2,427.

* With 128 rows of 1,024, the Transformer and the copy head reset at
  the same row boundaries.
* With 64 rows of 2,048, the decoder can use earlier inputs in each
  longer row. The number of scores in the copy head doubles.
* Pairing keeps 128 rows of 1,024 and lets the copy head alone use the
  preceding row in each consecutive pair. It still respects causality
  and document boundaries.

The three models see the same labels and draw the same classifier
samples. Each model scores separate validation data with the context
limits it used in training. The comparison measures the combined
effect on learning and scoring.

At step 2,739 the longer history took 734.7 seconds and scored 3.27128.
The shorter history took 683.7 seconds and scored 3.31486. Adding the
history cost 7.5% at this checkpoint. The short run never reached 3.28
and finished at 3.29354.

The paired pointer scored 3.29627 after 696.6 seconds at the same
checkpoint. It reached 3.28 at step 2,988. Over the full schedule
the comparison looks like this.

| History | Loss at 783M targets | Seconds for 2,988 updates |
|---|---:|---:|
| All 1,024 | 3.29354 | 745.8 |
| Pointer only at 2,048 | 3.27538 | 759.7 |
| All 2,048 | 3.25028 | 801.5 |

Extending only the pointer recovered 42% of the 0.04326-nat difference
between the short and long runs. It cost 13.9 extra seconds versus
55.7 for the longer context throughout the decoder. The first
successful check with 2,048-token rows came 25.0 seconds before the
one with the longer pointer. The two intervals between the last miss
and first hit overlap, so either model could have crossed first.
Using 2,048-token rows cut elapsed time to the first qualifying
check by 18.7% compared with the three-microbatch run. That
comparison also changes both the schedule and the lookup pipeline.

## What the table learns

A short context often predicts the next token. At each input position we
look up the current token together with its predecessor and also with its
two predecessors. Each of these normalized contexts selects a row and
a sign vector. The signed features enter the residual stream at six
locations. The lookup resets at each row and can span a document
boundary inside a row. The copy head uses only earlier tokens from the
current document within its window. Evaluation never updates the tables.

Each order gets 8,388,608 rows of width 768 in the initial comparison.
The two tables add 12,884,901,888 Bfloat16 components, **24 GiB**, plus
128 MiB of optimizer state, padding, sign vectors and compact batches.
The ordinary parameter count printed for the decoder excludes this
extra capacity. The decoder has twelve blocks and width 768.

The CPU groups repeated addresses before the GPU reads the active rows.
The backward pass accumulates gradients into this compact set. The
optimizer uses a second moment and a timestamp for each active row, then
writes the new values into the donated table. Reusing token sequences
in a batch reduces the number of unique addresses to update.

## Training and scoring

Each update in the initial comparison accumulates four microbatches
of 128 rows of length 1,024. We prefetch the next host batch while the
GPU computes the gradient. Early lookup also queues the next read of
sparse weights as soon as the current sparse update is written. An
update fits inside one training shard, so changing the accumulation
count can change which trailing tokens get skipped.

Each group of 16,384 targets shares a set of classifier outputs. It includes
all labels seen in that group, a copy gate and sampled negatives. An
inclusion-probability correction estimates the softmax denominator.
The logarithm of that estimate can still be biased. Use **validation**
loss for comparisons. It uses all 50,304 outputs including the copy
gate on the same first 10,485,760 held-out labels, in nonoverlapping
rows. Validation uses Bfloat16 inputs to the model's matrix products
and computes the loss in Float32. Every evaluation uses the current
weights with no suffix predictor or shifted scoring. Training reads
separate shards. As in other web corpora, some passages recur across
shards.

The 2,650-update schedule uses 6,144 candidates per group through
update 1,466 and 12,288 from 1,467. It shares embedding and output
weights and uses FP8 for selected products through update 2,152. The
contraction after squared ReLU stays in Bfloat16 throughout. At 2,153
the weights separate and all those FP8 products switch to Bfloat16.
The first crossing with memory occurred before this final transition.

The speedrun [short-track implementation](https://github.com/KellerJordan/modded-nanogpt/tree/6a5a4e7d9dc7f7ebe410bd80618e86e4e6ccd3dc/track_1_short)
inspired the signed lookups and grouped classifier. It uses a smaller
backbone, larger distributed tables, different packing, a different
scoring protocol and a shorter timing window. Its eight-device
timing cannot establish a framework speed ratio.
