# Confirmation run: fixed before it was started

**Rule under test.** Train for 30 epochs. After each epoch, score the model on 20
selection keys (`selection_sets`, generator seed 777) with 2,000 traces each:
mean key rank, ties broken by mean negative log-likelihood of the true class.
Keep the best-scoring epoch.

**Old rule, on the same models.** Lowest validation loss, patience 15.

**Models.** CNN, unchanged architecture and training settings. Training seeds 5
to 14 (0 to 4 were used before). Masking at 20k and 50k; jitter + masking at 50k.

**Attack set.** 50 keys drawn with seed 2027 from the keys used neither as
earlier attack keys nor as selection keys; 5,000 traces each, trace seed 2027.

**Threads.** 1 TensorFlow and OpenMP thread. Seeds 5 to 7, masking, are also run
with 4 threads and reported separately.

**Measures.** GE at 5,000 attack traces (median, mean, range) and the number of
seeds that reach N90.

**The result counts as confirmed if, under the new rule:**
1. masking 50k has a median GE no higher than masking 20k;
2. masking 50k reaches N90 in more than half of the seeds;
3. masking 50k and jitter + masking 50k each have a lower median GE than under
   the old rule.

Each point is reported whether it holds or not. No setting is changed after the
start.
