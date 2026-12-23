# Epoch choice inside the profiling budget: fixed before the run

**Question.** The adopted rule uses 40,000 labelled traces on top of each
profiling budget. Do the conclusions hold when the budget pays for them?

**Method.** A budget of n traces is split once: 80 % (random keys) train the
network, 20 % (20 fixed keys, n / 100 traces each) choose the epoch. Score, at
least 30 epochs, patience 15 and at most 150 epochs are unchanged. The 10 %
validation split is dropped because nothing uses it. The split is not tuned.

**Runs.** Every cell of the profiling sweep: 4 scenarios, MLP and CNN, 1k to 50k,
seeds 0 to 4, with the main sweep's training traces, attack keys and attack
traces. Selection keys and traces are new for each seed. One TensorFlow thread.
These attack keys have been used before, but nothing is chosen on them here.

**A conclusion holds if:**
1. masking, CNN, 50k: N90 is reached in at least 3 of 5 runs, and the median GE
   is below the old rule's 3.46;
2. masking, CNN: median GE at 50k is no higher than at 20k;
3. masking: no network run reaches N90 at or below second-order CPA's 500;
4. jitter, CNN: beats CPA (N90 below 5,000) in all 5 runs at 5k and above;
5. jitter, MLP: the same at 10k and above;
6. jitter, small budgets: CNN at 2k and MLP at 5k beat CPA in at least 4 of 5;
7. unprotected: every run reaches N90 from 1k;
8. jitter + masking: CNN at 50k has a median GE below CPA's 7.56, and no network
   run at any budget reaches N90.

Each point is reported whether it holds or not. Nothing is changed after the start.
