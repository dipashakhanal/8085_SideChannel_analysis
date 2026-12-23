# Why is the masked CNN better with 20k profiling traces than with 50k?

**Answer:** the gap comes from which epoch is kept, not from too little training.
Validation loss stays at about chance level (ln 256 = 5.545) and does not track
key rank. At 50k the epoch with the lowest validation loss (7 to 15) is past the
epochs where the attack is strongest (3 to 4).

Script: `CNN/patience_check.py`. All numbers are CNN guessing entropy (GE) at
5,000 attack traces over 50 keys, mean over 5 seeds.

## More patience does not help

| Masking, epoch kept by validation loss | 20k | 50k |
|---|---|---|
| `old_rule/budget_seeds.json` (patience 15) | 0.36 | 2.95 |
| Rerun, patience 15 | 0.44 | 2.92 |
| Rerun, patience 30, 60, 100 or none (150 epochs) | 0.44 | 2.92 |

In all 10 runs validation loss never improved after the epoch that patience 15
had already kept. Longer training does not recover the best early result: the
last weights (epoch 150) give 4.54 at 20k and 2.02 at 50k.

## Choosing the epoch on separate keys removes the gap

Epochs 1 to 30 are scored on 20 other keys with 2,000 traces each, and the
attack is reported at the best-scoring epoch.

| Seed | 0 | 1 | 2 | 3 | 4 | Mean |
|---|---|---|---|---|---|---|
| Masking 20k, GE | 0.28 | 0.20 | 0.26 | 0.62 | 0.02 | 0.28 |
| Masking 50k, GE | 0.10 | 0.00 | 0.04 | 0.90 | 0.02 | 0.21 |
| Masking 50k, epoch kept | 4 | 4 | 4 | 4 | 3 | |
| Masking 50k, N90 | 5,000 | 2,000 | 3,000 | not reached | 3,000 | |
| Jitter + masking 50k, GE | 1.78 | 1.88 | 2.56 | 2.08 | 3.78 | 2.42 |

At 20k the kept epochs are 8 to 13 and N90 is reached in 1 of 5 seeds (5,000).
Jitter + masking at 50k never reaches N90; with validation loss its mean GE in
`old_rule/budget_seeds.json` is 7.82.

## Adopted in the main experiments

`experiments.py` now chooses the epoch this way for every network, scenario,
profiling budget and portability setting. It trains for at least 30 epochs and
stops after 15 without a better score, at most 150. `results.json` and
`budget_seeds.json` hold the new numbers, `old_rule/` the earlier ones. For the
masked CNN the main run gives the same values as the table above.

## Limits

- The held-out rule was tried after the per-epoch curves on the attack keys had
  been seen. Its keys and traces are separate from the reported ones.
- It uses 40,000 extra labelled traces from the profiling device.
- Early-stopped numbers depend on rounding. With 4 TensorFlow threads instead of
  1, seed 0 at 20k keeps epoch 3 and gives GE 27.4 instead of 0.66.
- Jitter + masking with patience 15 reran as 9.98, 3.32, 8.72, 8.78, 59.48,
  against 5.82, 1.60, 8.04, 12.74, 10.88 in `old_rule/budget_seeds.json`.
- The selection traces are not counted in the profiling budget. At budgets of
  1k to 20k they outnumber the training traces, so the budget sweep shows how much
  training data is needed once the epoch can be chosen well, not the total cost.

## Confirmation on fresh data

Plan fixed in `confirmation_protocol.md` before the run; numbers in
`confirmation.json`. Seeds 5 to 14, 50 new attack keys, 1 thread. All three
points of the plan hold.

| CNN, 10 seeds, GE median (range) | Old rule | New rule | N90 reached, old / new |
|---|---|---|---|
| Masking 20k | 0.64 (0.02 to 91.52) | 0.26 (0.02 to 0.66) | 2 / 3 of 10 |
| Masking 50k | 2.48 (1.58 to 3.74) | 0.04 (0.00 to 0.18) | 0 / 9 of 10 |
| Jitter + masking 50k | 7.74 (4.06 to 9.32) | 4.24 (1.94 to 7.40) | 0 / 0 of 10 |

With 4 threads (seeds 5 to 7) masking 50k gives a median of 0.06 under the new
rule and 1.16 under the old one, with N90 reached in 3 and 0 of 3 seeds.

Not in the plan, computed afterwards: second-order CPA on the same new attack set
reaches N90 at 500 traces for masking, and GE 5.68 for jitter + masking. The new
rule's CNN is below that in 8 of 10 seeds, a smaller margin than in the first
run.

Choosing the epoch with traces taken from the profiling budget is tested in
`in_budget_notes.md`.
