# Does the epoch rule hold when its traces are counted in the budget?

**Mostly, but not for two headline claims.** With 20 % of each budget set aside to
choose the epoch, five of the eight conditions fixed in `in_budget_protocol.md`
hold and three fail. Script: `CNN/in_budget_check.py`; numbers: `in_budget.json`.
All values are over 5 seeds; GE is at 5,000 attack traces.

| | Condition | Result | |
|---|---|---|---|
| 1 | Masking, CNN, 50k: N90 in at least 3 of 5 runs, median GE below 3.46 | N90 in 2 of 5 (5,000 each); GE 0.38 | **fails** |
| 2 | Masking, CNN: 50k no worse than 20k | GE 0.38 against 0.88 | holds |
| 3 | Masking: no network at or below CPA's 500 traces | best 5,000 | holds |
| 4 | Jitter, CNN: beats CPA in all runs from 5k | N90 200 to 300 at 5k | holds |
| 5 | Jitter, MLP: the same from 10k | N90 300 to 500 at 10k | holds |
| 6 | Jitter: CNN at 2k and MLP at 5k beat CPA in 4 of 5 runs | CNN 5 of 5; MLP 2 of 5, the rest tie at 5,000 | **fails** (MLP) |
| 7 | Unprotected: every run reaches N90 from 1k | one MLP run fails at 1k; all succeed from 2k | **fails** |
| 8 | Jitter + masking: CNN at 50k has a median GE below CPA's 7.56; no run reaches N90 | 7.10 (4.0 to 15.4); none | holds, barely |

## Median at the cells that matter

| | Old rule | Rule with 40k extra traces | Rule inside the budget |
|---|---|---|---|
| Masking, CNN, 20k, GE | 0.28 | 0.26 | 0.88 |
| Masking, CNN, 50k, GE (runs reaching N90) | 3.46 (0 of 5) | 0.04 (4 of 5) | 0.38 (2 of 5) |
| Jitter + masking, CNN, 50k, GE | 8.04 | 2.08 | 7.10 |
| Jitter + masking, MLP, 50k, GE | 114 | 22.6 | 23.1 |
| Jitter, CNN, 2k, N90 (runs) | not reached (0 of 5) | 2,000 (5 of 5) | 1,500 (5 of 5) |
| Jitter, CNN, 5k, N90 | 200 | 150 | 200 |
| Jitter, MLP, 5k, N90 (runs) | not reached (0 of 5) | 3,000 (5 of 5) | 5,000 (5 of 5) |
| Jitter, MLP, 10k, N90 (runs) | 1,500 (3 of 5) | 1,000 (5 of 5) | 500 (5 of 5) |

## What this means for the claims

- Safe either way: the CNN learns to combine the shares; second-order CPA wins
  under masking; more profiling data helps the masked CNN; under jitter the CNN
  beats CPA from 5k and the MLP from 10k; nothing reaches 90 % under both.
- Needs the extra traces: "the masked CNN reaches 90 % at 5,000 attack traces".
  Inside a 50k budget it does so in 2 of 5 runs.
- Needs the extra traces: "the CNN ends clearly ahead of CPA under jitter +
  masking". Inside a 50k budget the two are level: the CNN is lower in 3 of 5 runs.

## Limits

- Compared with the main sweep, this trains on 80 % of the budget instead of 90 %
  and chooses the epoch on fewer traces. The check does not separate the two.
- The 80 / 20 split was fixed in advance and not tuned.
- The attack keys are the main sweep's, not fresh ones.
