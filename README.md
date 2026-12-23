# CPA vs. Profiled MLP and CNN Attacks on a T-State 8085 Power Simulator

A cycle-accurate (T-state) power simulator of the Intel 8085, used to compare
**Correlation Power Analysis (CPA)** with profiled **MLP** and **CNN** attacks
under two countermeasures, **jitter** and **first-order Boolean masking**.
The leakage model is known exactly, so any advantage of a network cannot come
from CPA using the wrong model.

![Traces needed for 90 % success](plots/summary_n90.png)

## Key results

Attack traces needed for 90 % success over 50 keys (`—` = not reached within 5,000; guessing entropy in brackets).

| Scenario | CPA | Blind CPA | MLP | CNN |
|---|---|---|---|---|
| Unprotected | 15 | 150 | 20 | 15 |
| Jitter (±4 samples) | 5,000 | — (30.8) | 70 | **50** |
| Masking | **500** (2nd order) | 500 (2nd order) | — (6.6) | 5,000 |
| Jitter + masking | — (7.6) | — (120.6) | — (20.2) | — (1.8) |

- **Jitter:** the shift-invariant CNN beats CPA by about 100×. Blind CPA locks onto a wrong key.
- **Masking:** second-order CPA wins with no profiling. The CNN learns to combine the two shares but needs about 10× more attack traces; the MLP stalls. The CNN reaches 90 % reliably only with the extra traces described below.
- **Both:** nothing reaches 90 %. The CNN gets closest (guessing entropy 1.8 against 7.6 for CPA), but it is level with CPA when the extra traces are counted in its budget.
- **Cost:** beating CPA under jitter in every run takes 5k (CNN) to 10k (MLP) training traces, plus 40k labelled traces to choose the epoch. A trained network needs over 50× more traces on a second device; CPA needs no retraining.

## How the training epoch is chosen

After every epoch each network is scored on 20 separate keys with 2,000 traces each, by key rank, and the best epoch is kept. These 40,000 traces come on top of the profiling budget. Earlier versions kept the epoch with the lowest validation loss, which does not follow key rank under masking and made the CNN look stuck. See [CNN/results/patience_notes.md](CNN/results/patience_notes.md).

As a check, the profiling sweep was repeated with 20 % of each budget set aside to choose the epoch, so nothing is extra. Medians over five seeds, 50k budget:

| CNN | 40k extra traces | Inside the budget | CPA |
|---|---|---|---|
| Masking | GE 0.04, 90 % reached in 4 of 5 runs | GE 0.38, in 2 of 5 runs | 500 traces |
| Jitter + masking | GE 2.1 | GE 7.1 | GE 7.6 |

The jitter results hold either way. See [CNN/results/in_budget_notes.md](CNN/results/in_budget_notes.md).

## Repository layout

```
simulator/cpu_8085.py    T-state 8085 model: one HW/HD leakage sample per clock cycle
attacks/cpa_engine.py    single-sample CPA (per-instruction sanity check)
attacks/dl_common.py     scenario trace generation, CPA / second-order CPA and DL key ranks
CNN/experiments.py       all experiments: GE/SR, profiling budget, compute, portability, saliency
CNN/patience_check.py    why validation loss picks the wrong epoch under masking
CNN/confirm_selection.py check of the epoch rule on fresh seeds and attack keys
CNN/in_budget_check.py   the same rule with its traces counted in the profiling budget
CNN/results/             saved numbers (results.json, budget_seeds.json); old_rule/ = before the epoch rule
plots.py                 simulated-trace figure
plots/                   all figures
8085_SCA_Analysis.ipynb  walkthrough: simulator, CPA checks, and every result plot explained
paper/paper.md           one-page paper summary
```

## Quick start

```bash
git clone https://github.com/dipashakhanal/8085_SideChannel_analysis.git
cd 8085_SideChannel_analysis
pip install -r requirements.txt

python CNN/experiments.py --plot     # redraw all figures from the saved results (seconds)
python CNN/experiments.py --quick    # 1-minute smoke test (writes *_quick files only)
python CNN/experiments.py            # full run, about 1 h on a CPU
python CNN/experiments.py --seeds 5 --jobs 4  # repeat the profiling-budget sweep over 5 seeds (about 1 h on 4 cores)
python plots.py                      # simulated-trace figure
```

Run every command from the repository root. Then open `8085_SCA_Analysis.ipynb` for a guided tour of the results.
