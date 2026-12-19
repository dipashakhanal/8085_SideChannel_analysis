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
| Masking | **500** (2nd order) | 500 (2nd order) | — (10.7) | — (2.5) |
| Jitter + masking | — (7.6) | — (120.6) | — (108.6) | — (5.8) |

- **Jitter:** the shift-invariant CNN beats CPA by about 100×. Blind CPA locks onto a wrong key.
- **Masking:** second-order CPA wins with no profiling; the networks stall.
- **Cost:** beating CPA under jitter takes 5k (CNN) to 20k (MLP) profiling traces. A trained network needs over 50× more traces on a second device; CPA needs no retraining.

## Repository layout

```
simulator/cpu_8085.py    T-state 8085 model: one HW/HD leakage sample per clock cycle
attacks/cpa_engine.py    single-sample CPA (per-instruction sanity check)
attacks/dl_common.py     scenario trace generation, CPA / second-order CPA and DL key ranks
CNN/experiments.py       all experiments: GE/SR, profiling budget, compute, portability, saliency
CNN/results/             saved numbers (results.json, budget_seeds.json)
plots.py                 simulated-trace figure
plots/                   all figures
8085_SCA_Analysis.ipynb  walkthrough: simulator, CPA checks, and every result plot explained
paper/                   short paper summary and the A2 poster
```

## Quick start

```bash
git clone https://github.com/dipashakhanal/8085_SideChannel_analysis.git
cd 8085_SideChannel_analysis
pip install -r requirements.txt

python CNN/experiments.py --plot     # redraw all figures from the saved results (seconds)
python CNN/experiments.py --quick    # 1-minute smoke test (writes *_quick files only)
python CNN/experiments.py            # full run, about 20 min on a CPU
python CNN/experiments.py --seeds 5  # repeat the profiling-budget sweep over 5 seeds (4–5 h)
python plots.py                      # simulated-trace figure
```

Run every command from the repository root. Then open `8085_SCA_Analysis.ipynb` for a guided tour of the results.
