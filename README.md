# 8085 Side-Channel Analysis (SCA) Framework

A modular Python framework simulating an Intel 8085 microprocessor to compare Correlation Power Analysis (CPA) with profiled deep-learning attacks (MLP, CNN).

## Repository Structure
- `simulator/cpu_8085.py` : T-state granular 8085 CPU model; each instruction appends HW/HD-based leakage samples to a trace.
- `attacks/cpa_engine.py` : CPA at a single sample (Pearson correlation over 256 key guesses).
- `attacks/dl_common.py`  : Trace-set generation for `XRA B`, key-rank curves for CPA (known sample and blind) and for MLP/CNN outputs.
- `plots.py` : Generates Fig. 1, the simulated traces (`python plots.py`).
- `8085_SCA_Analysis.ipynb` : CPA on every ALU instruction, ADC with a hidden carry, Fig. 1, and the check that links CPA to the DL comparison.
- `CNN/experiments.py` : The main experiments: CPA, blind CPA, MLP and CNN under four scenarios (unprotected, jitter, masking, jitter + masking); GE/SR curves, profiling budget, compute cost, portability and saliency. Plots go to `plots/`, numbers to `CNN/results/results.json`.
- `CNN/attack_comparison.ipynb` : CPA vs blind CPA vs MLP vs CNN across noise levels and with desynchronized traces.
- `paper/draft.md` : Paper draft.

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/dipashakhanal/8085_SideChannel_analysis.git
   ```
2. Install dependencies: `pip install numpy matplotlib tensorflow`
3. Run `python CNN/experiments.py` from the repository root (about 20–30 min on a CPU; `--quick` for a 1-minute smoke test, `--plot` to redraw the plots from saved results). Then `python CNN/experiments.py --seeds 5` repeats the profiling-budget sweep with 4 more training seeds (about 4–5 h on a CPU; results in `CNN/results/budget_seeds.json`, error bars in `plots/profiling_budget.png`).
4. `8085_SCA_Analysis.ipynb` (repository root) has the per-instruction CPA check and the ADC carry case.
