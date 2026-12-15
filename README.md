# 8085 Side-Channel Analysis (SCA) Framework

A modular Python framework simulating an Intel 8085 microprocessor to research Correlation Power Analysis (CPA) attacks, hardware countermeasures, and profiled deep-learning attacks.

## Repository Structure
- `simulator/cpu_8085.py` : T-state granular 8085 CPU model; each instruction appends HW/HD-based leakage samples to a trace.
- `attacks/cpa_engine.py` : CPA at a single sample (Pearson correlation over 256 key guesses).
- `attacks/dl_common.py`  : Trace-set generation for `XRA B`, key-rank curves for CPA (known sample and blind) and for MLP/CNN outputs.
- `countermeasures/countersteps.py` : 1-of-N shuffling and first-order Boolean masking, with their matching attacks.
- `plots.py` : Generates paper figures 01–10 into `figures/` (`python plots.py`).
- `8085_SCA_Analysis.ipynb` : Main walkthrough: CPA on every ALU instruction, ADC carry mismatch, shuffling, masking, all figures.
- `CNN/attack_comparison.ipynb` : CPA vs blind CPA vs MLP vs CNN across noise levels and with desynchronized traces.
- `paper/draft.md` : Paper draft.

## How to Run
1. Clone the repository:
   ```bash
   git clone https://github.com/dipashakhanal/8085_SideChannel_analysis.git
   ```
2. Install dependencies: `pip install numpy matplotlib tensorflow`
3. Run `8085_SCA_Analysis.ipynb` from the repository root, then `CNN/attack_comparison.ipynb` from inside `CNN/`.
