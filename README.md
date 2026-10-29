# 8085 Side-Channel Analysis (SCA) Framework

A modular Python framework simulating an Intel 8085 microprocessor to research Correlation Power Analysis (CPA) attacks and hardware countermeasures.

## 📂 Repository Structure
- `simulator/` : T-state granular 8085 CPU model, machine cycles, and instruction leakage modeling.
- `attacks/`   : CPA attack engines utilizing Pearson correlation coefficients.
- `countermeasures/` : Hardware defense mechanisms (masking, shuffling).
- `8085_SCA_Analysis.ipynb` : Interactive master walkthrough notebook.

## 🚀 How to Run
1. Clone the repository:
   ```bash
   git clone [https://github.com/dipashakhanal/8085_SideChannel_analysis.git](https://github.com/dipashakhanal/8085_SideChannel_analysis.git)