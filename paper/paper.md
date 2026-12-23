# CPA vs. Profiled MLP and CNN Attacks under Jitter and Masking: Performance and Cost on a T-State 8085 Power Simulator

**Question.** When does a profiled deep-learning attack beat Correlation Power Analysis (CPA), and what does that advantage cost?

**Setup.** A T-state simulator of the Intel 8085 emits one power sample per clock cycle for `MVI A, pt` / `MVI B, key` / `XRA B` (18 samples). The XRA result leaks at T3 (sample 16) as Hamming weight plus Hamming distance, with Gaussian noise (σ = 1), so CPA's leakage model is exactly right. Four attacks are compared: CPA at the known sample, blind CPA over all samples (second-order under masking), an MLP and a shift-invariant CNN, both profiled on 50,000 traces. The training epoch is chosen by key rank on 20 separate keys (40,000 further traces). There are four scenarios: unprotected, jitter (±4 samples), first-order Boolean masking, and both.

**Metrics.** Guessing entropy, success rate over 50 keys, and N90 (attack traces for 90 % success). Also measured: profiling budget (1k–50k traces, five seeds), compute time, portability, and gradient saliency.

**Results.**

| Scenario | CPA | MLP | CNN |
|---|---|---|---|
| Unprotected | 15 | 20 | 15 |
| Jitter | 5,000 | 70 | 50 |
| Masking | 500 | GE 6.6 | 5,000 |
| Both | GE 7.6 | GE 20.2 | GE 1.8 |

- **Jitter:** the networks win by about 100×. Blind CPA converges to the wrong key 0x00, because the plaintext load leaks HW(pt).
- **Masking:** second-order CPA wins without profiling. The CNN learns to combine the shares but needs 10× more attack traces; the MLP stalls. With the epoch-selection traces counted inside the 50,000, the CNN reaches 90 % in only 2 of 5 runs.
- **Both:** nothing reaches 90 %. The CNN gets closest, but is level with CPA when its selection traces are counted in the budget.
- **Cost:** beating CPA under jitter in every run takes 5k (CNN) to 10k (MLP) training traces, plus the 40,000 that choose the epoch. A second device costs the networks over 50× more traces; CPA needs no retraining.

**Conclusion.** Deep learning replaces knowledge of *where* the leakage is. A CNN can also learn *how* masked shares combine, but at a much higher cost than second-order CPA, which is told.
