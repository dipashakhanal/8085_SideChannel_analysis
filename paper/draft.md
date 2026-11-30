T-State Granular Power Analysis and Leakage Model Mismatch in 8-Bit Microprocessors: An 8085 Case Study
Abstract:
Side-Channel Analysis (SCA) attacks such as Correlation Power Analysis (CPA), exploit physical hardware properties,specifically power consumption variances in order to extract cryptographic keys from embedded systems. While modern security research frequently targets advanced 32-bit architectures, foundational 8-bit microprocessors offer transparent, glass-box environments for validating theoretical leakage models. This paper presents a modular, Python-based SCA research framework targeting the Intel 8085 architecture. By simulating fine-grained, T-state level machine cycles ($M_1$–$M_2$) and instruction execution states ($T_1$–$T_4$), we demonstrate successful end-to-end key recovery using Pearson correlation against simulated Hamming Weight and Hamming Distance power traces. Specifically, our CPA engine successfully extracts a target secret key (0x5C) during an ADD B instruction with a high correlation coefficient of $0.8843$ at the critical $T_3$ ALU state. Furthermore, we examine instruction-specific leakage phenomena, demonstrating how arithmetic operations like subtraction (SUB B) introduce model mismatches when paired with naive linear hypothesis models, underscoring the necessity of operation-aware leakage modeling.
1. Introduction
The security of embedded cryptographic implementations relies heavily on the premise that computational complexity protects algorithmic keys from direct inspection. However, Differential Power Analysis (DPA) and Correlation Power Analysis (CPA), introduced by Kocher et al., bypass mathematical complexity by observing physical side-channel leakages emitted by CMOS switching gates during execution.Understanding these physical vulnerabilities requires bridging high-level algorithmic logic with low-level hardware execution. While commercial silicon or FPGA setups provide empirical power traces, they often introduce complex noise floors and measurement artifacts that obscure fundamental theoretical principles. To isolate and study the precise relationship between instruction-level execution and power dissipation, this work introduces a customizable, T-state granular simulation framework for the classic Intel 8085 microprocessor.
The primary contributions of this paper include:
A Modular T-State Simulation Framework: A decoupled architecture separating CPU logic (/simulator), statistical attack engines (/attacks), and hardware defense mechanisms (/countermeasures).
Fine-Grained Leakage Modeling: Simulation of individual machine and clock cycles ($T_1$ through $T_4$), tracking internal register transitions and ALU register mixing via Hamming Weight and Hamming Distance formulations.
Empirical CPA Key Recovery: Successful end-to-end key extraction for arithmetic instructions (ADD B), achieving strong correlation scores ($0.8843$) at the critical $T_3$ execution state.
Analysis of Instruction-Specific Leakage & Model Mismatch: Investigation of how varying ALU behaviors (e.g., subtraction and two's complement mechanics) impact hypothesis accuracy, demonstrating the failure modes of naive linear models.


Technical Note: Hypothesis Model Mismatch and Transition-Based Leakage in Microprocessor CPA
The Phenomenon: In Correlation Power Analysis (CPA) targeting low-level microprocessors, applying a uniform, static leakage model (such as a linear addition guess) across diverse Arithmetic Logic Unit (ALU) instructions results in significant model mismatch. When evaluating operations like Two's Complement subtraction (SUB) or bitwise logic (ANA), naive models fail to identify the correct secret key, often collapsing onto false keys (e.g., recovering 0xA4 instead of the true key 0x5C).

Root Cause (State-Based vs. Transition-Based Leakage): CMOS power dissipation during execution is driven not merely by the static output state (Hamming Weight of the result), but heavily by the dynamic register-to-register transitions (Hamming Distance between the initial operand, such as the plaintext accumulator state, and the final ALU result). If the attacker's hypothesis function ignores underlying instruction semantics and transition dynamics, the statistical correlation peaks incorrectly.

Resolution and Implication: Accurate cryptanalysis requires operation-aware, transition-fidelitous hypothesis models. By explicitly modeling the hardware-level arithmetic and combining output Hamming Weights with input-to-output Hamming Distances matching the target instruction, correlation is correctly restored to the true secret key. This highlights that hardware security evaluations must account for instruction-specific leakage profiles to prevent false security assurances

**Why it worked**

Your leakage model for the accumulator update is `HW(new) + HD(old, new)`, where `old = pt` and `new = pt & k`. AND can only clear bits, never set them, so every `1` bit in `pt` ends up in one of two groups:

- **Kept** (key bit is 1): contributes to `HW(new) = HW(pt & k)`
- **Cleared** (key bit is 0): contributes to `HD(pt, new) = HW(pt & ~k)`

These two groups partition `pt`, so `HW(new) + HD = HW(pt)` for every key. With equal weights the key cancels exactly. Every guess produced the same hypothesis vector, so all 256 correlations tied and the strict `>` comparison left `0x00` as the winner.

Weighting HW twice as heavily as HD breaks the symmetry:

`2·HW(pt&k) + HW(pt&~k) = HW(pt) + HW(pt&k)`

`HW(pt)` is the same for every guess, and `HW(pt&k)` is the key-dependent part. For the correct key, the hypothesis matches the simulated leakage exactly, so the correlation is 1. For wrong keys, `HW(pt&k')` differs, so the correlation drops.

**Why ADD and SUB didn't have this problem**

In `pt + k`, carries propagate between bit positions, so the output bits are not a subset of the input bits. Bits can flip 0→1 as well as 1→0, and `HW(new)` and `HD(pt, new)` become different, non-complementary functions of `k`. No partition identity exists, so no cancellation occurs. (XOR is a third case: `HD(pt, pt^k) = HW(k)` is constant across traces, so only the HW term leaks.)

**Caveats for your paper**

- The 2:1 weighting is a property of your simulator, not of AND in general. Real devices have unequal, unknown weights, which is why they usually don't hit this exact cancellation.
- AND leaks only where `pt` has a 1 bit. If `pt_i = 0`, the output bit is 0 for either key bit, so each key bit is distinguishable in only about half the traces. This is why AND typically needs more traces than ADD.
- Your simulator has no noise, so correlation 1.0 is idealized.

**Note for your draft**

> *Leakage model for bitwise AND.* For `A ← A & B` with the leakage model `L = α·HW(A_new) + β·HD(A_old, A_new)`, the update is monotone (it can only clear bits), so `HD(A_old, A_new) = HW(A_old & ~B)` and `HW(A_new) + HD = HW(A_old)`. When α = β, the key-dependent terms cancel and the model is key-independent, so CPA cannot distinguish key hypotheses (all correlations are equal). For α ≠ β, `L = (α−β)·HW(A_old & B) + β·HW(A_old)`, which restores key dependence through `HW(A_old & B)`. Unlike ADD/SUB, where carry propagation makes HW and HD independent functions of the key, AND/OR-type operations leak through this subset structure, and each key bit is observable only when the corresponding plaintext bit is 1.

You didn't attach the new figures. With a fixed seed of 42, a full run of `plots.main()` should reproduce the same numbers, so I'm rerunning it here to check that before writing the comments.

The comments below are based on a full run of `plots.main()` with seed 42. That run reproduced the values I read from your uploaded Fig. 5 and 6 (for example, DCR peaking at about 0.86 at `0xFF`), so yours should match if you ran it the same way. If your figures show different numbers, send them and I'll correct the text. Fig. 7 is the only new figure, and I haven't seen your copy of it.

One correction to my earlier Fig. 5 text: ANA's mean rank at 100 traces is about 0.8, not 0.7.

**Fig. 1: T-state traces**
> Simulated 8085 power traces for six ALU instructions, each with 18 samples: 7 for `MVI B,key`, 7 for `MVI A,pt` and 4 for the ALU instruction. Grey lines are 20 noisy traces (σ = 3.0), the black line is the noiseless mean, and the dashed line marks the target sample T3 (index 16). The MVI phases are identical across instructions, since they leak only `HW(opcode)` and `HW(data)`. The instructions differ at T3, where the leakage `α·HW(result) + β·HD(old, result)` produces a pronounced peak, so T3 is the attack point.

**Fig. 2: Correlation vs key guess**
> CPA correlation at T3 for all 256 key guesses (N = 100, σ = 3.0). The true key `0x5C` has the highest correlation for all six instructions (ρ = 0.60 to 0.83). The margin over the runner-up differs: about 0.09 for XRA and ORA, 0.06 for ADD, and only 0.02 to 0.03 for ANA, SUB and MOV. For XRA and MOV the complement key `0xA3` shows a mirror-image negative peak (ρ ≈ −0.66 and −0.62), because `HW(pt ⊕ ~k) = 8 − HW(pt ⊕ k)`. This is why signed correlation is used. ANA has a high baseline: every wrong key scores at least 0.61. The leakage contains the key-independent term `HW(pt)`, so only `HW(pt & k)` separates the candidates.

**Fig. 3: Leakage localisation**
> Correlation of each of the 18 trace samples with the correct-key hypothesis (N = 500, σ = 3.0). Every instruction peaks at T3 (ρ ≈ 0.55 to 0.86, highest for ANA). Index 17 (write-back) shows a weaker correlation of about 0.15 to 0.2, except for MOV, which is near 0. ANA additionally correlates at the MVI A samples (up to about 0.45 at index 12), whereas the other instructions stay at or below about 0.12 there. ANA's hypothesis contains `HW(pt)`, which the `MVI A,pt` cycles leak directly.

**Fig. 4: Success rate**
> Fraction of 200 attacks that return the correct key against trace count, at σ = 1.0 (left) and σ = 6.0 (right). At σ = 1.0 all instructions reach at least 90% success within 12 to 35 traces (N90 = 12 for ADD; 20 for XRA, ORA and MOV; 35 for SUB and ANA). At σ = 6.0 the differences are larger. With 200 traces, success is about 96% for ADD, 83% for SUB, 70% to 73% for XRA, ORA and MOV, and 37% for ANA. ANA is the hardest instruction, consistent with a key bit being observable in an AND only where the plaintext bit is 1.

**Fig. 5: Guessing entropy**
> Mean rank of the true key among the 256 candidates (0 = recovered) against trace count (σ = 3.0, 100 trials per point, symlog y-axis). Rank falls for all instructions, from about 50 to 100 at 3 traces to about 0 at 200. ADD is the easiest (mean rank about 2.4 at 20 traces, 0 at 100). ANA is the hardest: about 26 at 20 traces and still about 0.8 at 100. The order of the other four changes with trace count (MOV is worse than XRA at 20 and 35 traces and better at 50), so I wouldn't rank them against each other. Even where success rate is below 100%, the true key is usually among the top few candidates.

**Fig. 6: Control experiment**
> Correlation of the ADD hypothesis with INR A, DCR A, CMA and RLC for all 256 guesses (secret `0x5C`, N = 100, σ = 3.0). These instructions don't read the key register, and the true key is not distinguished (ρ between −0.06 and 0.05 at `0x5C`). The curves are not flat, however. INR and DCR are special cases of addition, `A + 1` and `A − 1 ≡ A + 0xFF`, so the ADD hypothesis with those operands (red) reproduces their leakage: DCR peaks at ρ ≈ 0.86 at `0xFF`, and INR peaks at ρ ≈ 0.58 at `0x00`, next to its operand `0x01`. CMA and RLC reach 0.38 and 0.50, because small key guesses make the hypothesis resemble `HW(pt)`. High correlation at a wrong key shows that the hypothesis resembles the leakage function, not that key material leaks.

**Fig. 7: Recovered key vs secret key**
> Best-scoring key guess for 24 secret keys (N = 200, σ = 3.0). For ADD (positive control) the recovered key equals the secret in 20 of 24 cases, and in the other four it is off by one bit (e.g. `0x1F` → `0x0F`, `0x41` → `0x40`). For the controls, the recovered value doesn't follow the secret. DCR returns `0xFF` for all 24 secrets, INR returns values between `0x00` and `0x10`, RLC returns values between `0x05` and `0x22` (mostly near `0x11`), and CMA returns values between `0x6B` and `0xEB` that never equal the secret. The attack therefore recovers key material only when the instruction processes it.

Unmodeled carry-in as a silent key-offset attack. When ADC's carry-in is set to 1 but the attacker hypothesizes the ADD formula A + B (unaware of the carry), the CPA recovers the wrong key with perfect confidence (ρ = 1.0000), rather than failing with degraded correlation. This occurs because (pt + k_true + 1) ≡ (pt + (k_true+1)) for every plaintext, so the attacker's hypothesis at guess k_true + 1 matches the true leakage exactly. The practical implication is that an unmodeled, constant carry-in does not weaken the attack's signal — it silently shifts the recovered key by a fixed, deterministic offset, with no indication in the correlation score that anything is wrong. This makes carry-dependent instructions a subtle hazard for CPA: a successful-looking attack (high correlation) can still report an incorrect key.