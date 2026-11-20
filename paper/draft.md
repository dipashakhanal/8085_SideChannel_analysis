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