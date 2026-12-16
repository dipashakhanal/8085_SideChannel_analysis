# Classical vs Deep-Learning Side-Channel Attacks under Jitter and Masking: CPA, MLP and CNN on a T-State Granular Intel 8085 Simulator

## Abstract

Profiled deep-learning attacks are often reported to outperform Correlation Power Analysis (CPA), but on real hardware it is hard to tell why. I compare CPA with a profiled MLP and CNN on a T-state granular simulator of the Intel 8085, where the leakage is known exactly, under four scenarios: unprotected, jitter (random shifts of up to ±4 samples), first-order Boolean masking, and both combined. Besides guessing entropy and success rate over 50 keys, I measure the profiling traces the networks need, compute cost, portability to another noise level or device, and gradient saliency. Without countermeasures, all attacks reach 90 % success in 15–20 traces. Jitter separates them: CPA at the nominal sample needs 5,000 traces, CPA searching all samples converges to a wrong key, while the MLP and CNN need 70 and 50 traces, after 10,000 and 5,000 profiling traces respectively. Masking reverses the picture: second-order CPA needs 500 traces and no profiling, while the networks, with 50,000 profiling traces, stall at a guessing entropy of 2.5–11. With jitter and masking combined no attack reaches 90 % within 5,000 traces; the CNN gets furthest (GE 5.8). Trained networks transfer reasonably across noise levels (2–3× more traces) but fail on a second device with a different gain and offset, where CPA is unaffected. Deep learning replaces knowledge of *where* the leakage is, but not of *how* the masking combines shares, and it ties the attack to the profiled device.

---

## 1. Introduction

Side-channel attacks recover secret keys from physical effects such as power consumption. Correlation Power Analysis (CPA) [1, 2] predicts the leakage for each key guess with a model, usually the Hamming weight (HW) of an intermediate value, and picks the guess whose predictions correlate best with the traces. CPA assumes two things: the leakage model, and the point in time where the leakage occurs. Profiled deep-learning attacks [4, 5, 6] assume neither; given a copy of the device with known keys, a network learns the relation itself.

Countermeasures attack exactly these two assumptions. **Jitter** moves the leakage in time, so a fixed sample no longer contains it. **Masking** splits the secret value into random shares, so no single sample depends on it [3]. The question is how much of each assumption a network can replace, and at what cost.

A simulator makes this measurable. I use the Intel 8085: its clock-cycle (T-state) timing is fully documented and its 8-bit datapath keeps the key space at 256 guesses.

**Research question.** Under which countermeasures does a profiled MLP or CNN beat CPA, and what does it cost in profiling traces, compute, and portability?

**Contributions**

1. A T-state granular 8085 leakage simulator with four evaluation scenarios: unprotected, jitter, masking, jitter + masking.
2. A comparison of CPA (known position), blind CPA, MLP and CNN on guessing entropy and success rate, averaged over 50 keys.
3. Measurements of the costs CPA does not pay: profiling budget (1k–50k traces), training and attack time, and portability across noise levels and devices.
4. Gradient-saliency maps of the networks next to CPA's correlation profile.
5. A case study (ADC with a hidden carry) showing that CPA with a wrong model returns a wrong key with perfect correlation.

---

## 2. Background

**Leakage.** HW(*v*) is the number of 1 bits of *v*. The target intermediate is *r* = *p* ⊕ *k* for plaintext *p* and key *k*.

**CPA.** For each of the 256 key guesses, the attacker computes HW(*p* ⊕ *k*) for every trace and its Pearson correlation with a sample. The guess with the highest correlation wins.

**Second-order CPA.** Under masking, *r* is never handled directly: one sample leaks HW(*m*) and another HW(*r* ⊕ *m*) for a random mask *m*. Each sample alone is independent of *r*, but the product of the two centred samples is not. Second-order CPA correlates HW(*p* ⊕ *k*) with that product [3].

**Profiled attacks.** The attacker records traces with known random keys and trains a classifier to predict *r* from a trace. For a new device, the classifier's log-probabilities of the value of *r* implied by each key guess are summed over the attack traces.

**Metrics.** The *rank* of the true key is its position among the 256 guesses sorted by score (0 = recovered). *Guessing entropy* (GE) is the mean rank over keys, *success rate* (SR) the fraction of keys at rank 0, and **N90** the number of attack traces needed for SR ≥ 90 %.

**Saliency.** The gradient of the loss with respect to the input, |∂L/∂*x*|, shows which samples change the network's prediction most, i.e. where it "looks".

---

## 3. Method

### 3.1 Simulator

`TStateGranular8085SCA` appends one sample per T-state. The program is `MVI A, pt` (7 samples), `MVI B, key` (7 samples) and `XRA B` (4 samples), giving 18 samples per trace. Sample 16 (T3 of `XRA`) leaks 1.4 × (HW(*r*) + HD(*p*, *r*)); sample 17 (write-back) leaks 0.5 × HW(*r*). The `MVI A` cycles leak HW(*p*). Every sample gets Gaussian noise with σ = 1.

### 3.2 Scenarios

| Scenario | What changes in the trace |
|----------|---------------------------|
| Unprotected | noise only |
| Jitter | every trace is shifted by a random number of samples in [−4, +4]; gaps are filled with the mean |
| Masking | fresh mask *m* per trace: sample 16 leaks 1.4 · HW(*m*), sample 17 leaks 1.4 · HW(*r* ⊕ *m*); nothing else depends on *r* |
| Jitter + masking | both; the two shares move together |

For portability, a second device **B** leaks 0.8 · HW(*r*) at sample 16 (no HD term, lower gain) and adds a +1.0 offset to every sample.

### 3.3 Attacks

| Attack | Assumes | On masked traces |
|--------|---------|------------------|
| CPA | leakage model and its position (sample 16) | second-order on the pair (16, 17) |
| Blind CPA | leakage model only; keeps the best of all 18 samples | second-order; best of all 153 pairs |
| MLP | labelled profiling traces | same |
| CNN | labelled profiling traces | same |

For XRA, HW(*r*) + HD(*p*, *r*) = HW(*p* ⊕ *k*) + HW(*k*), and HW(*k*) is constant over the attack traces, so the CPA hypothesis HW(*p* ⊕ *k*) is exact.

### 3.4 Networks and training

| Model | Architecture | Input scaling |
|-------|--------------|---------------|
| MLP | Dense 64 → Dense 64 → Softmax 256 | per-sample mean / std |
| CNN | Conv1D(32, 3) → Conv1D(64, 3) → GlobalMaxPool → Dense 128 → Softmax 256 | one global mean / std |

The CNN's global max pooling makes it insensitive to where a feature occurs; the same CNN is used in every scenario. Training: Adam (lr 10⁻³), batch 256, up to 150 epochs, 10 % validation split, early stopping with patience 15. Labels are *r* = *p* ⊕ *k*; the mask is never given to the networks.

### 3.5 Evaluation protocol

- **Attack set:** 50 random keys, 5,000 traces each, identical for all four attacks. Ranks are recorded at 22 checkpoints from 1 to 5,000 traces (ties count half).
- **Profiling budget:** MLP and CNN trained on the first 1k, 2k, 5k, 10k, 20k and 50k of one profiling set. The 50k models give the main results.
- **Compute:** wall-clock training time, and the time to attack one key with 5,000 traces (on a CPU, no GPU).
- **Portability:** networks trained on one of {A σ = 0.5, A σ = 1, A σ = 2, B σ = 1} (unprotected) and attacked on all four.
- **Saliency:** mean |∂L/∂*x*| over 2,000 attack traces (40 per key), next to |ρ| between each sample and the correct-key hypothesis (for masking: the best pair containing that sample).

---

## 4. Results

**Table 1 – N90 (attack traces for 90 % success), 50 keys, σ = 1, networks profiled on 50k traces.**

| Scenario | CPA | Blind CPA | MLP | CNN |
|----------|-----|-----------|-----|-----|
| Unprotected | 15 | 150 | 20 | 15 |
| Jitter | 5,000 | not reached (GE 31 at 5,000) | 70 | 50 |
| Masking | 500 (2nd order) | 500 (2nd order) | not reached (GE 10.7, SR 24 %) | not reached (GE 2.5, SR 28 %) |
| Jitter + masking | not reached (GE 7.6, SR 30 %) | not reached (GE 121) | not reached (GE 109) | not reached (GE 5.8, SR 20 %) |

### 4.1 Unprotected

*`plots/ge_sr_scenarios.png`, column 1.* CPA, MLP and CNN behave almost identically: GE ≈ 0.6–0.8 and SR ≈ 70–80 % at 10 traces, SR ≥ 96 % at 20 traces. Blind CPA is slower (SR 62 % at 20 traces, N90 = 150) because it compares 18 samples per guess, so wrong guesses have more chances to correlate by accident.

> **Takeaway:** Without countermeasures, deep learning buys nothing. CPA with the right model and position is as good as the best network.

### 4.2 Jitter

*`plots/ge_sr_scenarios.png`, column 2.*

- **CPA at the nominal sample** sees the real leakage only in the ≈ 1/9 of traces that are not shifted. Its GE falls slowly (56 at 100 traces, 4 at 1,000) and N90 rises from 15 to 5,000 traces, more than 300× worse.
- **Blind CPA fails completely.** GE levels off at ≈ 31 and SR stays at 0 % even with 5,000 traces. It converges to the *wrong* key: guess 0x00, followed by guesses with a single 1 bit, beat the true key for every attacked key. The reason is that HW(*p* ⊕ 0x00) = HW(*p*), which is exactly what the `MVI A, pt` cycles leak. Jitter smears the single XRA peak (true-key |ρ| drops from ≈ 0.9 to ≈ 0.1), but the plaintext load leaks over three neighbouring samples and survives (|ρ| ≈ 0.25). The mean rank of 31 is roughly the number of low-weight guesses ranked above the true key.
- **MLP and CNN** reach 90 % in 70 and 50 traces. The CNN, which does not depend on position by design, is the better of the two (SR 64 % vs 48 % at 20 traces).

> **Takeaway:** Jitter is where profiling pays off: about 100× fewer traces than CPA. An attacker who searches for the leaking sample is worse than one who guesses, because the search finds the plaintext load instead.

### 4.3 Masking

*`plots/ge_sr_scenarios.png`, column 3.*

- **Masking works against first-order attacks.** First-order blind CPA ends at GE ≈ 124 after 5,000 traces, which is chance level (127.5).
- **Second-order CPA breaks it in 500 traces.** On the known pair (16, 17), GE is 7.6 at 100 traces and 0.6 at 300, and SR reaches 90 % at 500. Blind second-order CPA over all 153 pairs starts slower (GE 77 at 100 traces, 12.5 at 200) but also reaches 90 % at 500: once enough traces are in, the real pair stands out clearly from the other 152.
- **The networks stall.** With 50,000 profiling traces, the CNN's GE falls to ≈ 2.7 by 500 traces and then stays there (2.5 at 5,000, SR 28 %). The MLP levels off at GE ≈ 10–11 (SR 24 %). More attack traces do not help.

**Why the networks level off.** For a model that has learned the true leakage distribution, evidence keeps accumulating and the rank falls to 0. A GE that stops falling means the model's error is *systematic*: on average, some wrong keys get more log-likelihood than the true key. Here the model has only partly learned the second-order relation between the two shares. The validation loss barely drops below chance (≈ 5.50 vs ln 256 = 5.55), and early stopping ends training after 20–22 epochs. A related signal is that the CNN trained on 20k traces ended better (GE 0.6) than the one trained on 50k (GE 2.5), which points to training noise rather than a lack of data. **[CHECK]** Retrain the 50k models with more patience (e.g. 50 epochs) and several seeds to test whether the floor is a training artefact.

> **Takeaway:** Masking flips the result: when the attacker knows the masking scheme, second-order CPA needs 500 traces and no profiling, while the networks, given 50,000 profiling traces, do not converge. Learning a second-order combination is much harder than learning a shift.

### 4.4 Jitter + masking

*`plots/ge_sr_scenarios.png`, column 4.* No attack reaches 90 % within 5,000 traces.

- **CNN:** the only attack whose GE falls steadily from the start (50 at 100 traces, 15 at 500, 5.8 at 5,000; SR 20 %).
- **CPA on the nominal pair (16, 17):** the pair holds both shares only in the ≈ 1/9 of traces that are not shifted. GE is still ≈ 108 at 100 traces but falls fast later (43 at 1,000, 7.6 at 5,000; SR 30 %). At 5,000 traces it is level with the CNN and still improving.
- **Blind second-order CPA** (best of 153 pairs) and the **MLP** fail (GE ≈ 109–121, near chance). For blind CPA, 153 candidate pairs each carrying a diluted signal produce enough false peaks to hide the real one; the MLP has not learned anything usable (see §4.8).
- First-order CPA stays at chance (GE ≈ 131).

> **Takeaway:** Combined countermeasures defeat every attack within 5,000 traces. The position-agnostic CNN and position-aware second-order CPA degrade the least, and neither is clearly ahead.

### 4.5 Profiling budget: the hidden cost

*`plots/profiling_budget.png`.* N90 against the number of profiling traces. CPA appears as a horizontal line, because it needs none.

**Table 2 – N90 vs profiling traces** ("–" = 90 % not reached within 5,000 attack traces; where useful, GE at 5,000 traces in brackets).

| Scenario | Model | 1k | 2k | 5k | 10k | 20k | 50k | CPA |
|----------|-------|----|----|----|-----|-----|-----|-----|
| Unprotected | MLP | – | – | 50 | 20 | 20 | 20 | 15 |
| Unprotected | CNN | 700 | – | 20 | 20 | 20 | 15 | 15 |
| Jitter | MLP | – | – | – | 1,500 | 150 | 70 | 5,000 |
| Jitter | CNN | – | – | 150 | 100 | 70 | 50 | 5,000 |
| Masking | MLP | – (GE 124) | – (121) | – (115) | – (113) | – (98) | – (10.7) | 500 |
| Masking | CNN | – (GE 135) | – (134) | – (110) | – (105) | – (0.6) | – (2.5) | 500 |
| Jitter + masking | MLP | – (GE 128) | – (121) | – (123) | – (120) | – (117) | – (109) | – (7.6) |
| Jitter + masking | CNN | – (GE 129) | – (129) | – (124) | – (121) | – (109) | – (5.8) | – (7.6) |

- Below about 5,000 profiling traces the networks are unreliable even without countermeasures. With 1–2k traces, GE at 5,000 attack traces is still 1–9, where CPA reaches rank 0 in 15 traces with no profiling at all.
- Under jitter, the CNN needs half as many profiling traces as the MLP to start working (5k vs 10k) and stays ahead at every budget. Its built-in shift invariance replaces training data.
- Under masking, neither network reaches 90 % at any budget. Both are near chance up to 10k profiling traces; the CNN begins to work only from 20k (GE at 5,000 attack traces shown in brackets). Under jitter + masking, the CNN learns something only at 50k (GE 109 at 20k vs 5.8 at 50k), and the MLP never does.
- **[CHECK]** The results at 1k and 2k are not monotonic (the CNN works at 1k but not at 2k). Each point is a single training run, and early stopping on a small validation set is noisy. Repeat with 3–5 seeds and report the mean.

> **Takeaway:** Every countermeasure raises the profiling bill: about 5k traces unprotected, 5–10k under jitter, at least 20k under masking and 50k under both. CPA needs none.

### 4.6 Compute cost

**Table 3 – Time on a CPU** (attack = one key, 5,000 traces).

| Scenario | CPA attack | Blind CPA attack | MLP train / attack | CNN train / attack |
|----------|------------|------------------|--------------------|--------------------|
| Unprotected | 0.015 s | 0.020 s | 12 s / 0.19 s | 31 s / 0.12 s |
| Jitter | 0.022 s | 0.020 s | 15 s / 0.15 s | 37 s / 0.20 s |
| Masking | 0.035 s | 0.072 s | 12 s / 0.12 s | 30 s / 0.11 s |
| Jitter + masking | 0.020 s | 0.134 s | 17 s / 0.20 s | 33 s / 0.13 s |

CPA attacks immediately and is 3–10× faster per key; blind second-order CPA is the slowest classical attack because it tests 153 pairs. The networks add 12–37 s of training. On real hardware, the dominant cost is not this computation but *acquiring* the 50,000 profiling traces, which needs an identical device with a controllable key.

> **Takeaway:** CPA's setup cost is zero. The networks' training is cheap in simulation; their real cost is profiling access, not compute.

### 4.7 Portability

*`plots/portability.png`.* Unprotected traces; N90 for networks profiled on one setting (rows) and attacked on another (columns). CPA has no training step, so its column is simply N90 on each setting.

**Table 4 – N90 under transfer.**

| Profiled on ↓ / attacked → | A σ=0.5 | A σ=1 | A σ=2 | B σ=1 |
|---|---|---|---|---|
| MLP: A σ=0.5 | **10** | 20 | 150 | >5,000 |
| MLP: A σ=1 | 15 | **20** | 100 | 1,500 |
| MLP: A σ=2 | 30 | 30 | **70** | 2,000 |
| MLP: B σ=1 | 500 | 500 | 500 | **30** |
| CNN: A σ=0.5 | **10** | 20 | 100 | >5,000 |
| CNN: A σ=1 | 10 | **20** | 50 | >5,000 |
| CNN: A σ=2 | 30 | 30 | **50** | 5,000 |
| CNN: B σ=1 | 700 | 700 | 700 | **30** |
| CPA (no profiling) | 10 | 15 | 70 | 50 |

- **Noise transfers reasonably.** A model profiled at one noise level and attacking another needs 1–3× the traces of a matched model (e.g. MLP σ = 0.5 → σ = 2: 150 vs 70). Models profiled on *more* noise lose little on clean traces (30 vs 10–20) and are the most robust choice.
- **A different device breaks the networks.** Device B differs only by a +1.0 offset and a different gain and leakage function at T3. Networks profiled on A need 1,500 to more than 5,000 traces on B, against 30 for a matched model, a 50–170× penalty. In the other direction, B → A needs 500–700 instead of 10–20. The input scaling learned on one device does not fit the other, and the learned leakage function no longer matches.
- **CPA does not care.** Correlation is unaffected by offset and gain; CPA on B needs 50 traces, limited only by B's weaker leakage.

> **Takeaway:** A profiled model is tied to the device it was trained on. Noise changes cost 2–3×; a different chip costs up to two orders of magnitude. CPA ports for free.

### 4.8 Where each attack looks

*`plots/saliency_vs_cpa.png`.* For each scenario: CPA's |ρ| with the correct-key hypothesis per sample, and the mean |∂L/∂*x*| of the MLP and CNN (scaled to a maximum of 1).

- **Unprotected.** All three peak at T3 (sample 16), with the write-back sample 17 second for CPA and the CNN. Both networks also use **sample 12**, the `MVI B, key` data read, which CPA ignores. Sample 16 leaks HW(*r*) + HW(*k*); during profiling the key changes from trace to trace, so the networks read HW(*k*) from sample 12 to cancel that term. CPA does not need this, because HW(*k*) is constant during an attack. CPA's small bump at samples 4–6 is the `MVI A, pt` load: HW(*p*) correlates weakly with HW(*p* ⊕ *k*).
- **Jitter.** CPA's correlation is low everywhere (≤ 0.11) and spread over samples 12–17, where the shifted peak can land. The networks spread their attention over the same window, which is exactly what absorbing a shift requires; the CNN's is the smoothest.
- **Masking.** Second-order CPA finds the pair (16, 17) and nothing else. The CNN also concentrates on 16 and 17, showing it found the shares. The MLP uses 16 and 17 too, but also the plaintext (5) and key (12) load samples. Those carry information about *r* only in the profiling set, where the key varies; a plausible contributor to the MLP's GE floor. **[CHECK]** Test by retraining the MLP without samples 0–13.
- **Jitter + masking.** CPA's best-pair correlation is flat (≈ 0.06–0.09; the max over 17 pairs adds a positive bias). The MLP's saliency is flat: it has learned nothing, consistent with GE ≈ 109. The CNN still concentrates on samples 12–16, the window where the shifted shares appear.

> **Takeaway:** When a network works, its saliency agrees with CPA's leakage profile, plus a correction CPA does not need (the key load at sample 12). Flat saliency is a quick diagnostic for a network that has learned nothing.

### 4.9 Wrong model, wrong key: ADC with a hidden carry

ADC computes A + B + carry. With carry 0 it is identical to ADD, so I test only carry = 1, with an attacker who uses the ADD model.

| Secret | Recovered by CPA | Offset | ρ |
|--------|------------------|--------|---|
| 0x01 | 0x02 | +1 | 1.0000 |
| 0x5C | 0x5D | +1 | 1.0000 |
| 0x7F | 0x80 | +1 | 1.0000 |
| 0xFE | 0xFF | +1 | 1.0000 |
| 0xFF | 0x00 | +1 | 1.0000 |

*(Noise-free traces, 100 plaintexts, sample 16; `8085_SCA_Analysis.ipynb`.)* Since *p* + *k* + 1 = *p* + (*k* + 1), the guess *k* + 1 explains the leakage perfectly. CPA returns a wrong key with full confidence. A profiled attacker would learn the carry from its labelled traces. **[NOT YET TESTED]**

> **Takeaway:** A perfect correlation does not prove a correct key. CPA is only as good as its model.

---

## 5. Discussion and limitations

- **CPA's assumptions decide the outcome.** When the model and position are right (unprotected), CPA matches the networks for free. Jitter breaks the position assumption and CPA loses by two orders of magnitude; blind CPA, which tries to recover the position, is misled by the plaintext load. Masking breaks the first-order model, but an attacker who knows the scheme restores it with second-order CPA, which the networks fail to match.
- **The network floor under masking.** The GE plateaus (2.5–11) point to models that learned the share combination only partly. Longer training, several seeds, or an architecture designed for second-order leakage may remove them.
- **The simulation favours CPA's model.** The leakage is exactly HW-based, so the hypothesis is perfect. On real hardware it is approximate, which shifts the balance further toward profiling.
- **Classical attacks could do better under jitter.** Alignment by cross-correlation or summing neighbouring samples before CPA are standard preprocessing steps not tested here.
- **Profiling access is assumed.** The networks need an identical device with a controllable key; CPA does not.
- **Single runs.** Each network result is one training run; the profiling-budget curve in particular needs several seeds.
- **Simplified noise and masking.** Noise is Gaussian and independent per sample; masking is modelled at the leakage level, not as a masked circuit.

---

## 6. Conclusion

On an 8085 simulator with exactly known leakage, the answer to *when does deep learning beat CPA?* depends on which of CPA's assumptions a countermeasure breaks.

- **Nothing broken (unprotected):** all attacks need 15–20 traces. Deep learning buys nothing.
- **Position broken (jitter):** the networks need about 100× fewer traces than CPA (CNN 50, MLP 70, CPA 5,000), and CPA searching all samples converges to a wrong key.
- **Model broken (masking):** second-order CPA needs 500 traces; the networks, with 50,000 profiling traces, stall at GE 2.5–11.
- **Both broken:** no attack succeeds within 5,000 traces; the CNN and position-aware second-order CPA get furthest.

The networks' advantage has three costs that CPA does not pay: 5,000–50,000 profiling traces on a device the attacker controls, 3–10× more compute per attack plus 12–37 s of training, and a model tied to the profiled device (50–170× more traces on a second device). In short, deep learning replaces knowledge of *where* the leakage is, but not of *how* masked shares combine, and only on the device it was trained on.

**Future work:** classical alignment before CPA; several seeds per profiling budget and longer training under masking; portability with re-standardisation on the target device; profiled attack on ADC with carry 1; correlated noise; validation on a real 8085 or an FPGA.

---

## Appendix

- **Noise sweep (unprotected, older CNN without global pooling):** `CNN/attack_comparison.ipynb`, `figures/noise_sweep_traces.png`, `figures/success_rate_vs_budget.png`. **[CHECK]** Keep or drop; §4.7 now covers noise mismatch.

## References

[1] P. Kocher, J. Jaffe, B. Jun. *Differential Power Analysis.* CRYPTO 1999.
[2] E. Brier, C. Clavier, F. Olivier. *Correlation Power Analysis with a Leakage Model.* CHES 2004.
[3] E. Prouff, M. Rivain, R. Bévan. *Statistical Analysis of Second Order Differential Power Analysis.* IEEE Trans. Computers, 2009.
[4] H. Maghrebi, T. Portigliatti, E. Prouff. *Breaking Cryptographic Implementations Using Deep Learning Techniques.* SPACE 2016.
[5] E. Cagli, C. Dumas, E. Prouff. *Convolutional Neural Networks with Data Augmentation Against Jitter-Based Countermeasures.* CHES 2017.
[6] R. Benadjila, E. Prouff, R. Strullu, E. Cagli, C. Dumas. *Deep Learning for Side-Channel Analysis and Introduction to ASCAD Database.* J. Cryptographic Engineering, 2020.

**[CHECK]** Verify each reference against the publisher's page before submission.
