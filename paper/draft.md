# Classical vs Deep-Learning Side-Channel Attacks under Jitter and Masking: CPA, MLP and CNN on a T-State Granular Intel 8085 Simulator

## Abstract

Profiled deep-learning attacks are often reported to outperform Correlation Power Analysis (CPA), but on real hardware it is hard to tell why. I compare CPA with a profiled MLP and CNN on a T-state granular simulator of the Intel 8085, where the leakage is known exactly, under four scenarios: unprotected, jitter (random shifts of up to ±4 samples), first-order Boolean masking, and both combined. Besides guessing entropy and success rate over 50 keys, I measure the profiling traces the networks need, compute cost, portability to another noise level or device, and gradient saliency. Without countermeasures, all attacks reach 90 % success in 15–20 traces. Jitter separates them: CPA at the nominal sample needs 5,000 traces, CPA searching all samples converges to a wrong key, while the MLP and CNN need 70 and 50 traces; across five training seeds the CNN beats CPA from 5,000 profiling traces in every run, the MLP from 10,000–20,000. Masking reverses the picture: second-order CPA needs 500 traces and no profiling, while the networks, with 50,000 profiling traces, stall at a guessing entropy of 2.5–11. With jitter and masking combined no attack reaches 90 % within 5,000 traces; the CNN gets furthest (GE 5.8). Trained networks transfer reasonably across noise levels (2–3× more traces) but fail on a second device with a different gain and offset, where CPA is unaffected. Deep learning replaces knowledge of *where* the leakage is, but not of *how* the masking combines shares, and it ties the attack to the profiled device.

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

**Why the networks level off.** For a model that has learned the true leakage distribution, evidence keeps accumulating and the rank falls to 0. A GE that stops falling means the model's error is *systematic*: on average, some wrong keys get more log-likelihood than the true key. Here the model has only partly learned the second-order relation between the two shares. The validation loss barely drops below chance (≈ 5.50 vs ln 256 = 5.55), and early stopping ends training after 20–22 epochs. A related signal is that the CNN trained on 20k traces ended better (GE 0.6) than the one trained on 50k (GE 2.5), and this holds in all 5 training seeds (§4.5), so it points to how the large model is trained rather than to a lack of data. **[CHECK]** Retrain the 50k models with more patience (e.g. 50 epochs) to test whether the floor is a training artefact.

> **Takeaway:** Masking flips the result: when the attacker knows the masking scheme, second-order CPA needs 500 traces and no profiling, while the networks, given 50,000 profiling traces, do not converge. Learning a second-order combination is much harder than learning a shift.

### 4.4 Jitter + masking

*`plots/ge_sr_scenarios.png`, column 4.* No attack reaches 90 % within 5,000 traces.

- **CNN:** the only attack whose GE falls steadily from the start (50 at 100 traces, 15 at 500, 5.8 at 5,000; SR 20 %).
- **CPA on the nominal pair (16, 17):** the pair holds both shares only in the ≈ 1/9 of traces that are not shifted. GE is still ≈ 108 at 100 traces but falls fast later (43 at 1,000, 7.6 at 5,000; SR 30 %). At 5,000 traces it is level with the CNN and still improving.
- **Blind second-order CPA** (best of 153 pairs) and the **MLP** fail (GE ≈ 109–121, near chance). For blind CPA, 153 candidate pairs each carrying a diluted signal produce enough false peaks to hide the real one; the MLP has not learned anything usable (see §4.8).
- First-order CPA stays at chance (GE ≈ 131).

> **Takeaway:** Combined countermeasures defeat every attack within 5,000 traces. The position-agnostic CNN and position-aware second-order CPA degrade the least, and neither is clearly ahead.

### 4.5 Profiling budget: the hidden cost

*`plots/profiling_budget.png`.* Top row: N90 against the number of profiling traces; bottom row: GE at 5,000 attack traces. Each point is the median of **5 training runs** (seeds 0–4: new network initialisation *and* new profiling set; same 50 attack keys), with min–max bars; "k/5" marks budgets where only some runs reached 90 %. CPA appears as a horizontal line, because it needs none. Raw numbers: `CNN/results/budget_seeds.json`.

**Table 2 – N90 vs profiling traces, median over 5 seeds [min–max]** ("–" = 90 % not reached within 5,000 attack traces in most runs; k/5 = runs that reached it; GE at 5,000 attack traces, median, in brackets where useful).

| Scenario | Model | 1k | 2k | 5k | 10k | 20k | 50k | CPA |
|----------|-------|----|----|----|-----|-----|-----|-----|
| Unprotected | MLP | – (GE 24) | – (1/5; GE 6.5) | 50 [50–70] | 20 [20–30] | 20 [20–30] | 20 [15–20] | 15 |
| Unprotected | CNN | – (1/5; GE 12) | – (2/5; GE 5.6) | 30 [20–30] | 20 [20–30] | 15 [15–20] | 15 [15–15] | 15 |
| Jitter | MLP | – (GE 109) | – (105) | – (78) | 1,500 (3/5) [700–>5k] | 150 [100–150] | 50 [50–70] | 5,000 |
| Jitter | CNN | – (GE 53) | – (26) | 200 [150–300] | 70 [70–150] | 50 [50–70] | 50 [30–50] | 5,000 |
| Masking | MLP | – (GE 128) | – (130) | – (123) | – (118) | – (113) | – (11.5 [10.7–13.1]) | 500 |
| Masking | CNN | – (GE 135) | – (134) | – (118) | – (106) | – (1/5; 0.3 [0.1–0.6]) | – (3.5 [1.6–3.7]) | 500 |
| Jitter + masking | MLP | – (GE 128) | – (124) | – (126) | – (125) | – (118) | – (114) | – (7.6) |
| Jitter + masking | CNN | – (GE 129) | – (131) | – (126) | – (129) | – (114) | – (8.0 [1.6–12.7]) | – (7.6) |

- **The seeds confirm the thresholds.** From 5k profiling traces on, every run of every network succeeds without countermeasures, and the spread is small (N90 within one checkpoint). Below 5k, results are a lottery: the CNN's N90 = 700 at 1k in the main run was one lucky run out of five.
- **Jitter.** The CNN beats CPA (5,000) at 5k profiling traces in **all 5 runs** (N90 150–300). The MLP needs 10k to beat CPA in 3 of 5 runs and 20k in all of them. The CNN's shift invariance cuts the data it needs to a half or a quarter of the MLP's, and it stays ahead at every budget.
- **Masking.** No network reaches 90 % at any budget in any run except one CNN run at 20k (N90 = 5,000). Both are near chance up to 10k. The CNN starts to work at 20k in all 5 runs (GE 0.1–0.6), the MLP only at 50k (GE 10.7–13.1).
- **A consistent anomaly.** In all 5 runs the masked CNN at 20k (GE 0.1–0.6) beats the masked CNN at 50k (GE 1.6–3.7). So the 50k plateau is *not* a single unlucky run. Early stopping ends both after about 20 epochs; a plausible cause is that the larger set needs more epochs or a lower learning rate before the share combination emerges. **[CHECK]** Retrain the 50k masked models with more patience (e.g. 50) to test this.
- **Jitter + masking.** The CNN learns something only at 50k, with a large spread (GE 1.6–12.7, median 8.0, against 7.6 for CPA): a tie. The MLP never does (GE ≥ 109 in every run).

> **Takeaway:** Every countermeasure raises the profiling bill: about 5k traces unprotected; under jitter 5k for the CNN and 10–20k for the MLP; at least 20k under masking and 50k under both. CPA needs none. These thresholds hold across 5 training seeds.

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
- **The network floor under masking.** The GE plateaus (2.5–11) point to models that learned the share combination only partly. Five training seeds reproduce them (CNN GE 1.6–3.7, MLP 10.7–13.1 at 50k), so they are not one unlucky run; longer training or an architecture designed for second-order leakage may remove them.
- **The simulation favours CPA's model.** The leakage is exactly HW-based, so the hypothesis is perfect. On real hardware it is approximate, which shifts the balance further toward profiling.
- **Classical attacks could do better under jitter.** Alignment by cross-correlation or summing neighbouring samples before CPA are standard preprocessing steps not tested here.
- **Profiling access is assumed.** The networks need an identical device with a controllable key; CPA does not.
- **Seeds.** The profiling-budget sweep is repeated over 5 training seeds; the scenario curves (§4.1–4.4) and the portability matrix still come from one training run each.
- **Simplified noise and masking.** Noise is Gaussian and independent per sample; masking is modelled at the leakage level, not as a masked circuit.

---

## 6. Conclusion

On an 8085 simulator with exactly known leakage, the answer to *when does deep learning beat CPA?* depends on which of CPA's assumptions a countermeasure breaks.

- **Nothing broken (unprotected):** all attacks need 15–20 traces. Deep learning buys nothing.
- **Position broken (jitter):** the networks need about 100× fewer traces than CPA (CNN 50, MLP 70, CPA 5,000), and CPA searching all samples converges to a wrong key.
- **Model broken (masking):** second-order CPA needs 500 traces; the networks, with 50,000 profiling traces, stall at GE 2.5–11.
- **Both broken:** no attack succeeds within 5,000 traces; the CNN and position-aware second-order CPA get furthest.

The networks' advantage has three costs that CPA does not pay: 5,000–50,000 profiling traces on a device the attacker controls (5k for the CNN and 10–20k for the MLP just to beat CPA under jitter, stable across 5 seeds), 3–10× more compute per attack plus 12–37 s of training, and a model tied to the profiled device (50–170× more traces on a second device). In short, deep learning replaces knowledge of *where* the leakage is, but not of *how* masked shares combine, and only on the device it was trained on.

**Future work:** classical alignment before CPA; longer training under masking (why 20k profiling traces beat 50k); portability with re-standardisation on the target device; profiled attack on ADC with carry 1; correlated noise; validation on a real 8085 or an FPGA.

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



Plot 1: ge_sr_scenarios.png (guessing entropy and success rate)

Layout: 2 rows × 4 columns, one column per scenario.

Top row, guessing entropy (GE): the true key's rank averaged over the 50 keys. 0 means every key was recovered, and about 128 is random guessing. The y-axis is logarithmic above 1 and linear below 1, so you can still see the last step down to 0.
Bottom row, success rate (SR): the fraction of the 50 keys at rank 0.
x-axis: number of attack traces, from 1 to 5,000, on a log scale.
Lines: blue = CPA at the known sample, orange = blind CPA, green = MLP, red = CNN. Each legend entry also shows that method's N90.

How to read it: a curve further left is a more efficient attack. A GE curve that flattens above 0 means the attack has stopped improving.

Column by column:

Unprotected. CPA, MLP and CNN overlap almost exactly and reach SR ≈ 1 by 20 traces. Blind CPA is the slowest: it checks 18 samples per key guess, so a wrong guess has 18 chances to look good by luck. That is why its SR stalls around 60–75 % between 15 and 100 traces before reaching 90 % at 150.
Jitter. This column shows the biggest gap.
CNN (red) and MLP (green) fall to 0 by 50 and 100 traces.
Blue CPA only works on the ~1 in 9 traces that weren't shifted, so it needs about 5,000.
Orange blind CPA flattens at GE ≈ 31 with SR = 0. It has locked onto a wrong key: 0x00, because HW(pt ⊕ 0x00) = HW(pt) is exactly what the plaintext load leaks.
Masking. The order reverses.
Both CPA curves (second-order here) drop steeply and reach SR 90 % at 500 traces. The blind version starts later because it has to pick the right pair out of 153, but it catches up.
The networks' GE drops at first, then flattens: CNN at about 2.5, MLP at about 10. Their SR never passes about 30 %. The flattening means their errors are systematic; more traces won't fix them.
Jitter + masking. Nothing reaches 90 %.
The red CNN improves steadily from the start, to GE 5.8 at 5,000 traces.
Blue CPA does nothing until about 300 traces, then improves quickly. At 5,000 traces it has a slightly higher SR than the CNN (30 % vs 20 %) but a worse GE (7.6 vs 5.8). Call it a tie that is still changing.
MLP and blind CPA stay at chance.

Watch out: SR counts keys at rank 0 at that exact number of traces. N90 is the first checkpoint where SR ≥ 90 %. Checkpoints are coarse (…300, 500, 700…), so read "N90 = 500" as "between 300 and 500".

One-line message: deep learning wins under jitter, loses under masking, and ties without countermeasures.

Plot 2: profiling_budget.png (the hidden cost)

Layout: one panel per scenario.

x-axis: profiling traces used to train the network (1k–50k, log scale).
y-axis: N90, the attack traces needed for 90 % success (log scale).
Lines: green MLP and red CNN, one point per training size.
Hollow circles on the grey line at 10⁴: 90 % was never reached within 5,000 traces.
Horizontal lines: CPA (blue dashed) and blind CPA (orange dotted). They are flat because CPA trains on nothing, so it costs the same at every budget.

How to read it: where a network's curve drops below the CPA line is the profiling budget at which the network starts beating CPA.

Panel by panel:

Unprotected. Both networks fail or are unreliable below 5k traces. From 5k on they sit near CPA's line (15–20). They beat blind CPA (150) once they have at least 5k traces, but never beat known-position CPA.
The CNN's 1k → 2k step in the main run (700, then not reached) was training noise: across 5 seeds, only 1 of 5 runs succeeds at 1k and 2 of 5 at 2k.
Jitter. The CNN drops below CPA's line (5,000) from 5k profiling traces; the MLP only from 10k. The CNN stays ahead at every budget (50 vs 70 at 50k). Blind CPA has no line because it never succeeds.
Masking. Every point is hollow: neither network reaches 90 % at any budget. The two CPA lines lie on top of each other at 500, which is why you see only one.
Jitter + masking. Everything is hollow, and there are no CPA lines because no attack succeeds.

Watch out: the hollow markers hide real progress. Under masking, the CNN's GE goes from about 105 at 10k to 0.6 at 20k. It is learning, just not enough for 90 %. That is why the draft's Table 2 shows GE in brackets. Each point is now the median of 5 training seeds with min–max bars, and the GE row shows this progress directly.

One-line message: every countermeasure raises the profiling bill (about 5k, then 5–10k, then over 20k, then 50k traces), while CPA's bill stays at zero.

Plot 3: portability.png (train on one setting, attack another)

Layout: two 4×4 heatmaps (MLP, CNN) and one CPA column. All use unprotected traces.

Rows: the setting the network was trained on. Columns: the setting it attacks.
Settings: device A at σ = 0.5, 1 and 2, and device B at σ = 1. Device B leaks only 0.8·HW(r) at T3 and adds a +1.0 offset to every sample.
Cell value: N90. The colour is on a log scale: green is good, purple is bad.
CPA column: CPA has no training step, so it simply attacks each setting.

How to read it: the diagonal (trained and attacked on the same setting) is the best case. Anything off the diagonal is the penalty for a mismatch.

What it shows:

Noise mismatch (top-left 3×3 block): mild. Moving across one row means attacking noisier or cleaner traces than the model saw. Training on clean traces (σ = 0.5) and attacking noisy ones (σ = 2) costs about 2–3× (MLP 150 vs 70 matched). Training on noisy traces (σ = 2) costs little on clean ones (30 vs 10–20), so it is the more robust choice.
Device mismatch (B column and B row): severe.
A → B: networks trained on device A need 1,500 to more than 5,000 traces on B. A network trained on B itself needs 30.
B → A: networks trained on B need 500–700 on every A setting, whatever its noise level. The failure comes from the device difference, not the noise.
CPA column: unaffected. Correlation ignores offset and gain. CPA on B (50) is only slower than on A (15) because B's leak is physically weaker.

Watch out: each network reuses the mean and standard deviation it learned on its own training set. Recomputing them on the target device's attack traces, which needs no key, would probably remove much of the device penalty. That's listed as future work in the draft. This test also covers only unprotected traces.

One-line message: a trained model belongs to its device. Different noise costs 2–3×, a different chip costs up to 100×, and CPA moves between chips for free.

Plot 4: saliency_vs_cpa.png (where each attack looks)

Layout: 4 rows (scenarios) × 3 columns.

Column 1, CPA: |correlation| between each sample and the correct-key prediction. For the masked rows it is the best |ρ| over all pairs that include that sample.
Columns 2–3, MLP and CNN saliency: the average |∂loss/∂input| per sample, a measure of how much each sample changes the network's prediction.
Markings: the pink band is the XRA instruction (14–17) and the dashed line is T3 (16).

How to read it: compare the shapes, not the heights.

The network columns are scaled so their tallest bar is 1, so you can't compare heights between rows.
The CPA column keeps its real values, so its y-axis changes from row to row (0.9 in the top row, 0.1 under jitter).

Row by row:

Unprotected. All three peak at sample 16, the real leak, and CPA and the CNN also use the write-back sample 17.
Both networks also light up at sample 12, the key load, which CPA ignores. Sample 16 leaks HW(r) + HW(key). During training the key changes from trace to trace, so the networks read HW(key) from sample 12 and subtract it. CPA attacks one fixed key, where HW(key) is a constant and drops out.
CPA's small bump at samples 4–6 is the plaintext load: HW(pt) is weakly related to HW(pt ⊕ key).
Jitter. CPA's correlation is low everywhere (at most 0.11) and smeared over 12–17, where the shifted peak can land. Both networks spread their attention over the same window, which is how they handle the shift. The CNN's spread is the smoothest.
Masking. CPA finds only samples 16 and 17, the two shares; the flat floor of about 0.03 elsewhere is the bias that comes from taking the best of 17 pairs.
The CNN also focuses on 16 and 17, so it did find the shares.
The MLP uses 16 and 17 but also 5 (plaintext load) and 12 (key load). Those samples only tell it something about r in the training data, where the key varies. That may explain why the MLP gets stuck ([CHECK] in the draft: retrain without samples 0–13).
Jitter + masking. CPA's column is flat noise; the peaks near samples 1–4 are just the best-of-17-pairs bias. The MLP is flat everywhere, which means it learned nothing (GE ≈ 109). The CNN still concentrates on 12–16, the window where the shifted shares appear, which fits it being the attack that gets furthest.

Watch out: gradient saliency is a rough local measure, not a proof of what the network uses. The gradients are also measured on the scaled inputs, and the MLP scales each sample separately, so treat its bars as a ranking rather than exact proportions.

One-line message: when a network works, it looks where CPA finds the leak, plus a correction CPA never needs. A flat saliency map is a quick sign that a network learned nothing.

How the four plots fit together in the talk
Plot 1: who wins in each scenario.
Plot 2: what the winning networks paid in profiling traces.
Plot 3: whether a trained network still works on another chip.
Plot 4: why the networks win or fail, and how they compare with CPA's view of the leakage.