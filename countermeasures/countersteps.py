"""1-of-N shuffling countermeasure and its matching attacks.

Kept separate from simulator/cpu_8085.py on purpose: the simulator models the
unprotected chip, and this module models a defence bolted on top of it. Nothing
here touches cpu_8085.py -- it only uses the public attributes any CPU object
already exposes (accumulator, register_b, trace_log) plus the shared ALU_OPS
table and Hamming helpers.
"""
from __future__ import annotations

import numpy as np

from simulator.cpu_8085 import ALU_OPS, hamming_distance, hamming_weight


def alu_shuffled(cpu, name: str, n_shuffle: int = 4, rng=None) -> int:
    """1-of-N shuffling countermeasure.
    Executes the real ALU op at one randomly chosen slot among n_shuffle total
    slots; every other slot runs the SAME instruction on random, unrelated
    operands (a dummy op), so all slots look structurally identical in the
    trace. Only the real slot's result updates architectural state
    (cpu.accumulator).

    n_shuffle=1 reduces exactly to the unshuffled baseline (cpu._alu(name)).

    Returns the real slot index (0-based) -- ground truth for validating the
    simulator; the attacker does not get to see this value.
    """
    if rng is None:
        rng = np.random.default_rng()
    opcode, func, alpha, beta, scale = ALU_OPS[name]
    real_slot = int(rng.integers(n_shuffle))
    old_acc = cpu.accumulator
    new_acc = func(old_acc, cpu.register_b) & 0xFF

    for slot in range(n_shuffle):
        if slot == real_slot:
            old, new = old_acc, new_acc
        else:
            fake_old = int(rng.integers(256))
            fake_b = int(rng.integers(256))
            new = func(fake_old, fake_b) & 0xFF
            old = fake_old
        cpu.trace_log.append(hamming_weight(opcode) * 0.9)
        cpu.trace_log.append(hamming_weight(opcode) * 1.1)
        cpu.trace_log.append((alpha * hamming_weight(new) + beta * hamming_distance(old, new)) * scale)
        cpu.trace_log.append(hamming_weight(new) * 0.5)

    cpu.accumulator = new_acc   # only the real result is architectural
    return real_slot


def gen_shuffled_traces(cpu_cls, secret_key: int, n_traces: int, n_shuffle: int,
                         noise: float, rng, op: str = "add"):
    """Build n_traces traces of MVI B,secret / MVI A,pt / <op shuffled over n_shuffle slots>.

    Returns (plaintexts, trace_matrix). Trace length is 14 + 4*n_shuffle.
    cpu_cls is the CPU class to instantiate (e.g. TStateGranular8085SCA), kept
    as a parameter here rather than imported, so this module has no dependency
    on which concrete CPU class the caller is using.
    """
    cpu = cpu_cls()
    pts = rng.integers(0, 256, n_traces)
    rows = []
    for pt in pts:
        cpu.reset()
        cpu.mvi_b(secret_key)
        cpu.mvi_a(int(pt))
        alu_shuffled(cpu, op, n_shuffle=n_shuffle, rng=rng)
        rows.append(cpu.get_trace() + rng.normal(0, noise, len(cpu.trace_log)))
    return pts, np.array(rows)


def slot_index(slot: int) -> int:
    """T3-equivalent sample index for a given slot in the shuffled trace layout."""
    return 14 + slot * 4 + 2


def run_cpa_attack_naive_slot(plaintexts, trace_matrix, operation_type: str = "add", slot: int = 0):
    """Naive attacker: always attacks the same fixed slot, ignoring that the real
    op is actually at a random one of n_shuffle slots."""
    from attacks.cpa_engine import run_cpa_attack
    return run_cpa_attack(plaintexts, trace_matrix, slot_index(slot), operation_type)


def run_cpa_attack_best_of_slots(plaintexts, trace_matrix, n_shuffle: int, operation_type: str = "add"):
    """Alignment-aware attacker: tries every slot independently, keeps whichever
    gives the strongest correlation. Defeats pure shuffling eventually -- just
    needs more traces -- so this is the realistic 'how much does this actually
    buy you' evaluation, not a strawman."""
    from attacks.cpa_engine import run_cpa_attack
    best_guess, best_corr = 0, -1.0
    for slot in range(n_shuffle):
        guess, corr = run_cpa_attack(plaintexts, trace_matrix, slot_index(slot), operation_type)
        if corr > best_corr:
            best_corr, best_guess = corr, guess
    return best_guess, best_corr


# Boolean masking countermeasure

def alu_masked(cpu, name: str, rng=None):
    """First-order Boolean masking countermeasure (simulated at the leakage-model
    level, not via a real masked arithmetic circuit)."""
    if rng is None:
        rng = np.random.default_rng()
    opcode, func, alpha, beta, scale = ALU_OPS[name]
    old = cpu.accumulator
    new = func(old, cpu.register_b) & 0xFF
    cpu.accumulator = new

    m = int(rng.integers(256))
    masked = new ^ m

    cpu.trace_log.append(hamming_weight(opcode) * 0.9)
    cpu.trace_log.append(hamming_weight(opcode) * 1.1)
    cpu.trace_log.append(hamming_weight(m) * scale)
    cpu.trace_log.append(hamming_weight(masked) * scale)
    return m, masked


def gen_masked_traces(cpu_cls, secret_key: int, n_traces: int, noise: float, rng, op: str = "add"):
    """Build n_traces traces of MVI B,secret / MVI A,pt / <op masked>."""
    cpu = cpu_cls()
    pts = rng.integers(0, 256, n_traces)
    rows = []
    for pt in pts:
        cpu.reset()
        cpu.mvi_b(secret_key)
        cpu.mvi_a(int(pt))
        alu_masked(cpu, op, rng=rng)
        rows.append(cpu.get_trace() + rng.normal(0, noise, len(cpu.trace_log)))
    return pts, np.array(rows)


MASK_IDX, MASKED_RESULT_IDX = 16, 17


def run_cpa_attack_second_order(plaintexts, trace_matrix, operation_type: str = "add",
                                 idx1: int = MASK_IDX, idx2: int = MASKED_RESULT_IDX):
    """Second-order CPA: combine two leakage samples via a centered product
    before correlating against a Hamming-weight hypothesis on the real
    (unmasked) ALU result."""
    _, func, alpha, _, _ = ALU_OPS[operation_type]
    L1 = np.asarray(trace_matrix)[:, idx1].astype(float)
    L2 = np.asarray(trace_matrix)[:, idx2].astype(float)
    combined = (L1 - L1.mean()) * (L2 - L2.mean())

    best_guess, best_abs_corr, best_signed = 0, -1.0, 0.0
    for k in range(256):
        hyp = np.array([alpha * hamming_weight(func(int(pt), k) & 0xFF) for pt in plaintexts], dtype=float)
        if np.std(hyp) == 0 or np.std(combined) == 0:
            continue
        corr = np.corrcoef(hyp, combined)[0, 1]
        if abs(corr) > best_abs_corr:
            best_abs_corr, best_guess, best_signed = abs(corr), k, corr
    return best_guess, best_signed