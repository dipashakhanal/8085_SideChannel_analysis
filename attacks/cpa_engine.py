import numpy as np
from simulator.cpu_8085 import ALU_OPS, hamming_weight, hamming_distance

def run_cpa_attack(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    if operation_type not in ALU_OPS:
        raise ValueError(f"Unknown operation: {operation_type}")
    _, func, alpha, beta, _ = ALU_OPS[operation_type]

    col = np.asarray(trace_matrix)[:, target_sample_index].astype(float)
    best_guess, max_corr = 0, -1.0

    for k in range(256):
        hyp = np.array([
            alpha * hamming_weight(func(int(pt), k) & 0xFF)
            + beta * hamming_distance(int(pt), func(int(pt), k) & 0xFF)
            for pt in plaintexts
        ], dtype=float)

        if np.std(hyp) == 0 or np.std(col) == 0:
            continue
        corr = np.corrcoef(hyp, col)[0, 1]      # signed, no abs()
        if corr > max_corr:
            max_corr, best_guess = corr, k

    return best_guess, max_corr

def run_cpa_attack_naive_slot(plaintexts, trace_matrix, n_shuffle, operation_type='add', slot=0):
    """Naive attacker: always attacks the same fixed slot, ignoring that the real
    op is actually at a random one of n_shuffle slots. idx is the T3-equivalent
    sample for that slot in the shuffled trace layout (14 + slot*4 + 2)."""
    idx = 14 + slot * 4 + 2
    return run_cpa_attack(plaintexts, trace_matrix, idx, operation_type)


def run_cpa_attack_best_of_slots(plaintexts, trace_matrix, n_shuffle, operation_type='add'):
    """Alignment-aware attacker: tries every slot independently, keeps whichever
    gives the strongest correlation. Defeats pure shuffling eventually -- just
    needs more traces -- so this is the realistic 'how much does this actually
    buy you' evaluation, not a strawman."""
    best_guess, best_corr = 0, -1.0
    for slot in range(n_shuffle):
        idx = 14 + slot * 4 + 2
        guess, corr = run_cpa_attack(plaintexts, trace_matrix, idx, operation_type)
        if corr > best_corr:
            best_corr, best_guess = corr, guess
    return best_guess, best_corr