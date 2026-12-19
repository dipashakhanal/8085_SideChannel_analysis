"""Single-sample CPA used for the per-instruction sanity check in the notebook."""
import numpy as np
from simulator.cpu_8085 import ALU_OPS, hamming_weight, hamming_distance


def run_cpa_attack(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    """CPA at one sample: correlate the HW+HD hypothesis for each of the 256 key
    guesses with that sample. Returns (best key guess, its signed correlation)."""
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
