# attacks/cpa_engine.py
import numpy as np

def pearson_correlation(x, y):
    """Calculates Pearson correlation coefficient between two arrays."""
    cov = np.mean((x - np.mean(x)) * (y - np.mean(y)))
    std_x = np.std(x)
    std_y = np.std(y)
    if std_x == 0 or std_y == 0:
        return 0.0
    return cov / (std_x * std_y)

def run_cpa_attack(plaintexts, trace_matrix, target_sample_index):
    """
    Performs a brute-force Correlation Power Analysis attack 
    across all 256 possible key bytes.
    """
    best_guess = None
    max_corr = 0.0
    
    actual_power_column = trace_matrix[:, target_sample_index]

    for k_guess in range(256):
        hypothesized_power = np.array([
            bin((pt + k_guess) & 0xFF).count('1') for pt in plaintexts
        ], dtype=float)
        
        corr = pearson_correlation(hypothesized_power, actual_power_column)
        
        if abs(corr) > max_corr:
            max_corr = abs(corr)
            best_guess = k_guess
            
    return best_guess, max_corr
