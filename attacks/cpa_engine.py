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

def run_cpa_attack(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    """
    Performs a correlation power analysis attack across all 256 possible key bytes,
    supporting operation-aware transition leakage models (add, sub, ana).
    """
    best_guess = None
    max_corr = 0.0
    
    if target_sample_index >= trace_matrix.shape[1]:
        target_sample_index = trace_matrix.shape[1] - 1
    
    actual_power_column = trace_matrix[:, target_sample_index]

    for k_guess in range(256):
        hyp_power = []
        for pt in plaintexts:
            if operation_type == 'add':
                new_val = (pt + k_guess) & 0xFF
                hw = bin(new_val).count('1')
                hd = bin(pt ^ new_val).count('1')
                hyp_power.append(hw + hd)
            elif operation_type == 'sub':
                new_val = (pt - k_guess) & 0xFF
                hw = bin(new_val).count('1')
                hd = bin(pt ^ new_val).count('1')
                hyp_power.append(hw + hd)
            elif operation_type == 'ana':
                new_val = pt & k_guess
                hw = bin(new_val).count('1')
                hd = bin(pt ^ new_val).count('1')
                hyp_power.append(2 * hw + hd)
            else:
                raise ValueError(f"Unknown operation: {operation_type}")
            
        hyp_power = np.array(hyp_power, dtype=float)
        
        if np.std(hyp_power) == 0 or np.std(actual_power_column) == 0:
            corr = 0.0
        else:
            corr_matrix = np.corrcoef(hyp_power, actual_power_column)
            corr = corr_matrix[0, 1]
            if np.isnan(corr):
                corr = 0.0
        
        if abs(corr) > max_corr:
            max_corr = abs(corr)
            best_guess = k_guess
            
    return best_guess, max_corr