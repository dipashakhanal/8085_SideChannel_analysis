"""Shared helpers for the profiled (MLP/CNN) vs CPA comparison on XRA B."""
import numpy as np
from simulator.cpu_8085 import ALU_OPS, TStateGranular8085SCA, hamming_distance, hamming_weight

KEYS = np.arange(256)
POI, OP = 16, "xra"          # T3 of the ALU instruction; target instruction
rng = np.random.default_rng(0)


def set_seed(seed=0):
    global rng
    rng = np.random.default_rng(seed)


# ---------------------------------------------------------------- trace sets
def cpu_8085(pt, key, noise_std=0.5):
    """One trace of MVI A,pt / MVI B,key / XRA B."""
    cpu = TStateGranular8085SCA()
    cpu.mvi_a(int(pt))
    cpu.mvi_b(int(key))
    cpu.xra_b()
    return np.asarray(cpu.get_trace(noise_std=noise_std), dtype="float32").ravel()


def make_set(n, key=None, noise_std=0.5):
    """n traces with random plaintexts; random keys (profiling) or a fixed key (attack)."""
    pts = rng.integers(0, 256, n)
    keys = rng.integers(0, 256, n) if key is None else np.full(n, key)
    X = np.stack([cpu_8085(p, k, noise_std) for p, k in zip(pts, keys)])
    return X.astype("float32"), pts, keys


def make_set_shuffled(n, key=None, noise_std=0.5, max_shift=4, pad=None):
    """Like make_set, but each trace is randomly shifted in time (desynchronization)."""
    X, pts, keys = make_set(n, key=key, noise_std=noise_std)
    n_samples = X.shape[1]
    if pad is None:
        pad = X.mean()                     # fill with the trace mean, not zero
    shifts = rng.integers(-max_shift, max_shift + 1, n)
    Xs = np.full_like(X, pad)
    for i, sh in enumerate(shifts):
        if sh >= 0:
            Xs[i, sh:] = X[i, :n_samples - sh]
        else:
            Xs[i, :n_samples + sh] = X[i, -sh:]
    return Xs.astype("float32"), pts, keys


# ---------------------------------------------------------------- key rank
def rank_curve_from_probs(P, pa, key):
    """Rank of the true key after 1..N traces, from any model's softmax output P (N, 256)."""
    logP = np.log(P + 1e-30)
    L = np.take_along_axis(logP, pa[:, None] ^ KEYS[None, :], axis=1)
    cum = np.cumsum(L, axis=0)
    return (cum > cum[:, [key]]).sum(axis=1)


def traces_to_zero(curve):
    """Number of traces after which the rank stays at 0 (NaN if it never does)."""
    for n in range(len(curve)):
        if np.all(curve[n:] == 0):
            return n + 1
    return np.nan


def _hyp_matrix(plaintexts, op):
    """H[i, k] = alpha*HW(result) + beta*HD(pt, result) for trace i and key guess k."""
    _, func, alpha, beta, _ = ALU_OPS[op]
    return np.array([[alpha * hamming_weight(func(int(p), k) & 0xFF)
                      + beta * hamming_distance(int(p), func(int(p), k) & 0xFF)
                      for k in range(256)] for p in plaintexts], float)


def cpa_rank_curve(plaintexts, traces, key, poi=POI, op=OP):
    """CPA at a known target sample: rank of the true key after 1..N traces."""
    H = _hyp_matrix(plaintexts, op)
    col = traces[:, poi].astype(float)
    ranks = np.full(len(plaintexts), np.nan)       # 1 trace: correlation undefined
    for n in range(2, len(plaintexts) + 1):
        h = H[:n] - H[:n].mean(0)
        y = col[:n] - col[:n].mean()
        den = np.sqrt((h**2).sum(0)) * np.sqrt((y**2).sum())
        s = np.where(den > 0, (h * y[:, None]).sum(0) / np.where(den > 0, den, 1), -np.inf)
        ranks[n - 1] = (s > s[key]).sum()
    return ranks


def cpa_rank_curve_blind(plaintexts, traces, key, op=OP):
    """CPA that scans every sample instead of using a known target sample."""
    H = _hyp_matrix(plaintexts, op)                                       # (N, 256)
    X = traces.astype(float)                                              # (N, samples)
    ranks = np.full(len(plaintexts), np.nan)
    for n in range(2, len(plaintexts) + 1):
        h = H[:n] - H[:n].mean(0)
        x = X[:n] - X[:n].mean(0)
        num = h.T @ x                                                     # (256, samples)
        den = np.sqrt((h**2).sum(0))[:, None] * np.sqrt((x**2).sum(0))[None, :]
        r = np.where(den > 0, num / np.where(den > 0, den, 1), -np.inf)
        s = r.max(axis=1)                                                 # best sample per key guess
        ranks[n - 1] = (s > s[key]).sum()
    return ranks
