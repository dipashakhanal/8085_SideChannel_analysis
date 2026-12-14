import numpy as np
from simulator.cpu_8085 import TStateGranular8085SCA
from . import cpa_engine as c

KEYS = np.arange(256)
rng = np.random.default_rng(0)

def set_seed(seed=0):
    global rng
    rng = np.random.default_rng(seed)

def cpu_8085(pt, key, noise_std=0.5):
    cpu = TStateGranular8085SCA()
    cpu.mvi_a(int(pt))
    cpu.mvi_b(int(key))
    cpu.xra_b()
    return np.asarray(cpu.get_trace(noise_std=noise_std), dtype="float32").ravel()

def make_set(n, key=None, noise_std=0.5):
    pts = rng.integers(0, 256, n)
    keys = rng.integers(0, 256, n) if key is None else np.full(n, key)
    X = np.stack([cpu_8085(p, k, noise_std) for p, k in zip(pts, keys)])
    return X.astype("float32"), pts, keys

def rank_curve_from_probs(P, pa, key):
    """Rank of the true key after 1..N traces, from any model's softmax output P (N, 256)."""
    logP = np.log(P + 1e-30)
    L = np.take_along_axis(logP, pa[:, None] ^ KEYS[None, :], axis=1)
    cum = np.cumsum(L, axis=0)
    return (cum > cum[:, [key]]).sum(axis=1)

def traces_to_zero(curve):
    for n in range(len(curve)):
        if np.all(curve[n:] == 0):
            return n + 1
    return np.nan


POI, OP = 16, "xra"

def cpa_rank_curve(plaintexts, traces, key, poi=POI, op=OP):
    _, func, alpha, beta, _ = c.ALU_OPS[op]
    N = len(plaintexts)
    H = np.array([[alpha * c.hamming_weight(func(int(p), k) & 0xFF)
                   + beta * c.hamming_distance(int(p), func(int(p), k) & 0xFF)
                   for k in range(256)] for p in plaintexts], float)
    col = traces[:, poi].astype(float)
    ranks = np.full(N, np.nan)
    for n in range(2, N + 1):
        h = H[:n] - H[:n].mean(0)
        y = col[:n] - col[:n].mean()
        den = np.sqrt((h**2).sum(0)) * np.sqrt((y**2).sum())
        s = np.where(den > 0, (h * y[:, None]).sum(0) / np.where(den > 0, den, 1), -np.inf)
        ranks[n - 1] = (s > s[key]).sum()
    return ranks

def cpa_rank_curve_blind(plaintexts, traces, key, op=OP):
    """CPA that scans every sample instead of using a known target sample."""
    _, func, alpha, beta, _ = c.ALU_OPS[op]
    N = len(plaintexts)
    H = np.array([[alpha * c.hamming_weight(func(int(p), k) & 0xFF)
                   + beta * c.hamming_distance(int(p), func(int(p), k) & 0xFF)
                   for k in range(256)] for p in plaintexts], float)      # (N, 256)
    X = traces.astype(float)                                              # (N, samples)
    ranks = np.full(N, np.nan)
    for n in range(2, N + 1):
        h = H[:n] - H[:n].mean(0)
        x = X[:n] - X[:n].mean(0)
        num = h.T @ x                                                     # (256, samples)
        den = np.sqrt((h**2).sum(0))[:, None] * np.sqrt((x**2).sum(0))[None, :]
        r = np.where(den > 0, num / np.where(den > 0, den, 1), -np.inf)
        s = r.max(axis=1)                                                 # best sample per key guess
        ranks[n - 1] = (s > s[key]).sum()
    return ranks