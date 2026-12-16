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


# ================================================================ scenarios
# Fast, vectorised trace generation for the four evaluation scenarios
# (unprotected, jitter, masking, jitter + masking) and for a second "device".
# Every trace is MVI A,pt / MVI B,key / XRA B (18 samples). The noiseless part
# comes from the simulator, computed once for all 65,536 (pt, key) pairs.

HW = np.array([hamming_weight(v) for v in range(256)])
SCENARIOS = {
    "unprotected":     dict(masked=False, jitter=0),
    "jitter":          dict(masked=False, jitter=4),
    "masking":         dict(masked=True,  jitter=0),
    "jitter+masking":  dict(masked=True,  jitter=4),
}
MASK_SCALE = 1.4             # same gain as XRA's T3 sample
_TABLE = None


def _clean_table():
    """Noiseless trace for every (pt, key): array of shape (256, 256, 18)."""
    global _TABLE
    if _TABLE is None:
        _TABLE = np.stack([np.stack([cpu_8085(p, k, noise_std=0.0) for k in range(256)])
                           for p in range(256)])
    return _TABLE


def make_traces(n, key=None, sigma=1.0, masked=False, jitter=0, device="A", gen=None):
    """n traces of XRA B under a given scenario.

    masked : first-order Boolean masking. The ALU result r = pt ^ key never
             appears on its own: T3 leaks HW(m) and T4 leaks HW(r ^ m) for a
             fresh random mask m, so no single sample depends on r.
    jitter : each trace is shifted by a random number of samples in
             [-jitter, jitter]; the gap is filled with the trace-set mean.
    device : "A" is the simulator as is. "B" is a second chip whose T3 sample
             leaks 0.8 * HW(r) only (no HD term, lower gain) and whose samples
             all carry a +1.0 DC offset. Used for the portability test.
    Returns (X float32 (n, 18), plaintexts, keys).
    """
    g = gen if gen is not None else rng
    T = _clean_table()
    pts = g.integers(0, 256, n)
    keys = g.integers(0, 256, n) if key is None else np.full(n, key)
    r = pts ^ keys
    X = T[pts, keys].astype(np.float64)
    if device == "B":
        X[:, POI] = 0.8 * HW[r]
        X += 1.0
    if masked:
        m = g.integers(0, 256, n)
        X[:, POI] = MASK_SCALE * HW[m]
        X[:, POI + 1] = MASK_SCALE * HW[r ^ m]
    X += g.normal(0, sigma, X.shape)
    if jitter:
        shifts = g.integers(-jitter, jitter + 1, n)
        src = np.arange(X.shape[1])[None, :] - shifts[:, None]
        inside = (src >= 0) & (src < X.shape[1])
        X = np.where(inside, X[np.arange(n)[:, None], np.clip(src, 0, X.shape[1] - 1)], X.mean())
    return X.astype("float32"), pts, keys


# ================================================================ rank at checkpoints
ALL_PAIRS = [(i, j) for i in range(18) for j in range(i + 1, 18)]


def _rank(scores, key):
    """Rank of the true key (0 = best); ties count as half."""
    return (scores > scores[key]).sum() + 0.5 * ((scores == scores[key]).sum() - 1)


def cpa_ranks(X, pts, key, checkpoints, order=1, pois=None):
    """Rank of the true key after each number of traces in `checkpoints`.

    order=1: correlate HW(pt ^ k) with single samples (`pois` = list of sample
             indices, None = all samples, i.e. blind CPA).
    order=2: correlate HW(pt ^ k) with the negated centred product of two
             samples (`pois` = list of (i, j) pairs, None = all 153 pairs).
    With several columns, each key guess keeps its best column.
    For XRA, alpha*HW + beta*HD = HW(pt ^ k) + HW(k), and HW(k) is constant over
    the traces, so HW(pt ^ k) gives exactly the same correlation.
    """
    H_all = HW[pts[:, None] ^ KEYS[None, :]].astype(np.float64)
    if order == 1:
        cols = list(range(X.shape[1])) if pois is None else list(pois)
    else:
        pairs = ALL_PAIRS if pois is None else list(pois)
    ranks = []
    for n in checkpoints:
        if n < 3:                                   # correlation meaningless
            ranks.append(127.5)
            continue
        Xn = X[:n].astype(np.float64)
        if order == 1:
            C = Xn[:, cols]
        else:
            Xc = Xn - Xn.mean(0)
            C = -np.stack([Xc[:, i] * Xc[:, j] for i, j in pairs], axis=1)
        H = H_all[:n] - H_all[:n].mean(0)
        C = C - C.mean(0)
        den = np.sqrt((H ** 2).sum(0))[:, None] * np.sqrt((C ** 2).sum(0))[None, :]
        r = np.where(den > 0, (H.T @ C) / np.where(den > 0, den, 1), -np.inf)
        ranks.append(_rank(r.max(axis=1), key))
    return np.array(ranks, float)


def dl_ranks(P, pts, key, checkpoints):
    """Rank of the true key after each checkpoint, from softmax outputs P (N, 256)."""
    L = np.log(P.astype(np.float64) + 1e-30)
    L = np.take_along_axis(L, pts[:, None] ^ KEYS[None, :], axis=1)
    cum = np.cumsum(L, axis=0)
    return np.array([_rank(cum[n - 1], key) for n in checkpoints], float)
