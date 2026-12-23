"""CPA vs MLP vs CNN under four scenarios: unprotected, jitter, masking, jitter + masking.

Runs every experiment and writes the figures to plots/ and the numbers to
CNN/results/results.json:

  1. Guessing entropy and success rate vs attack traces, averaged over 50 keys
  2. Profiling budget: MLP/CNN trained on 1k ... 50k traces
  3. Compute cost: training time and attack time
  4. Portability: train on one noise level / device, attack another
  5. CPA correlation per sample next to gradient saliency of the MLP and CNN

Which training epoch a network keeps: after every epoch it is scored on a
separate set of SELECT_KEYS fixed keys with SELECT_TRACES traces each (same
scenario, noise and device as its profiling set), by mean key rank and then by
mean negative log-likelihood of the true class. The best epoch is kept.
Training runs for at least MIN_EPOCHS and stops after PATIENCE epochs without a
better score. These traces are in addition to the profiling budget. Validation
loss is not used: under masking it stays near chance and does not follow key
rank (see CNN/results/patience_notes.md).

Usage, from the repository root:
    python CNN/experiments.py            # full run, a few hours on a CPU
    python CNN/experiments.py --quick    # smoke test (about 1 min), writes to *_quick files
    python CNN/experiments.py --plot     # redraw figures from results.json
    python CNN/experiments.py --seeds 5 --jobs 4
                                         # repeat the profiling-budget sweep with seeds 1..4
                                         # (seed 0 = main run) for error bars

TensorFlow runs on one thread unless the thread variables are already set,
because the thread count changes the rounding and with it the results.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
for _var in ("TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(_var, "1")            # read when TensorFlow is first imported
if hasattr(sys.stdout, "reconfigure"):          # Windows consoles cannot print σ otherwise
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import attacks.dl_common as dl  # noqa: E402

FIG_DIR = ROOT / "plots"
RES_FILE = ROOT / "CNN" / "results" / "results.json"
SEED_FILE = ROOT / "CNN" / "results" / "budget_seeds.json"

SIGMA = 1.0
N_KEYS = 50
N_ATTACK = 5000
CHECKPOINTS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500,
               700, 1000, 1500, 2000, 3000, 5000]
PROF_SIZES = [1000, 2000, 5000, 10000, 20000, 50000]
EPOCHS, PATIENCE, BATCH = 150, 15, 256
MIN_EPOCHS = 30
SELECT_KEYS, SELECT_TRACES, SELECT_SEED = 20, 2000, 777     # held-out set that picks the epoch
SAL_TRACES = 2000

METHODS = ["CPA", "CPA (blind)", "MLP", "CNN"]
COLORS = {"CPA": "tab:blue", "CPA (blind)": "tab:orange", "MLP": "tab:green", "CNN": "tab:red"}
PORT_SETTINGS = {               # name -> (device, sigma)
    "A, σ=0.5": ("A", 0.5),
    "A, σ=1": ("A", 1.0),
    "A, σ=2": ("A", 2.0),
    "B, σ=1": ("B", 1.0),
}


# ------------------------------------------------------------------ models
def build(kind: str, n_in: int):
    from tensorflow import keras
    from tensorflow.keras import layers
    if kind == "MLP":
        return keras.Sequential([
            keras.Input(shape=(n_in,)),
            layers.Dense(64, activation="relu"),
            layers.Dense(64, activation="relu"),
            layers.Dense(256, activation="softmax"),
        ])
    # Shift-invariant CNN: the same architecture is used in every scenario.
    return keras.Sequential([
        keras.Input(shape=(n_in, 1)),
        layers.Conv1D(32, 3, padding="same", activation="relu"),
        layers.Conv1D(64, 3, padding="same", activation="relu"),
        layers.GlobalMaxPooling1D(),
        layers.Dense(128, activation="relu"),
        layers.Dense(256, activation="softmax"),
    ])


class Profiled:
    """A trained network together with the input scaling learned on its profiling set."""

    def __init__(self, kind, X, y, held_out, seed=0):
        import tensorflow as tf
        from tensorflow import keras
        self.kind = kind
        if kind == "MLP":                          # per-sample scaling
            self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        else:                                      # one scalar, keeps the shape of the trace
            self.mu, self.sd = X.mean(), X.std() + 1e-9
        tf.keras.utils.set_random_seed(seed)
        self.model = build(kind, X.shape[1])
        self.model.compile(optimizer=keras.optimizers.Adam(1e-3),
                           loss="sparse_categorical_crossentropy")
        Xh = np.concatenate([Xa for Xa, _, _ in held_out])
        best = {"score": (np.inf, np.inf), "epoch": 0, "weights": None}

        def select(epoch, logs):
            e = epoch + 1
            score = self.score(Xh, held_out)
            if score < best["score"]:
                best.update(score=score, epoch=e, weights=self.model.get_weights())
            elif e >= MIN_EPOCHS and e - best["epoch"] >= PATIENCE:
                self.model.stop_training = True

        t = time.perf_counter()
        hist = self.model.fit(self.prep(X), y, epochs=EPOCHS, batch_size=BATCH,
                              validation_split=0.1, verbose=0,
                              callbacks=[keras.callbacks.LambdaCallback(on_epoch_end=select)])
        self.model.set_weights(best["weights"])
        self.train_time = time.perf_counter() - t
        self.epochs, self.best_epoch = len(hist.history["loss"]), best["epoch"]

    def score(self, Xh, held_out):
        """(mean key rank, mean negative log-likelihood) on the held-out keys; lower is better."""
        P = np.split(self.predict(Xh), np.cumsum([len(pt) for _, pt, _ in held_out])[:-1])
        rank = [dl.dl_ranks(p, pt, k, [len(pt)])[0] for p, (_, pt, k) in zip(P, held_out)]
        nll = [-np.log(p[np.arange(len(pt)), pt ^ k] + 1e-30).mean() for p, (_, pt, k) in zip(P, held_out)]
        return round(float(np.mean(rank)), 3), round(float(np.mean(nll)), 5)

    def prep(self, X):
        Z = (X - self.mu) / self.sd
        return Z if self.kind == "MLP" else Z[..., None]

    def predict(self, X):
        return self.model.predict(self.prep(X), batch_size=4096, verbose=0)

    def saliency(self, X, y):
        """Mean |d loss / d input| over the given traces (input after scaling)."""
        import tensorflow as tf
        x = tf.convert_to_tensor(self.prep(X))
        with tf.GradientTape() as tape:
            tape.watch(x)
            loss = tf.keras.losses.sparse_categorical_crossentropy(y, self.model(x))
        return np.abs(tape.gradient(loss, x).numpy()).reshape(len(X), -1).mean(0)


# ------------------------------------------------------------------ helpers
def attack_keys():
    return [int(k) for k in np.random.default_rng(123).integers(0, 256, N_KEYS)]


def attack_sets(scn, device="A", sigma=SIGMA, seed=1):
    g = np.random.default_rng(seed)
    return [dl.make_traces(N_ATTACK, key=k, sigma=sigma, device=device, gen=g, **dl.SCENARIOS[scn])[:2] + (k,)
            for k in attack_keys()]


def selection_sets(scn, device="A", sigma=SIGMA):
    """Traces that only choose the training epoch; never used for a reported number."""
    g = np.random.default_rng(SELECT_SEED)
    keys = [int(k) for k in g.integers(0, 256, SELECT_KEYS)]
    return [dl.make_traces(SELECT_TRACES, key=k, sigma=sigma, device=device, gen=g,
                           **dl.SCENARIOS[scn])[:2] + (k,) for k in keys]


def known_poi(scn):
    """The sample (or pair of samples) an attacker who knows the implementation targets."""
    return (2, [(dl.POI, dl.POI + 1)]) if dl.SCENARIOS[scn]["masked"] else (1, [dl.POI])


def cpa_curves(sets, order, pois):
    return np.array([dl.cpa_ranks(X, p, k, CHECKPOINTS, order=order, pois=pois) for X, p, k in sets])


def dl_curves(prof, sets):
    return np.array([dl.dl_ranks(prof.predict(X), p, k, CHECKPOINTS) for X, p, k in sets])


def summarise(ranks):
    """GE and SR per checkpoint, and N90 = first checkpoint with SR >= 0.9 (None if never)."""
    ranks = np.asarray(ranks)
    ge, sr = ranks.mean(0), (ranks == 0).mean(0)
    n90 = next((n for n, s in zip(CHECKPOINTS, sr) if s >= 0.9), None)
    return {"ge": ge.round(3).tolist(), "sr": sr.round(3).tolist(), "n90": n90}


def timed(fn, *args, **kw):
    t = time.perf_counter()
    out = fn(*args, **kw)
    return out, time.perf_counter() - t


# ------------------------------------------------------------------ experiments
def run_scenarios(res):
    """Experiments 1-3 and 5: curves, profiling budget, compute cost, saliency."""
    res["scenarios"] = {}
    for si, scn in enumerate(dl.SCENARIOS):
        print(f"\n=== {scn}")
        out = res["scenarios"][scn] = {"curves": {}, "budget": {"MLP": {}, "CNN": {}}, "compute": {}}
        sets = attack_sets(scn)
        order, pois = known_poi(scn)

        # classical attacks
        for name, p in [("CPA", pois), ("CPA (blind)", None)]:
            out["curves"][name] = summarise(cpa_curves(sets, order, p))
            X, pt, k = sets[0]
            _, t = timed(dl.cpa_ranks, X, pt, k, [N_ATTACK], order=order, pois=p)
            out["compute"][name] = {"train_s": 0.0, "attack_s": round(t, 4), "profiling_traces": 0}
            print(f"  {name:12s} N90={out['curves'][name]['n90']}  attack {t:.3f}s")
        if order == 2:                              # masking must stop first-order CPA
            out["first_order_blind_ge_at_max"] = float(cpa_curves(sets, 1, None)[:, -1].mean())

        # profiled attacks, one model per profiling budget
        gp = np.random.default_rng(1000 + si)
        Xp, pp, kp = dl.make_traces(max(PROF_SIZES), sigma=SIGMA, gen=gp, **dl.SCENARIOS[scn])
        yp = pp ^ kp
        held_out = selection_sets(scn)
        for kind in ("MLP", "CNN"):
            for n in PROF_SIZES:
                prof = Profiled(kind, Xp[:n], yp[:n], held_out)
                s = summarise(dl_curves(prof, sets))
                out["budget"][kind][str(n)] = {"n90": s["n90"], "ge_at_max": s["ge"][-1],
                                               "train_s": round(prof.train_time, 2), "epochs": prof.epochs,
                                               "best_epoch": prof.best_epoch}
                print(f"  {kind} {n:6d} traces: N90={s['n90']}  GE@{N_ATTACK}={s['ge'][-1]:.2f}"
                      f"  train {prof.train_time:.1f}s ({prof.epochs} ep, kept {prof.best_epoch})", flush=True)
            # the largest budget is the main result
            out["curves"][kind] = s
            X, pt, k = sets[0]
            _, t = timed(lambda: dl.dl_ranks(prof.predict(X), pt, k, [N_ATTACK]))
            out["compute"][kind] = {"train_s": round(prof.train_time, 2), "attack_s": round(t, 4),
                                    "profiling_traces": max(PROF_SIZES)}
            out.setdefault("saliency", {})[kind] = saliency_of(prof, sets)
        out["saliency"]["CPA"] = cpa_profile(sets, order)
        save(res)


def saliency_of(prof, sets):
    per_key = max(1, SAL_TRACES // len(sets))
    X = np.concatenate([X[:per_key] for X, _, _ in sets])
    y = np.concatenate([(p[:per_key] ^ k) for _, p, k in sets])
    s = prof.saliency(X, y)
    return (s / s.max()).round(4).tolist()


def cpa_profile(sets, order):
    """|correlation| of each sample with the correct-key hypothesis, averaged over keys.
    For second order: for sample i, the best |rho| over all pairs (i, j)."""
    prof = np.zeros(18)
    for X, p, k in sets:
        h = dl.HW[p ^ k].astype(float)
        h -= h.mean()
        Xc = X.astype(float) - X.mean(0)

        def rho(c):
            c = c - c.mean()
            d = np.sqrt((h ** 2).sum() * (c ** 2).sum())
            return abs((h * c).sum() / d) if d > 0 else 0.0

        if order == 1:
            prof += [rho(Xc[:, i]) for i in range(18)]
        else:
            prof += [max(rho(Xc[:, i] * Xc[:, j]) for j in range(18) if j != i) for i in range(18)]
    return (prof / len(sets)).round(4).tolist()


_CACHE = {}                                      # attack and selection sets, per process


def _init_worker(settings):
    globals().update(settings)                   # a --quick run changes the sizes


def seed_cell(seed, scn, kind, n):
    """One model of the seed sweep: N90 and GE at the largest number of attack traces."""
    if scn not in _CACHE:
        _CACHE[scn] = attack_sets(scn), selection_sets(scn)
    sets, held_out = _CACHE[scn]
    si = list(dl.SCENARIOS).index(scn)
    gp = np.random.default_rng(1000 + si + 100 * seed)
    Xp, pp, kp = dl.make_traces(max(PROF_SIZES), sigma=SIGMA, gen=gp, **dl.SCENARIOS[scn])
    prof = Profiled(kind, Xp[:n], (pp ^ kp)[:n], held_out, seed=seed)
    s = summarise(dl_curves(prof, sets))
    return {"n90": s["n90"], "ge_at_max": s["ge"][-1]}, prof.train_time


def run_seed_repeats(res, n_seeds, jobs=1):
    """Repeat the profiling-budget sweep with new seeds for both the network
    initialisation and the profiling set. Seed 0 is copied from the main run;
    the attack sets (50 keys) are the same for every seed. Saved after every
    model, and a rerun skips what is already there."""
    out = json.loads(SEED_FILE.read_text()) if SEED_FILE.exists() else {}
    for scn in dl.SCENARIOS:
        S = out.setdefault(scn, {"MLP": {}, "CNN": {}})
        for kind in ("MLP", "CNN"):
            for n in PROF_SIZES:
                b = res["scenarios"][scn]["budget"][kind][str(n)]
                S[kind].setdefault(str(n), {"0": {"n90": b["n90"], "ge_at_max": b["ge_at_max"]}})
    todo = [(seed, scn, kind, n) for seed in range(1, n_seeds) for scn in dl.SCENARIOS
            for kind in ("MLP", "CNN") for n in PROF_SIZES if str(seed) not in out[scn][kind][str(n)]]
    names = ("N_KEYS", "N_ATTACK", "CHECKPOINTS", "PROF_SIZES", "EPOCHS", "MIN_EPOCHS",
             "SELECT_KEYS", "SELECT_TRACES")
    with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn"),
                             initializer=_init_worker,
                             initargs=({k: globals()[k] for k in names},)) as pool:
        futures = {pool.submit(seed_cell, *t): t for t in todo}
        for f in as_completed(futures):
            seed, scn, kind, n = futures[f]
            cell, train_s = f.result()
            out[scn][kind][str(n)][str(seed)] = cell
            print(f"seed {seed} {scn:16s} {kind} {n:6d}: N90={cell['n90']}  "
                  f"GE={cell['ge_at_max']:.2f}  ({train_s:.0f}s)", flush=True)
            for by_kind in out.values():                  # same order whatever finishes first
                for by_size in by_kind.values():
                    for k, v in by_size.items():
                        by_size[k] = dict(sorted(v.items()))
            SEED_FILE.write_text(json.dumps(out, indent=1))
    return out


def run_portability(res):
    """Experiment 4 (unprotected traces): train on one setting, attack every setting."""
    print("\n=== portability")
    out = res["portability"] = {"settings": list(PORT_SETTINGS), "CPA": {}, "MLP": {}, "CNN": {}}
    sets = {name: attack_sets("unprotected", device=dev, sigma=sig, seed=7)
            for name, (dev, sig) in PORT_SETTINGS.items()}
    for name in PORT_SETTINGS:
        out["CPA"][name] = summarise(cpa_curves(sets[name], 1, [dl.POI]))["n90"]
    for ti, (train_name, (dev, sig)) in enumerate(PORT_SETTINGS.items()):
        Xp, pp, kp = dl.make_traces(max(PROF_SIZES), sigma=sig, device=dev,
                                    gen=np.random.default_rng(2000 + ti), **dl.SCENARIOS["unprotected"])
        held_out = selection_sets("unprotected", device=dev, sigma=sig)
        for kind in ("MLP", "CNN"):
            prof = Profiled(kind, Xp, pp ^ kp, held_out)
            row = {a: summarise(dl_curves(prof, sets[a]))["n90"] for a in PORT_SETTINGS}
            out[kind][train_name] = row
            print(f"  {kind} trained on {train_name}: {row}")
    save(res)


# ------------------------------------------------------------------ figures
def fmt_n90(v):
    return f">{N_ATTACK}" if v is None else str(v)


def plot_all(res):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    scns = list(res["scenarios"])
    cp = res["checkpoints"]

    # 1. GE and SR curves
    fig, axes = plt.subplots(2, len(scns), figsize=(4 * len(scns), 6.5), sharex=True,
                             sharey="row", layout="constrained")
    for j, scn in enumerate(scns):
        for m in METHODS:
            c = res["scenarios"][scn]["curves"][m]
            lab = f"{m} (N90={fmt_n90(c['n90'])})"
            axes[0, j].plot(cp, c["ge"], color=COLORS[m], label=lab)
            axes[1, j].plot(cp, c["sr"], color=COLORS[m], label=lab)
        axes[0, j].set_title(scn)
        axes[0, j].set_xscale("log")
        axes[0, j].set_yscale("symlog", linthresh=1)
        axes[0, j].legend(fontsize=7)
        axes[1, j].set_xlabel("Attack traces")
    axes[0, 0].set_ylabel("Guessing entropy (mean rank)")
    axes[1, 0].set_ylabel("Success rate")
    fig.suptitle(f"XRA B, σ={res['sigma']}, {res['n_keys']} keys; MLP/CNN profiled on "
                 f"{max(res['prof_sizes']):,} traces")
    fig.savefig(FIG_DIR / "ge_sr_scenarios.png", dpi=300)
    plt.close(fig)

    # 2. profiling budget (median and min-max over seeds when budget_seeds.json exists)
    seeds = json.loads(SEED_FILE.read_text()) if SEED_FILE.exists() else None
    fig, axes = plt.subplots(2, len(scns), figsize=(4 * len(scns), 6.4), sharey="row",
                             sharex=True, layout="constrained")
    top = res["n_attack"] * 2
    n_runs = 1
    for j, scn in enumerate(scns):
        S, ax, axg = res["scenarios"][scn], axes[0, j], axes[1, j]
        for k, kind in enumerate(("MLP", "CNN")):
            sizes = [int(n) for n in S["budget"][kind]]
            if seeds:
                runs = [list(seeds[scn][kind][str(n)].values()) for n in sizes]
            else:
                runs = [[S["budget"][kind][str(n)]] for n in sizes]
            n_runs = max(n_runs, max(len(r) for r in runs))
            x = np.array(sizes) * (0.93 if k == 0 else 1.07)       # dodge the two networks
            n90 = [np.array([r["n90"] if r["n90"] is not None else top for r in rr], float) for rr in runs]
            ge = [np.array([r["ge_at_max"] for r in rr], float) for rr in runs]
            for a, vals in ((ax, n90), (axg, ge)):
                med = np.array([np.median(v) for v in vals])
                lo = med - np.array([v.min() for v in vals])
                hi = np.array([v.max() for v in vals]) - med
                a.errorbar(x, med, yerr=[lo, hi], color=COLORS[kind], marker="o", ms=5,
                           capsize=3, lw=1.5, label=kind)
            # hollow = the median run did not reach 90 %
            miss = [(xx, top) for xx, v in zip(x, n90) if np.median(v) >= top]
            if miss:
                ax.scatter(*zip(*miss), facecolors="white", edgecolors=COLORS[kind], s=50, zorder=3)
            if seeds:   # how many runs reached 90 %
                for xx, v in zip(x, n90):
                    r = int((v < top).sum())
                    if 0 < r < len(v):
                        ax.annotate(f"{r}/{len(v)}", (xx, top), textcoords="offset points",
                                    xytext=(-5, -14 - 10 * k), ha="right", fontsize=6.5,
                                    color=COLORS[kind])
        for m, ls in [("CPA", "--"), ("CPA (blind)", ":")]:
            v = S["curves"][m]["n90"]
            if v is not None:
                ax.axhline(v, color=COLORS[m], ls=ls, label=m)
            axg.axhline(S["curves"][m]["ge"][-1], color=COLORS[m], ls=ls)
        ax.axhline(top, color="gray", lw=0.6)
        ax.set(xscale="log", yscale="log", title=scn)
        axg.set(yscale="symlog",
                xlabel=f"Training traces (+{SELECT_KEYS * SELECT_TRACES // 1000}k selection)")
        axg.set_ylim(0, 160)
    h, l = axes[0, 0].get_legend_handles_labels()       # the last panel has room
    axes[0, -1].legend(h, l, fontsize=8, loc="center")
    axes[0, 0].set_ylabel("N90 (attack traces)\ntop = not reached")
    axes[1, 0].set_ylabel(f"GE at {res['n_attack']:,} traces")
    note = f"median and min-max over {n_runs} training seeds" if n_runs > 1 else "single training run"
    fig.suptitle(f"Profiling budget ({note}; k/n = runs reaching 90 %)")
    fig.savefig(FIG_DIR / "profiling_budget.png", dpi=300)
    plt.close(fig)

    # 3. portability
    P = res["portability"]
    names = P["settings"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained",
                             gridspec_kw={"width_ratios": [4, 4, 1.4]})
    for ax, kind in zip(axes[:2], ("MLP", "CNN")):
        M = np.array([[P[kind][t][a] if P[kind][t][a] is not None else np.nan for a in names] for t in names],
                     float)
        ax.imshow(np.log10(np.nan_to_num(M, nan=top)), cmap="viridis_r", vmin=0, vmax=np.log10(top))
        for i in range(len(names)):
            for j in range(len(names)):
                v = P[kind][names[i]][names[j]]
                ax.text(j, i, ">5k" if v is None else str(v), ha="center", va="center",
                        color="white" if v is None or v > 100 else "black", fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=35, ha="right")
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="Attacked setting", ylabel="Profiled on", title=f"{kind}: N90")
        ax.grid(False)
    cpa = [P["CPA"][a] for a in names]
    axes[2].imshow(np.log10([[v if v is not None else top] for v in cpa]), cmap="viridis_r",
                   vmin=0, vmax=np.log10(top))
    for i, v in enumerate(cpa):
        axes[2].text(0, i, ">5k" if v is None else str(v), ha="center", va="center", color="black", fontsize=9)
    axes[2].set_xticks([0], ["no profiling"])
    axes[2].set_yticks(range(len(names)), names)
    axes[2].set(title="CPA: N90", xlabel="")
    axes[2].grid(False)
    fig.suptitle("Portability (unprotected XRA B). Device B: T3 leaks 0.8·HW(r), +1.0 offset")
    fig.savefig(FIG_DIR / "portability.png", dpi=300)
    plt.close(fig)

    # 4. CPA correlation vs saliency
    fig, axes = plt.subplots(len(scns), 3, figsize=(12, 2.3 * len(scns)), sharex=True,
                             layout="constrained")
    x = np.arange(18)
    for i, scn in enumerate(scns):
        sal = res["scenarios"][scn]["saliency"]
        order = 2 if dl.SCENARIOS[scn]["masked"] else 1
        titles = ["CPA |ρ| with the correct key", "MLP saliency |∂L/∂x|", "CNN saliency |∂L/∂x|"]
        for j, (m, t) in enumerate(zip(["CPA", "MLP", "CNN"], titles)):
            ax = axes[i, j]
            ax.bar(x, sal[m], color=COLORS[m])
            ax.axvspan(13.5, 17.5, color="tab:red", alpha=0.07, lw=0)
            ax.axvline(dl.POI, color="k", ls="--", lw=0.8)
            if j == 0:
                ax.text(0.01, 0.95, "2nd order: best pair (i, j)" if order == 2 else "1st order",
                        transform=ax.transAxes, va="top", fontsize=8)
            if i == 0:
                ax.set_title(t)
            if j == 0:
                ax.set_ylabel(scn)
            if i == len(scns) - 1:
                ax.set_xlabel("Sample (T-state index)")
    fig.suptitle("Where each attack looks (shaded = XRA instruction, dashed = T3)")
    fig.savefig(FIG_DIR / "saliency_vs_cpa.png", dpi=300)
    plt.close(fig)

    # 5. one-glance summary: N90 per scenario and method
    fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
    M = np.array([[res["scenarios"][s]["curves"][m]["n90"] or top for m in METHODS] for s in scns], float)
    ax.imshow(np.log10(M), cmap="RdYlGn_r", vmin=1, vmax=np.log10(top), aspect="auto")
    for i, s in enumerate(scns):
        for j, m in enumerate(METHODS):
            c = res["scenarios"][s]["curves"][m]
            txt = (f"{c['n90']:,}" if c["n90"] is not None
                   else f"not reached\nGE {c['ge'][-1]:.1f}")
            dark = c["n90"] is None or c["n90"] >= 2000
            ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                    color="white" if dark else "black",
                    fontweight="bold" if c["n90"] is not None else "normal")
    ax.set_xticks(range(len(METHODS)), [f"{m}\n({'no profiling' if 'CPA' in m else '50k profiling'})"
                                         for m in METHODS])
    ax.set_yticks(range(len(scns)), scns)
    ax.grid(False)
    ax.set_title(f"Attack traces for 90 % success (lower is better; budget {res['n_attack']:,})")
    fig.savefig(FIG_DIR / "summary_n90.png", dpi=300)
    plt.close(fig)
    print(f"figures written to {FIG_DIR}")


def print_tables(res):
    print("\nN90 (attack traces for 90 % success)")
    print(f"{'scenario':16s}" + "".join(f"{m:>13s}" for m in METHODS))
    for scn, S in res["scenarios"].items():
        print(f"{scn:16s}" + "".join(f"{fmt_n90(S['curves'][m]['n90']):>13s}" for m in METHODS))
    print("\nCompute (training s / attack s for one key at the full budget)")
    for scn, S in res["scenarios"].items():
        print(f"{scn:16s}" + "".join(f"{S['compute'][m]['train_s']:>8.1f}/{S['compute'][m]['attack_s']:.3f}"
                                     for m in METHODS))


def save(res):
    RES_FILE.parent.mkdir(exist_ok=True)
    RES_FILE.write_text(json.dumps(res, indent=1))


def main():
    global N_KEYS, N_ATTACK, CHECKPOINTS, PROF_SIZES, EPOCHS, SAL_TRACES, SEED_FILE, RES_FILE, FIG_DIR
    global MIN_EPOCHS, SELECT_KEYS, SELECT_TRACES
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--plot", action="store_true", help="only redraw figures from results.json")
    ap.add_argument("--seeds", type=int, default=0, help="repeat the budget sweep with this many seeds")
    ap.add_argument("--jobs", type=int, default=1, help="models trained at once in the seed sweep")
    args = ap.parse_args()
    if args.plot:
        res = json.loads(RES_FILE.read_text())
        plot_all(res)
        print_tables(res)
        return
    if args.seeds:
        res = json.loads(RES_FILE.read_text())
        if args.quick:                       # smoke test of the seed loop
            SEED_FILE = SEED_FILE.with_name("budget_seeds_quick.json")
            N_KEYS, N_ATTACK, EPOCHS, PROF_SIZES = 2, 300, 2, [1000, 2000]
            MIN_EPOCHS, SELECT_KEYS, SELECT_TRACES = 1, 2, 200
            CHECKPOINTS = [c for c in CHECKPOINTS if c <= N_ATTACK]
        t = time.perf_counter()
        run_seed_repeats(res, args.seeds, args.jobs)
        print(f"seed repeats done in {time.perf_counter() - t:.0f}s")
        if not args.quick:
            plot_all(res)
        return
    if args.quick:                           # smoke test: never touches the real results
        RES_FILE = RES_FILE.with_name("results_quick.json")
        FIG_DIR = FIG_DIR / "quick"
        SEED_FILE = SEED_FILE.with_name("budget_seeds_quick.json")
        N_KEYS, N_ATTACK, EPOCHS, SAL_TRACES = 4, 300, 5, 200
        MIN_EPOCHS, SELECT_KEYS, SELECT_TRACES = 2, 4, 300
        CHECKPOINTS = [c for c in CHECKPOINTS if c <= N_ATTACK]
        PROF_SIZES = [1000, 3000]
        PORT_SETTINGS.pop("A, σ=0.5")
        PORT_SETTINGS.pop("A, σ=2")
    res = {"sigma": SIGMA, "n_keys": N_KEYS, "n_attack": N_ATTACK, "checkpoints": CHECKPOINTS,
           "prof_sizes": PROF_SIZES, "epochs_max": EPOCHS, "patience": PATIENCE,
           "epoch_selection": {"rule": "best key rank, then NLL, on held-out keys",
                               "min_epochs": MIN_EPOCHS, "keys": SELECT_KEYS,
                               "traces_per_key": SELECT_TRACES, "seed": SELECT_SEED}}
    t = time.perf_counter()
    run_scenarios(res)
    run_portability(res)
    res["total_runtime_s"] = round(time.perf_counter() - t, 1)
    save(res)
    plot_all(res)
    print_tables(res)


if __name__ == "__main__":
    main()
