"""CPA vs MLP vs CNN under four scenarios: unprotected, jitter, masking, jitter + masking.

Runs every experiment of the paper and writes the figures to plots/ and the
numbers to CNN/results/results.json:

  1. Guessing entropy and success rate vs attack traces, averaged over 50 keys
  2. Profiling budget: MLP/CNN trained on 1k ... 50k traces
  3. Compute cost: training time and attack time
  4. Portability: train on one noise level / device, attack another
  5. CPA correlation per sample next to gradient saliency of the MLP and CNN

Usage, from the repository root:
    python CNN/experiments.py            # full run (about 30-40 min on a CPU)
    python CNN/experiments.py --quick    # smoke test (about 1 min)
    python CNN/experiments.py --plot     # redraw figures from results.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import attacks.dl_common as dl  # noqa: E402

FIG_DIR = ROOT / "plots"
RES_FILE = ROOT / "CNN" / "results" / "results.json"

SIGMA = 1.0
N_KEYS = 50
N_ATTACK = 5000
CHECKPOINTS = [1, 2, 3, 5, 7, 10, 15, 20, 30, 50, 70, 100, 150, 200, 300, 500,
               700, 1000, 1500, 2000, 3000, 5000]
PROF_SIZES = [1000, 2000, 5000, 10000, 20000, 50000]
EPOCHS, PATIENCE, BATCH = 150, 15, 256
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

    def __init__(self, kind, X, y, seed=0):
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
        t = time.perf_counter()
        hist = self.model.fit(self.prep(X), y, epochs=EPOCHS, batch_size=BATCH,
                              validation_split=0.1, verbose=0,
                              callbacks=[keras.callbacks.EarlyStopping(
                                  patience=PATIENCE, restore_best_weights=True)])
        self.train_time = time.perf_counter() - t
        self.epochs = len(hist.history["loss"])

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
        for kind in ("MLP", "CNN"):
            for n in PROF_SIZES:
                prof = Profiled(kind, Xp[:n], yp[:n])
                s = summarise(dl_curves(prof, sets))
                out["budget"][kind][str(n)] = {"n90": s["n90"], "ge_at_max": s["ge"][-1],
                                               "train_s": round(prof.train_time, 2), "epochs": prof.epochs}
                print(f"  {kind} {n:6d} traces: N90={s['n90']}  GE@{N_ATTACK}={s['ge'][-1]:.2f}"
                      f"  train {prof.train_time:.1f}s ({prof.epochs} ep)")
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
        for kind in ("MLP", "CNN"):
            prof = Profiled(kind, Xp, pp ^ kp)
            row = {a: summarise(dl_curves(prof, sets[a]))["n90"] for a in PORT_SETTINGS}
            out[kind][train_name] = row
            print(f"  {kind} trained on {train_name}: {row}")
    save(res)


# ------------------------------------------------------------------ figures
def fmt_n90(v):
    return f">{N_ATTACK}" if v is None else str(v)


def plot_all(res):
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.spines.top": False, "axes.spines.right": False})
    FIG_DIR.mkdir(exist_ok=True)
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

    # 2. profiling budget
    fig, axes = plt.subplots(1, len(scns), figsize=(4 * len(scns), 3.6), sharey=True,
                             layout="constrained")
    top = res["n_attack"] * 2
    for ax, scn in zip(axes, scns):
        S = res["scenarios"][scn]
        for kind in ("MLP", "CNN"):
            sizes = [int(n) for n in S["budget"][kind]]
            n90 = [S["budget"][kind][str(n)]["n90"] for n in sizes]
            y = [v if v is not None else top for v in n90]
            ax.plot(sizes, y, color=COLORS[kind], marker="o", label=kind)
            miss = [(s, top) for s, v in zip(sizes, n90) if v is None]
            if miss:
                ax.scatter(*zip(*miss), facecolors="white", edgecolors=COLORS[kind], s=50, zorder=3)
        for m, ls in [("CPA", "--"), ("CPA (blind)", ":")]:
            v = S["curves"][m]["n90"]
            if v is not None:
                ax.axhline(v, color=COLORS[m], ls=ls, label=f"{m} (no profiling)")
        ax.axhline(top, color="gray", lw=0.6)
        ax.set(xscale="log", yscale="log", title=scn, xlabel="Profiling traces")
        ax.legend(fontsize=7)
    axes[0].set_ylabel(f"Attack traces for 90 % success\n(hollow = not reached in {res['n_attack']})")
    fig.savefig(FIG_DIR / "profiling_budget.png", dpi=300)
    plt.close(fig)

    # 3. portability
    P = res["portability"]
    names = P["settings"]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained",
                             gridspec_kw={"width_ratios": [4, 4, 1.4]})
    for ax, kind in zip(axes[:2], ("MLP", "CNN")):
        M = np.array([[P[kind][t][a] if P[kind][t][a] is not None else np.nan for a in names] for t in names],
                     float)
        ax.imshow(np.log10(np.nan_to_num(M, nan=top)), cmap="viridis_r", vmin=0, vmax=np.log10(top))
        for i in range(len(names)):
            for j in range(len(names)):
                v = P[kind][names[i]][names[j]]
                ax.text(j, i, fmt_n90(v), ha="center", va="center",
                        color="white" if v is None or v > 100 else "black", fontsize=9)
        ax.set_xticks(range(len(names)), names, rotation=20)
        ax.set_yticks(range(len(names)), names)
        ax.set(xlabel="Attacked setting", ylabel="Profiled on", title=f"{kind}: N90")
        ax.grid(False)
    cpa = [P["CPA"][a] for a in names]
    axes[2].imshow(np.log10([[v if v is not None else top] for v in cpa]), cmap="viridis_r",
                   vmin=0, vmax=np.log10(top))
    for i, v in enumerate(cpa):
        axes[2].text(0, i, fmt_n90(v), ha="center", va="center", color="black", fontsize=9)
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
    global N_KEYS, N_ATTACK, CHECKPOINTS, PROF_SIZES, EPOCHS, SAL_TRACES
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="small smoke test")
    ap.add_argument("--plot", action="store_true", help="only redraw figures from results.json")
    args = ap.parse_args()
    if args.plot:
        res = json.loads(RES_FILE.read_text())
        plot_all(res)
        print_tables(res)
        return
    if args.quick:
        N_KEYS, N_ATTACK, EPOCHS, SAL_TRACES = 4, 300, 5, 200
        CHECKPOINTS = [c for c in CHECKPOINTS if c <= N_ATTACK]
        PROF_SIZES = [1000, 3000]
        PORT_SETTINGS.pop("A, σ=0.5")
        PORT_SETTINGS.pop("A, σ=2")
    res = {"sigma": SIGMA, "n_keys": N_KEYS, "n_attack": N_ATTACK, "checkpoints": CHECKPOINTS,
           "prof_sizes": PROF_SIZES, "epochs_max": EPOCHS, "patience": PATIENCE}
    t = time.perf_counter()
    run_scenarios(res)
    run_portability(res)
    res["total_runtime_s"] = round(time.perf_counter() - t, 1)
    save(res)
    plot_all(res)
    print_tables(res)


if __name__ == "__main__":
    main()
