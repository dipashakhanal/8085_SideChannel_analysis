"""Does the epoch rule still work when its traces are counted in the profiling budget?

The main experiments choose the training epoch on 40,000 traces that come on top
of the profiling budget. Here a budget of n traces pays for everything: 80 %
train the network and 20 % (20 fixed keys, n / 100 traces each) choose the epoch
by the same score. Plan and pass conditions: CNN/results/in_budget_protocol.md.

Writes CNN/results/in_budget.json only. Saved after every model, and a rerun
skips what is already there.

    python CNN/in_budget_check.py --jobs 4       # about an hour on 4 cores
    python CNN/in_budget_check.py --table        # print the comparison only
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as ex  # noqa: E402

dl = ex.dl
OUT_FILE = ex.SEED_FILE.with_name("in_budget.json")
SELECT_SHARE = 0.2
SEEDS = range(5)
_SETS = {}


def profiling_set(scn, n, seed):
    """n traces in total: random keys for training, 20 fixed keys to choose the epoch."""
    si = list(dl.SCENARIOS).index(scn)
    gp = np.random.default_rng(1000 + si + 100 * seed)           # as in the main sweep
    X, p, k = dl.make_traces(max(ex.PROF_SIZES), sigma=ex.SIGMA, gen=gp, **dl.SCENARIOS[scn])
    per_key = round(n * SELECT_SHARE / ex.SELECT_KEYS)
    n_train = n - per_key * ex.SELECT_KEYS
    gs = np.random.default_rng(50000 + si + 100 * seed)          # new keys and traces per seed
    keys = [int(v) for v in gs.integers(0, 256, ex.SELECT_KEYS)]
    held_out = [dl.make_traces(per_key, key=key, sigma=ex.SIGMA, gen=gs, **dl.SCENARIOS[scn])[:2] + (key,)
                for key in keys]
    return X[:n_train], (p ^ k)[:n_train], held_out


def train(kind, X, y, held_out, seed):
    """ex.Profiled without the 10 % validation split, which nothing uses here."""
    import tensorflow as tf
    from tensorflow import keras
    net = object.__new__(ex.Profiled)
    net.kind = kind
    if kind == "MLP":
        net.mu, net.sd = X.mean(0), X.std(0) + 1e-9
    else:
        net.mu, net.sd = X.mean(), X.std() + 1e-9
    tf.keras.utils.set_random_seed(seed)
    net.model = ex.build(kind, X.shape[1])
    net.model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
    Xh = np.concatenate([Xa for Xa, _, _ in held_out])
    best = {"score": (np.inf, np.inf), "epoch": 0, "weights": None}

    def select(epoch, logs):
        e = epoch + 1
        score = net.score(Xh, held_out)
        if score < best["score"]:
            best.update(score=score, epoch=e, weights=net.model.get_weights())
        elif e >= ex.MIN_EPOCHS and e - best["epoch"] >= ex.PATIENCE:
            net.model.stop_training = True

    net.model.fit(net.prep(X), y, epochs=ex.EPOCHS, batch_size=ex.BATCH, verbose=0,
                  callbacks=[keras.callbacks.LambdaCallback(on_epoch_end=select)])
    net.model.set_weights(best["weights"])
    net.best_epoch = best["epoch"]
    return net


def run_cell(scn, kind, n, seed):
    if scn not in _SETS:
        _SETS[scn] = ex.attack_sets(scn)
    net = train(kind, *profiling_set(scn, n, seed), seed)
    s = ex.summarise(ex.dl_curves(net, _SETS[scn]))
    return {"n90": s["n90"], "ge_at_max": s["ge"][-1], "best_epoch": net.best_epoch}


def table(out):
    files = {"old rule": ex.SEED_FILE.parent / "old_rule" / "budget_seeds.json", "+40k": ex.SEED_FILE}
    runs = {name: json.loads(f.read_text()) for name, f in files.items()} | {"in budget": out}
    for scn in dl.SCENARIOS:
        for kind in ("MLP", "CNN"):
            for n in ex.PROF_SIZES:
                row = f"{scn:15s} {kind} {n:6d}"
                for name, r in runs.items():
                    cell = list(r.get(scn, {}).get(kind, {}).get(str(n), {}).values())
                    if cell:
                        ge = [c["ge_at_max"] for c in cell]
                        n90 = [c["n90"] or float("inf") for c in cell]
                        row += (f" | {name}: GE {statistics.median(ge):6.2f} [{min(ge):.2f}, {max(ge):.2f}]"
                                f" N90 {statistics.median(n90):g} ({sum(v < 1e9 for v in n90)}/{len(cell)})")
                print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--table", action="store_true")
    args = ap.parse_args()
    out = json.loads(OUT_FILE.read_text()) if OUT_FILE.exists() else {}
    if not args.table:
        todo = [(scn, kind, n, seed) for n in reversed(ex.PROF_SIZES) for seed in SEEDS
                for scn in dl.SCENARIOS for kind in ("CNN", "MLP")
                if str(seed) not in out.get(scn, {}).get(kind, {}).get(str(n), {})]
        with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(run_cell, *t): t for t in todo}
            for f in as_completed(futures):
                scn, kind, n, seed = futures[f]
                cell = out.setdefault(scn, {}).setdefault(kind, {}).setdefault(str(n), {})
                cell[str(seed)] = r = f.result()
                print(f"seed {seed} {scn:15s} {kind} {n:6d}: N90={r['n90']} GE={r['ge_at_max']:.2f} "
                      f"kept {r['best_epoch']}", flush=True)
                OUT_FILE.write_text(json.dumps(out, indent=1, sort_keys=True))
    table(out)


if __name__ == "__main__":
    main()
