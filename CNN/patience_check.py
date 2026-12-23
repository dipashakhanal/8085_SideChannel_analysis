"""Is the masked CNN's 20k-vs-50k gap caused by early stopping?

In budget_seeds.json the CNN under masking has a lower guessing entropy when
profiled on 20k traces than on 50k. This retrains both sizes, with the same
data, seeds and network as experiments.py, well past the point where
PATIENCE = 15 stops.

A larger patience does not change the training path, only where it ends, so one
long run per (size, seed) gives the result for every patience: the attack is
evaluated on the best-validation-loss weights at the moment each patience would
have stopped. To show how much the result depends on which epoch is kept, the
attack is also evaluated after every epoch up to DENSE_UNTIL and every
EVAL_EVERY epochs after that.

--select also scores every evaluated epoch on a separate set of keys and traces,
never used for the reported numbers, and reports the attack at the epoch that
scores best there. This is an alternative to choosing the epoch by validation
loss that a profiling attacker could actually use.

Writes CNN/results/patience.json (or --out) only. Saved after every model, and a rerun
skips what is already there.

Usage, from the repository root:
    python CNN/patience_check.py                        # masking, 20k and 50k, seeds 0-4
    python CNN/patience_check.py --sizes 50000 --seeds 0
    python CNN/patience_check.py --table                # print the summary only
    python CNN/patience_check.py --seeds 1 --out x.json # separate file, to run seeds in parallel
    python CNN/patience_check.py --select --max-epochs 30 --out CNN/results/checkpoint_selection.json
    python CNN/patience_check.py --select --max-epochs 30 --scenario jitter+masking --sizes 50000 \
        --out CNN/results/checkpoint_selection_jitter_masking.json

The committed numbers were run with one TensorFlow thread
(TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1 OMP_NUM_THREADS=1). The
thread count changes the rounding and can change which epoch has the lowest
validation loss.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments as ex  # noqa: E402

dl = ex.dl
OUT_FILE = ex.SEED_FILE.with_name("patience.json")
SCENARIO = "masking"
PATIENCES = [15, 30, 60, 100]
MAX_EPOCHS = ex.EPOCHS
DENSE_UNTIL, EVAL_EVERY = 30, 5


def selection_sets(scn):
    return ex.selection_sets(scn)


def train(n, seed, sets, max_epochs, scn=SCENARIO, select=None):
    import tensorflow as tf
    from tensorflow import keras

    si = list(dl.SCENARIOS).index(scn)
    gp = np.random.default_rng(1000 + si + 100 * seed)          # as in experiments.py
    Xp, pp, kp = dl.make_traces(max(ex.PROF_SIZES), sigma=ex.SIGMA, gen=gp, **dl.SCENARIOS[scn])
    X, y = Xp[:n], (pp ^ kp)[:n]
    mu, sd = X.mean(), X.std() + 1e-9

    def prep(a):
        return ((a - mu) / sd)[..., None]

    tf.keras.utils.set_random_seed(seed)
    model = ex.build("CNN", X.shape[1])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")

    def attack():
        P = [model.predict(prep(Xa), batch_size=4096, verbose=0) for Xa, _, _ in sets]
        s = ex.summarise(np.array([dl.dl_ranks(p, pt, k, ex.CHECKPOINTS)
                                   for p, (_, pt, k) in zip(P, sets)]))
        return {"ge_at_max": s["ge"][-1], "n90": s["n90"]}

    def score(held_out):
        ge, nll = [], []
        for Xa, pt, k in held_out:
            p = model.predict(prep(Xa), batch_size=4096, verbose=0)
            ge.append(dl.dl_ranks(p, pt, k, [len(pt)])[0])
            nll.append(-np.log(p[np.arange(len(pt)), pt ^ k] + 1e-30).mean())
        return round(float(np.mean(ge)), 3), round(float(np.mean(nll)), 5)

    class Track(keras.callbacks.Callback):
        def __init__(self):
            super().__init__()
            self.best, self.best_epoch, self.best_weights = np.inf, 0, None
            self.patience, self.trajectory, self.history = {}, [], []

        def at_best(self, stopped):
            current = self.model.get_weights()
            self.model.set_weights(self.best_weights)
            out = dict(attack(), stopped_epoch=stopped, best_epoch=self.best_epoch,
                       val_loss=round(float(self.best), 4))
            self.model.set_weights(current)
            return out

        def on_epoch_end(self, epoch, logs=None):
            e = epoch + 1
            if logs["val_loss"] < self.best:
                self.best, self.best_epoch = logs["val_loss"], e
                self.best_weights = self.model.get_weights()
            for p in PATIENCES:
                if str(p) not in self.patience and e - self.best_epoch >= p:
                    self.patience[str(p)] = self.at_best(e)
            self.history.append([round(float(logs["loss"]), 4), round(float(logs["val_loss"]), 4)])
            if e <= DENSE_UNTIL or e % EVAL_EVERY == 0:
                point = dict(attack(), epoch=e)
                if select:      # mean rank, then mean log-likelihood of the true class as tie-break
                    point["select_ge"], point["select_nll"] = score(select)
                self.trajectory.append(point)

    track = Track()
    t = time.perf_counter()
    model.fit(prep(X), y, epochs=max_epochs, batch_size=ex.BATCH, validation_split=0.1,
              verbose=0, callbacks=[track])
    for p in PATIENCES:                                          # never triggered
        track.patience.setdefault(str(p), track.at_best(max_epochs))
    # "none": the best validation loss of the whole run, no early stopping
    track.patience["none"] = track.at_best(max_epochs)
    extra = {}
    if select:
        extra["selected"] = min(track.trajectory, key=lambda t: (t["select_ge"], t["select_nll"]))
    return {**extra, "patience": track.patience, "trajectory": track.trajectory,
            "loss_val_loss": track.history,
            "max_epochs": max_epochs, "seconds": round(time.perf_counter() - t)}


def table(out, sizes):
    for n in sizes:
        runs = [r["selected"] for r in out.get(str(n), {}).values() if "selected" in r]
        if runs:
            v = [r["ge_at_max"] for r in runs]
            print(f"held-out selection {n:>6d}: GE {np.mean(v):.2f} [{min(v):.2f}, {max(v):.2f}]  "
                  f"epochs {[r['epoch'] for r in runs]}  N90 {[r['n90'] for r in runs]}")
    print("\nGE at 5,000 attack traces: mean [min, max] over seeds")
    for p in [str(p) for p in PATIENCES] + ["none"]:
        row = f"patience {p:>4s}"
        for n in sizes:
            runs = out.get(str(n), {})
            v = [r["patience"][p]["ge_at_max"] for r in runs.values()]
            if v:
                n90 = sum(r["patience"][p]["n90"] is not None for r in runs.values())
                ep = np.median([r["patience"][p]["best_epoch"] for r in runs.values()])
                row += (f"  | {n:>6d}: {np.mean(v):6.2f} [{min(v):.2f}, {max(v):.2f}]"
                        f" N90 reached {n90}/{len(v)}, median best epoch {ep:.0f}")
        print(row)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", type=int, nargs="+", default=[20000, 50000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--scenario", default=SCENARIO, choices=list(dl.SCENARIOS))
    ap.add_argument("--select", action="store_true", help="choose the epoch on held-out keys")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--table", action="store_true", help="only print the summary")
    ap.add_argument("--out", type=Path, default=OUT_FILE)
    args = ap.parse_args()
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    if args.out == OUT_FILE and args.scenario != SCENARIO:
        ap.error("--scenario needs its own --out file")
    if not args.table:
        sets = ex.attack_sets(args.scenario)
        held_out = selection_sets(args.scenario) if args.select else None
        for seed in args.seeds:
            for n in args.sizes:
                cell = out.setdefault(str(n), {})
                if str(seed) in cell:
                    continue
                r = cell[str(seed)] = train(n, seed, sets, args.max_epochs, args.scenario, held_out)
                args.out.write_text(json.dumps(out, indent=1))
                print(f"seed {seed} {n:6d}: " + "  ".join(
                    f"p{p}: GE={v['ge_at_max']:.2f}@ep{v['best_epoch']}"
                    for p, v in r["patience"].items()) + f"  ({r['seconds']}s)", flush=True)
    table(out, args.sizes)


if __name__ == "__main__":
    main()
