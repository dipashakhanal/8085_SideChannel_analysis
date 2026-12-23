"""Confirmation run for the held-out epoch rule, on seeds and attack keys not used before.

The plan is in CNN/results/confirmation_protocol.md. Writes one JSON file per
call to --out and nothing else. A rerun skips what the file already holds.

    python CNN/confirm_selection.py --scenario masking --seed 5 --sizes 20000 50000 --out a.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import patience_check as pc

ex, dl = pc.ex, pc.dl
MAX_EPOCHS, ATTACK_SEED = 30, 2027


def new_attack_keys():
    """50 keys that are neither the original attack keys nor the selection keys."""
    used = set(ex.attack_keys()) | {k for _, _, k in pc.selection_sets("masking")}
    free = [k for k in range(256) if k not in used]
    return [int(k) for k in np.random.default_rng(ATTACK_SEED).choice(free, ex.N_KEYS, replace=False)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True, choices=["masking", "jitter+masking"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--sizes", type=int, nargs="+", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    held_out = pc.selection_sets(args.scenario)
    keys = new_attack_keys()
    ex.attack_keys = lambda: keys
    sets = ex.attack_sets(args.scenario, seed=ATTACK_SEED)
    for n in args.sizes:
        if str(n) not in out:
            out[str(n)] = pc.train(n, args.seed, sets, MAX_EPOCHS, args.scenario, held_out)
            args.out.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
