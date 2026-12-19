"""Simulated 8085 T-state traces for six ALU instructions (plots/tstate_traces.png).

Run from the repository root:  python plots.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from simulator.cpu_8085 import ALU_OPS, TStateGranular8085SCA

SECRET_KEY = 0x5C
TARGET_IDX = 16            # T3 of the ALU instruction
NUM_SAMPLES = 18           # 7 (MVI A) + 7 (MVI B) + 4 (ALU instruction)
NOISE_STD = 3.0            # Gaussian noise
SEED = 42

FIG_DIR = Path(__file__).resolve().parent / "plots"
DPI = 300

# ADC with carry 0 is identical to ADD, so it is left out here; the carry-1 case
# is tested separately in the notebook.
OPS = [op for op in ALU_OPS if op != "adc"]        # add, sub, xra, ana, ora, mov
PHASES = [
    (-0.5, 6.5, "MVI A", "tab:green"),
    (6.5, 13.5, "MVI B", "tab:blue"),
    (13.5, 17.5, "ALU instruction", "tab:red"),
]
PHASE_SHORT = {"MVI A": "MVI A", "MVI B": "MVI B", "ALU instruction": "ALU"}

rng = np.random.default_rng(SEED)


def clean_traces(op: str) -> np.ndarray:
    """Noiseless trace of MVI A,pt / MVI B,key / <op> for every plaintext, shape (256, 18)."""
    cpu = TStateGranular8085SCA()
    rows = []
    for pt in range(256):
        cpu.reset()
        cpu.mvi_a(pt)
        cpu.mvi_b(SECRET_KEY)
        cpu._alu(op)
        rows.append(cpu.get_trace())
    return np.array(rows)


def apply_style() -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.3,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "figure.dpi": 100,
    })


def label_phases(ax, fontsize: int = 7) -> None:
    """Write the phase names (MVI A / MVI B / ALU) at the top of the shaded regions."""
    for lo, hi, label, colour in PHASES:
        x = lo + 1.0 if hi - lo < 6 else (lo + hi) / 2      # keep the ALU label clear of the peak
        ax.text(x, 0.97, PHASE_SHORT[label], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=fontsize, color=colour, fontweight="bold")


def label_target(ax, fontsize: int = 7, y: float = 0.03) -> None:
    """Label the dashed T3 line."""
    ax.text(TARGET_IDX + 0.15, y, f"T3 (idx {TARGET_IDX})", transform=ax.get_xaxis_transform(),
            ha="left", va="bottom", fontsize=fontsize, color="red", rotation=90)


def plot_traces(show: bool = False) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7), sharex=True, sharey=True, layout="constrained")
    for i, (ax, op) in enumerate(zip(axes.ravel(), OPS)):
        clean = clean_traces(op)
        pts = rng.integers(0, 256, 20)
        noisy = clean[pts] + rng.normal(0, NOISE_STD, (20, NUM_SAMPLES))
        for lo, hi, _, colour in PHASES:
            ax.axvspan(lo, hi, color=colour, alpha=0.08, lw=0)
        ax.plot(noisy.T, color="gray", alpha=0.3, lw=0.8)
        ax.plot(clean.mean(0), color="black", lw=2)
        ax.axvline(TARGET_IDX, color="red", ls="--", lw=1)
        ax.set_title(f"({chr(97 + i)}) {op.upper()}")
        label_phases(ax)
        label_target(ax)
        if i >= 3:
            ax.set_xlabel("T-state index")

    handles = [Patch(color=c, alpha=0.25, label=lbl) for _, _, lbl, c in PHASES]
    handles += [
        plt.Line2D([], [], color="gray", alpha=0.6, label=f"Noisy traces (σ={NOISE_STD})"),
        plt.Line2D([], [], color="black", lw=2, label="Mean (noiseless)"),
        plt.Line2D([], [], color="red", ls="--", label=f"Target sample (idx {TARGET_IDX})"),
    ]
    fig.legend(handles=handles, loc="outside lower center", ncol=6)
    fig.supylabel("Simulated power")
    fig.suptitle("Simulated 8085 T-state power traces")

    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / "tstate_traces.png", dpi=DPI)
    if show:
        plt.show()
    plt.close(fig)


def main(show: bool = False) -> None:
    apply_style()
    plot_traces(show)


if __name__ == "__main__":
    main()
