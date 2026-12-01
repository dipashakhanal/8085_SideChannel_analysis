# %%
import numpy as np

def run_fixed_target_cpa(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    correlations = {}
    
    
    if target_sample_index >= trace_matrix.shape[1]:
        target_sample_index = trace_matrix.shape[1] - 1
        
    actual_power = trace_matrix[:, target_sample_index]
    
    for k_guess in range(256):
        hyp_power = []
        for pt in plaintexts:
            if operation_type == 'add':
                new_val = (pt + k_guess) & 0xFF
            elif operation_type == 'sub':
                new_val = (pt - k_guess) & 0xFF
            elif operation_type == 'ana':
                new_val = pt & k_guess
            else:
                raise ValueError(f"Unknown operation: {operation_type}")
                
            hw = bin(new_val).count('1')
            hd = bin(pt ^ new_val).count('1')
            hyp_power.append(hw + hd)
            
        hyp_power = np.array(hyp_power, dtype=float)
        
        if np.std(hyp_power) == 0 or np.std(actual_power) == 0:
            corr = 0.0
        else:
            corr_matrix = np.corrcoef(hyp_power, actual_power)
            corr = corr_matrix[0, 1]
            if np.isnan(corr):
                corr = 0.0
                
        correlations[k_guess] = abs(corr)
        
    
    sorted_guesses = sorted(correlations.items(), key=lambda x: x[1], reverse=True)
    return sorted_guesses


def run_cpa_attack(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    
    best_guess = None
    max_corr = 0.0
    
    actual_power_column = trace_matrix[:, target_sample_index]

    for k_guess in range(256):
        hyp_power = []
        for pt in plaintexts:
            # 1. Calculate instruction-specific result
            if operation_type == 'add':
                new_val = (pt + k_guess) & 0xFF
            elif operation_type == 'sub':
                new_val = (pt - k_guess) & 0xFF
            elif operation_type == 'ana':
                new_val = pt & k_guess
            else:
                raise ValueError(f"Unknown operation: {operation_type}")
                
            # 2. Apply transition leakage model (HW of result + HD from input plaintext)
            hw = bin(new_val).count('1')
            hd = bin(pt ^ new_val).count('1')
            hyp_power.append(hw + hd)
            
        hyp_power = np.array(hyp_power, dtype=float)
        
        # Guard against zero variance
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

# %% [markdown]
#   sort guesses Sort keys by correlation descending (excluding dummy 0x00 artifact checks if needed) 
#   run_cpa_attack Performs a correlation power analysis attack across all 256 possible key bytes,
#   supporting operation-aware transition leakage models (add, sub, ana).
#     

# %%
def run_cpa_attack(plaintexts, trace_matrix, target_sample_index, operation_type='add'):
    best_guess = None
    max_corr = -1.0
    
    # Safe boundary check: if trace matrix is smaller than target index, use the last available column
    if target_sample_index >= trace_matrix.shape[1]:
        target_sample_index = trace_matrix.shape[1] - 1
    
    actual_power_column = trace_matrix[:, target_sample_index]

    for k_guess in range(256):
        hyp_power = []
        for pt in plaintexts:
            if operation_type == 'add':
                new_val = (pt + k_guess) & 0xFF
            elif operation_type == 'sub':
                new_val = (pt - k_guess) & 0xFF
            elif operation_type == 'ana':
                new_val = pt & k_guess
            else:
                raise ValueError(f"Unknown operation: {operation_type}")
                
            hw = bin(new_val).count('1')
            hd = bin(pt ^ new_val).count('1')
            hyp_power.append(hw + hd)
            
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

# %%
import numpy as np
from simulator.cpu_8085 import TStateGranular8085SCA, ALU_OPS
from attacks.cpa_engine import run_cpa_attack

secret_key = 0x5C
np.random.seed(42)
plaintexts = np.random.randint(0, 256, size=100, dtype=int)

print(f"Target Secret Key (True): 0x{secret_key:02X}")
cpu = TStateGranular8085SCA()

tests = [{'name': n.upper(), 'op': n} for n in ALU_OPS]
for t in tests:
    trace_matrix = []
    for pt in plaintexts:
        cpu.reset()
        cpu.mvi_b(secret_key)
        cpu.mvi_a(pt)
        cpu._alu(t['op'])
        trace_matrix.append(cpu.get_trace())
    rec_key, corr = run_cpa_attack(plaintexts, np.array(trace_matrix), 16, t['op'])
    print(f"{t['name']:<5} 0x{rec_key:02X}  {corr:.4f}  {'SUCCESS' if rec_key == secret_key else 'MISMATCH'}")

# %%

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from simulator.cpu_8085 import (
    ALU_OPS,
    TStateGranular8085SCA,
    hamming_distance,
    hamming_weight,
)

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
SECRET_KEY = 0x5C
TARGET_IDX = 16            # T3 of the ALU instruction
NUM_SAMPLES = 18           # 7 (MVI B) + 7 (MVI A) + 4 (ALU instruction)
NOISE_STD = 3.0            # Gaussian noise used for the "realistic" plots
SEED = 42

TRACE_COUNTS = [3, 5, 8, 12, 20, 35, 50, 100, 200]
SUCCESS_TRIALS = 200
RANK_TRIALS = 100

FIG_DIR = Path("figures")
DPI = 300
SHOW = True

OPS = list(ALU_OPS)                                  # add, sub, xra, ana, ora, mov
CONTROLS = ["inr_a", "dcr_a", "cma", "rlc"]          # key-independent instructions
# INR/DCR are ADD with a fixed operand (A+1, A-1 = A+0xFF), so the ADD hypothesis with that
# operand reproduces their leakage exactly: they are "constant-operand" controls, not null controls.
CONST_OPERAND = {"inr_a": 0x01, "dcr_a": 0xFF}
COLORS = dict(zip(OPS, plt.cm.tab10.colors))
PHASES = [                                           # (start, end, label, colour)
    (-0.5, 6.5, "MVI B", "tab:blue"),
    (6.5, 13.5, "MVI A", "tab:green"),
    (13.5, 17.5, "ALU instruction", "tab:red"),
]

rng = np.random.default_rng(SEED)


# --------------------------------------------------------------------------- #
# Data generation
# --------------------------------------------------------------------------- #
@dataclass
class Tables:
    """Precomputed lookups so the attacks can be vectorised."""
    traces: dict[str, np.ndarray]   # op -> (256, NUM_SAMPLES) noiseless trace per plaintext
    hyp: dict[str, np.ndarray]      # op -> (256, 256) hypothesis H[plaintext, key_guess]


def _clean_traces(op: str) -> np.ndarray:
    cpu = TStateGranular8085SCA()
    rows = []
    for pt in range(256):
        cpu.reset()
        cpu.mvi_b(SECRET_KEY)
        cpu.mvi_a(pt)
        cpu._alu(op)
        rows.append(cpu.get_trace())
    return np.array(rows)


def _hyp_table(op: str) -> np.ndarray:
    _, func, alpha, beta, _ = ALU_OPS[op]
    table = np.zeros((256, 256))
    for pt in range(256):
        for k in range(256):
            new = func(pt, k) & 0xFF
            table[pt, k] = alpha * hamming_weight(new) + beta * hamming_distance(pt, new)
    return table


def build_tables() -> Tables:
    return Tables(
        traces={op: _clean_traces(op) for op in OPS},
        hyp={op: _hyp_table(op) for op in OPS},
    )


def sample(tables: Tables, op: str, n: int, noise: float = 0.0):
    """Draw n random plaintexts and their (optionally noisy) traces."""
    pts = rng.integers(0, 256, n)
    traces = tables.traces[op][pts] + rng.normal(0, noise, (n, NUM_SAMPLES))
    return pts, traces


def corr_cols(A: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pearson correlation of each column of A (N, m) with y (N,). Returns (m,)."""
    Ac, yc = A - A.mean(0), y - y.mean()
    den = np.sqrt((Ac ** 2).sum(0) * (yc ** 2).sum())
    den[den == 0] = np.inf                    # constant column -> correlation 0
    return (Ac.T @ yc) / den


def attack(tables: Tables, op: str, n: int, noise: float) -> np.ndarray:
    """One CPA run at the target sample. Returns correlation for all 256 key guesses."""
    pts, traces = sample(tables, op, n, noise)
    return corr_cols(tables.hyp[op][pts], traces[:, TARGET_IDX])


# --------------------------------------------------------------------------- #
# Plot helpers
# --------------------------------------------------------------------------- #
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


def make_grid(rows: int, cols: int, **kwargs):
    fig, axes = plt.subplots(rows, cols, layout="constrained", **kwargs)
    return fig, np.atleast_1d(axes).ravel()


def finish(fig, filename: str) -> None:
    FIG_DIR.mkdir(exist_ok=True)
    fig.savefig(FIG_DIR / filename, dpi=DPI)
    if SHOW:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Labelling helpers
# --------------------------------------------------------------------------- #
PHASE_SHORT = {"MVI B": "MVI B", "MVI A": "MVI A", "ALU instruction": "ALU"}


def panel_title(ax, index: int, text: str) -> None:
    """Title with a panel letter, e.g. '(a) ADD'."""
    ax.set_title(f"({chr(97 + index)}) {text}")


def label_phases(ax, fontsize: int = 7) -> None:
    """Write the phase names (MVI B / MVI A / ALU) at the top of the shaded regions."""
    for lo, hi, label, colour in PHASES:
        x = lo + 1.0 if hi - lo < 6 else (lo + hi) / 2      # keep the ALU label clear of the peak
        ax.text(x, 0.97, PHASE_SHORT[label], transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=fontsize, color=colour, fontweight="bold")


def label_target(ax, fontsize: int = 7, y: float = 0.03, side: str = "right") -> None:
    """Label the dashed T3 line."""
    dx = 0.15 if side == "right" else -0.15
    ax.text(TARGET_IDX + dx, y, f"T3 (idx {TARGET_IDX})", transform=ax.get_xaxis_transform(),
            ha="left" if side == "right" else "right", va="bottom",
            fontsize=fontsize, color="red", rotation=90)


def tag_point(ax, x: float, y: float, text: str, colour: str, offset=(6, 6)) -> None:
    ax.scatter(x, y, color=colour, zorder=3, s=25)
    ax.annotate(text, (x, y), xytext=offset, textcoords="offset points",
                fontsize=8, color=colour, fontweight="bold")


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_traces(tables: Tables) -> None:
    fig, axes = make_grid(2, 3, figsize=(14, 7), sharex=True, sharey=True)
    for i, (ax, op) in enumerate(zip(axes, OPS)):
        _, noisy = sample(tables, op, 20, NOISE_STD)
        for lo, hi, _, colour in PHASES:
            ax.axvspan(lo, hi, color=colour, alpha=0.08, lw=0)
        ax.plot(noisy.T, color="gray", alpha=0.3, lw=0.8)
        ax.plot(tables.traces[op].mean(0), color="black", lw=2)
        ax.axvline(TARGET_IDX, color="red", ls="--", lw=1)
        panel_title(ax, i, op.upper())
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
    finish(fig, "01_tstate_traces.png")


def plot_corr_vs_key(tables: Tables, n: int = 100) -> None:
    complement = SECRET_KEY ^ 0xFF
    fig, axes = make_grid(2, 3, figsize=(14, 7), sharey=True)
    for i, (ax, op) in enumerate(zip(axes, OPS)):
        c = attack(tables, op, n, NOISE_STD)
        best = int(np.argmax(c))
        ax.plot(c, color="gray", lw=0.8)
        tag_point(ax, SECRET_KEY, c[SECRET_KEY], f"true 0x{SECRET_KEY:02X}", "green")
        if best != SECRET_KEY:
            tag_point(ax, best, c[best], f"best 0x{best:02X}", "red", offset=(6, -12))
        if op in ("xra", "mov"):       # exact negative mirror: HW(pt^~k) = 8 - HW(pt^k)
            tag_point(ax, complement, c[complement], f"~key 0x{complement:02X}",
                      "tab:orange", offset=(6, -12))
        panel_title(ax, i, f"{op.upper()}  (ρ = {c[SECRET_KEY]:.2f})")
        if i >= 3:
            ax.set_xlabel("Key guess")
    axes[0].set_ylim(-0.85, 1.0)             # headroom for the point labels
    fig.supylabel("Pearson correlation")
    fig.suptitle(f"CPA correlation vs key guess at T3 (N={n}, σ={NOISE_STD})")
    finish(fig, "02_corr_vs_key.png")


def plot_leakage_localisation(tables: Tables, n: int = 500) -> None:
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    curves = {}
    for op in OPS:
        pts, traces = sample(tables, op, n, NOISE_STD)
        curves[op] = corr_cols(traces, tables.hyp[op][pts, SECRET_KEY])
        ax.plot(curves[op], marker="o", ms=3, color=COLORS[op], label=op.upper())
    for lo, hi, _, colour in PHASES:
        ax.axvspan(lo, hi, color=colour, alpha=0.06, lw=0)
    ax.axvline(TARGET_IDX, color="red", ls="--", lw=1)
    label_phases(ax, fontsize=8)
    ax.text(TARGET_IDX + 0.15, 0.97, "T3", transform=ax.get_xaxis_transform(),
            ha="left", va="top", fontsize=8, color="red", fontweight="bold")

    # ANA also correlates with the MVI A samples, because its hypothesis contains HW(pt)
    j = 7 + int(np.argmax(curves["ana"][7:14]))
    ax.annotate("ANA: HW(pt) term\nleaks via MVI A", (j, curves["ana"][j]),
                xytext=(-95, 10), textcoords="offset points", fontsize=8, color=COLORS["ana"],
                arrowprops=dict(arrowstyle="->", color=COLORS["ana"], lw=0.8))
    ax.text(17.2, curves["add"][17], "write-back", va="center", fontsize=8, color="dimgray")
    ax.set_xlim(-0.5, 19.0)
    ax.set(xlabel="T-state index", ylabel="Correlation with correct-key hypothesis",
           title=f"Leakage localisation (N={n}, σ={NOISE_STD})")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0.0, 0.9))
    finish(fig, "03_leakage_localisation.png")


def plot_success_rate(tables: Tables) -> None:
    noise_levels = [1.0, 2 * NOISE_STD]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True, layout="constrained")
    for i, (ax, noise) in enumerate(zip(axes, noise_levels)):
        for op in OPS:
            rates = [
                np.mean([np.argmax(attack(tables, op, n, noise)) == SECRET_KEY
                         for _ in range(SUCCESS_TRIALS)])
                for n in TRACE_COUNTS
            ]
            n90 = next((n for n, r in zip(TRACE_COUNTS, rates) if r >= 0.9),
                       f">{TRACE_COUNTS[-1]}")
            ax.plot(TRACE_COUNTS, rates, marker="o", color=COLORS[op],
                    label=f"{op.upper()}  (N90 = {n90})")
        ax.axhline(0.9, color="black", ls=":", lw=1)
        ax.text(TRACE_COUNTS[0], 0.91, "90 % success", fontsize=8, va="bottom")
        ax.set(xscale="log", xlabel="Number of traces")
        panel_title(ax, i, f"Noise σ = {noise}")
        ax.legend(title="N90 = traces for ≥90 %", fontsize=8,
                  loc="center right" if i == 0 else "center left")
    axes[0].set_ylabel("Success rate")
    fig.suptitle(f"Key-recovery success rate ({SUCCESS_TRIALS} trials per point)")
    finish(fig, "04_success_rate.png")


def plot_key_rank(tables: Tables) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for op in OPS:
        ranks = []
        for n in TRACE_COUNTS:
            r = [int((c > c[SECRET_KEY]).sum())            # 0 = true key ranked first
                 for c in (attack(tables, op, n, NOISE_STD) for _ in range(RANK_TRIALS))]
            ranks.append(np.mean(r))
        ax.plot(TRACE_COUNTS, ranks, marker="o", color=COLORS[op], label=op.upper())
    ax.axhline(0, color="black", ls=":", lw=1)
    ax.text(TRACE_COUNTS[0], 0.06, "rank 0 = key recovered", fontsize=8, ha="left", va="bottom")
    ax.set(xscale="log", xlabel="Number of traces",
           ylabel="Mean rank of true key (0 = best)",
           title=f"Guessing entropy (σ={NOISE_STD})")
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(0, 150)
    ax.legend(ncol=3)
    finish(fig, "05_key_rank.png")


def plot_negative_control(tables: Tables, n: int = 100) -> None:
    """Key-independent instructions attacked with the ADD hypothesis: no peak expected."""
    cpu = TStateGranular8085SCA()
    fig, axes = make_grid(1, 4, figsize=(16, 3.8), sharey=True)
    for i, (ax, name) in enumerate(zip(axes, CONTROLS)):
        pts = rng.integers(0, 256, n)
        rows = []
        for pt in pts:
            cpu.reset()
            cpu.mvi_b(SECRET_KEY)
            cpu.mvi_a(pt)
            getattr(cpu, name)()
            rows.append(cpu.get_trace() + rng.normal(0, NOISE_STD, NUM_SAMPLES))
        c = corr_cols(tables.hyp["add"][pts], np.array(rows)[:, TARGET_IDX])
        ax.plot(c, color="gray", lw=0.8)
        ax.axvline(SECRET_KEY, color="green", ls="--", lw=1)
        ax.text(SECRET_KEY + 3, 0.03, f"0x{SECRET_KEY:02X}", transform=ax.get_xaxis_transform(),
                color="green", fontsize=8, va="bottom")
        if name in CONST_OPERAND:
            k = CONST_OPERAND[name]
            ax.axvline(k, color="red", ls=":", lw=1)
            ax.text(min(k + 4, 195), 0.97, f"= ADD 0x{k:02X}", transform=ax.get_xaxis_transform(),
                    color="red", fontsize=8, va="top")
        panel_title(ax, i, name.upper())
    fig.supxlabel("Key guess")
    fig.supylabel("Correlation")
    fig.suptitle("Negative control: key-independent instructions vs ADD hypothesis")
    finish(fig, "06_negative_control.png")


def plot_recovered_vs_secret(tables: Tables, n: int = 200, n_secrets: int = 24) -> None:
    """Recovered key vs secret key. ADD must follow the diagonal; controls must not."""
    secrets = np.sort(rng.choice(256, n_secrets, replace=False))
    cpu = TStateGranular8085SCA()
    runs = {"ADD (positive control)": lambda c: c._alu("add")}
    runs.update({name.upper(): getattr(TStateGranular8085SCA, name) for name in CONTROLS})

    fig, axes = make_grid(1, len(runs), figsize=(17, 3.8), sharex=True, sharey=True)
    for i, (ax, (label, run)) in enumerate(zip(axes, runs.items())):
        recovered = []
        for secret in secrets:
            pts = rng.integers(0, 256, n)
            rows = []
            for pt in pts:
                cpu.reset()
                cpu.mvi_b(int(secret))
                cpu.mvi_a(int(pt))
                run(cpu)
                rows.append(cpu.get_trace() + rng.normal(0, NOISE_STD, NUM_SAMPLES))
            c = corr_cols(tables.hyp["add"][pts], np.array(rows)[:, TARGET_IDX])
            recovered.append(int(np.argmax(c)))
        ax.plot([0, 255], [0, 255], color="gray", ls="--", lw=1)
        ax.scatter(secrets, recovered, s=18, color="tab:blue" if i == 0 else "tab:red", zorder=3)
        ax.set_xlim(-8, 263)
        ax.set_ylim(-8, 263)
        panel_title(ax, i, label)
    axes[0].text(150, 120, "recovered = secret", rotation=45, fontsize=8, color="gray",
                 ha="center", va="top")
    fig.supxlabel("Secret key in register B")
    fig.supylabel("Best-scoring key guess")
    fig.suptitle(f"Recovered key vs secret key ({n_secrets} secret keys, N={n}, σ={NOISE_STD})")
    finish(fig, "07_recovered_vs_secret.png")
    print(label, sum(int(r) == int(s) for r, s in zip(recovered, secrets)), "/", n_secrets)

# --------------------------------------------------------------------------- #
def main() -> None:
    apply_style()
    tables = build_tables()
    plot_traces(tables)
    plot_corr_vs_key(tables)
    plot_leakage_localisation(tables)
    plot_success_rate(tables)
    plot_key_rank(tables)
    plot_negative_control(tables)
    plot_recovered_vs_secret(tables)


if __name__ == "__main__":
    main()


# %%
import numpy as np
from simulator.cpu_8085 import TStateGranular8085SCA, ALU_OPS
from attacks.cpa_engine import run_cpa_attack

# Make sure 'adc' exists, reusing the add arithmetic
if 'adc' not in ALU_OPS:
    ALU_OPS['adc'] = (0x88, lambda a, b: (a + b) & 0xFF, 1, 1, 1.5)

secret_key = 0x5C
np.random.seed(42)
plaintexts = np.random.randint(0, 256, size=100, dtype=int)
cpu = TStateGranular8085SCA()

def build_traces(carry_in):
    traces = []
    for pt in plaintexts:
        cpu.reset()
        cpu.mvi_b(secret_key)
        cpu.mvi_a(pt)
        cpu._alu('adc', carry_in=carry_in)   # simulator: what ACTUALLY happens on-chip
        traces.append(cpu.get_trace())
    return np.array(traces)

print("Attacker always assumes ADD-style hypothesis (pt + k), unaware of any carry.\n")

for carry_in, label in [(0, "No hidden carry (ADC == ADD)"),
                         (1, "Hidden carry_in=1 (attacker unaware)")]:
    traces = build_traces(carry_in)
    # attacker hypothesizes 'add' regardless of what's really happening
    rec_key, corr = run_cpa_attack(plaintexts, traces, target_sample_index=16,
                                    operation_type='add')
    status = "SUCCESS" if rec_key == secret_key else "MISMATCH"
    print(f"{label:<38} recovered 0x{rec_key:02X}  corr {corr:.4f}  {status}")

# %%
for secret in [0x01, 0x5C, 0x7F, 0xFE, 0xFF]:
    traces = []
    for pt in plaintexts:
        cpu.reset(); cpu.mvi_b(secret); cpu.mvi_a(pt)
        cpu._alu('adc', carry_in=1)
        traces.append(cpu.get_trace())
    rec, corr = run_cpa_attack(plaintexts, np.array(traces), 16, 'add')
    print(f"secret=0x{secret:02X}  recovered=0x{rec:02X}  "
          f"offset={(rec - secret) & 0xFF}  corr={corr:.4f}")


