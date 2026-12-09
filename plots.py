from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch
from countermeasures.countersteps import gen_shuffled_traces, run_cpa_attack_naive_slot, run_cpa_attack_best_of_slots, slot_index, MASK_IDX, MASKED_RESULT_IDX


from simulator.cpu_8085 import (
    ALU_OPS,
    TStateGranular8085SCA,
    hamming_distance,
    hamming_weight,
)


SECRET_KEY = 0x5C
TARGET_IDX = 16            # T3 of the ALU instruction
NUM_SAMPLES = 18           # 7 (MVI B) + 7 (MVI A) + 4 (ALU instruction)
NOISE_STD = 3.0            # Gaussian noise 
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
PHASES = [                                           
    (-0.5, 6.5, "MVI B", "tab:blue"),
    (6.5, 13.5, "MVI A", "tab:green"),
    (13.5, 17.5, "ALU instruction", "tab:red"),
]

rng = np.random.default_rng(SEED)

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
        # inside the loop: one count printed per panel, not just the last one
        print(label, sum(int(r) == int(s) for r, s in zip(recovered, secrets)), "/", n_secrets)
    axes[0].text(150, 120, "recovered = secret", rotation=45, fontsize=8, color="gray",
                 ha="center", va="top")
    fig.supxlabel("Secret key in register B")
    fig.supylabel("Best-scoring key guess")
    fig.suptitle(f"Recovered key vs secret key ({n_secrets} secret keys, N={n}, σ={NOISE_STD})")
    finish(fig, "07_recovered_vs_secret.png")

SHUFFLE_NS = [1, 2, 4, 8]

def _fast_naive_slot(tables, pts, traces, slot=0):
    idx = slot_index(slot)
    c = corr_cols(tables.hyp["add"][pts], traces[:, idx])
    return int(np.argmax(c))


def _fast_best_of_slots(tables, pts, traces, n_shuffle):
    best_guess, best_corr = 0, -1.0
    for slot in range(n_shuffle):
        c = corr_cols(tables.hyp["add"][pts], traces[:, slot_index(slot)])
        k = int(np.argmax(c))
        if c[k] > best_corr:
            best_corr, best_guess = c[k], k
    return best_guess


def plot_shuffle_success_rate(tables: Tables) -> None:
    """Naive fixed-slot attack: success rate vs traces, for several shuffle orders N."""
    from countermeasures.countersteps import gen_shuffled_traces, slot_index
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    local_rng = np.random.default_rng(SEED + 1)
    for N in SHUFFLE_NS:
        rates = []
        for n in TRACE_COUNTS:
            ok = 0
            for _ in range(SUCCESS_TRIALS):
                pts, traces = gen_shuffled_traces(TStateGranular8085SCA, SECRET_KEY, n, N, NOISE_STD, local_rng)
                ok += int(_fast_naive_slot(tables, pts, traces) == SECRET_KEY)
            rates.append(ok / SUCCESS_TRIALS)
        n90 = next((n for n, r in zip(TRACE_COUNTS, rates) if r >= 0.9), f">{TRACE_COUNTS[-1]}")
        ax.plot(TRACE_COUNTS, rates, marker="o", label=f"N={N}  (N90={n90})")
    ax.axhline(0.9, color="black", ls=":", lw=1)
    ax.set(xscale="log", xlabel="Number of traces", ylabel="Success rate",
           title=f"1-of-N shuffling: naive fixed-slot attack (ADD, σ={NOISE_STD})")
    ax.legend(title="shuffle order")
    finish(fig, "08_shuffle_naive.png")


def plot_shuffle_naive_vs_aware(tables: Tables, n: int = 1000, trials: int = 100) -> None:
    """Naive fixed-slot vs alignment-aware (best-of-slots) attacker, at a fixed
    trace budget, across shuffle orders."""
    from countermeasures.countersteps import gen_shuffled_traces, slot_index
    local_rng = np.random.default_rng(SEED + 2)
    naive_rates, aware_rates = [], []
    for N in SHUFFLE_NS:
        naive_ok = aware_ok = 0
        for _ in range(trials):
            pts, traces = gen_shuffled_traces(TStateGranular8085SCA, SECRET_KEY, n, N, NOISE_STD, local_rng)
            naive_ok += int(_fast_naive_slot(tables, pts, traces) == SECRET_KEY)
            aware_ok += int(_fast_best_of_slots(tables, pts, traces, N) == SECRET_KEY)
        naive_rates.append(naive_ok / trials)
        aware_rates.append(aware_ok / trials)

    fig, ax = plt.subplots(figsize=(7, 4.5), layout="constrained")
    width = 0.35
    x = np.arange(len(SHUFFLE_NS))
    ax.bar(x - width/2, naive_rates, width, label="naive (fixed slot)")
    ax.bar(x + width/2, aware_rates, width, label="alignment-aware (best of slots)")
    ax.set_xticks(x, [f"N={N}" for N in SHUFFLE_NS])
    ax.set(ylabel="Success rate", title=f"Naive vs alignment-aware attacker (N={n} traces, σ={NOISE_STD})")
    ax.legend()
    finish(fig, "09_shuffle_naive_vs_aware.png")

def _hw_only_table(op='add'):
    """HW(real result) only, per (plaintext, key) — this is what the masking
    attacks' hypothesis actually uses (no HD term), unlike tables.hyp which
    includes alpha*HW + beta*HD for the unmasked attacks elsewhere."""
    _, func, alpha, _, _ = ALU_OPS[op]
    return np.array([[alpha * hamming_weight(func(pt, k) & 0xFF) for k in range(256)] for pt in range(256)])


def plot_masking_success_rate(tables: Tables) -> None:
    """First-order (either share alone) vs second-order (combined) attack, success rate vs traces."""
    from countermeasures.countersteps import gen_masked_traces
    mask_counts = [200, 500, 1000, 2000, 5000, 10000, 20000, 40000]
    trials = 40
    HW_ONLY = _hw_only_table('add')   # built once, reused across every trial below

    def fast_first_order(pts, traces, idx):
        c = corr_cols(tables.hyp["add"][pts], traces[:, idx])
        return int(np.argmax(c))

    def fast_second_order(pts, traces, idx1=MASK_IDX, idx2=MASKED_RESULT_IDX):
        L1, L2 = traces[:, idx1], traces[:, idx2]
        combined = (L1 - L1.mean()) * (L2 - L2.mean())
        c = corr_cols(HW_ONLY[pts], combined)
        return int(np.argmax(np.abs(c)))

    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    local_rng = np.random.default_rng(SEED + 3)
    for label, attack_fn in [
        ("1st-order (mask share)", lambda pts, tr: fast_first_order(pts, tr, MASK_IDX)),
        ("1st-order (masked-result share)", lambda pts, tr: fast_first_order(pts, tr, MASKED_RESULT_IDX)),
        ("2nd-order (combined)", fast_second_order),
    ]:
        rates = []
        for n in mask_counts:
            ok = 0
            for _ in range(trials):
                pts, traces = gen_masked_traces(TStateGranular8085SCA, SECRET_KEY, n, NOISE_STD, local_rng)
                ok += int(attack_fn(pts, traces) == SECRET_KEY)
            rates.append(ok / trials)
        ax.plot(mask_counts, rates, marker="o", label=label)
    ax.set(xscale="log", xlabel="Number of traces", ylabel="Success rate",
           title=f"Boolean masking: 1st-order vs 2nd-order attack (ADD, σ={NOISE_STD})")
    ax.legend()
    finish(fig, "10_masking_order_comparison.png")

def rank_curve(model, mu, sd, make_set, key, n_traces=100):
    """Rank of the true key after 1..n_traces attack traces (MLP/CNN)."""
    Xa, pa, _ = make_set(n_traces, key=key)
    logP = np.log(model.predict((Xa - mu) / sd, verbose=0) + 1e-30)
    idx = pa[:, None] ^ np.arange(256)[None, :]
    L = np.take_along_axis(logP, idx, axis=1)
    cum = np.cumsum(L, axis=0)
    return (cum > cum[:, [key]]).sum(axis=1)

def plot_key_rank(curves, labels, n_traces, path=None, title=None):
    """curves: list of 2-D arrays (n_keys, n_traces), one per attack."""
    plt.figure(figsize=(5, 3.2))
    for c, lab in zip(curves, labels):
        plt.plot(range(1, n_traces + 1), np.mean(c, axis=0), label=lab)
    plt.xlabel("Number of attack traces")
    plt.ylabel("Average rank of true key")
    if title:
        plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    if path:
        plt.savefig(path)
    plt.show()    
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
    plot_shuffle_success_rate(tables)      
    plot_shuffle_naive_vs_aware(tables)    
    plot_masking_success_rate(tables)