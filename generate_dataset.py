"""
generate_dataset.py

Generate N=2000 synthetic single-cell ERK trajectories from the EGFR cascade
ODE model under five stimulation protocols. Saves a parquet file plus
diagnostic figures.
"""

import os
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from tqdm import tqdm

from EGFR_cascade_model import (
    EGFR_CASCADE_Model,
    integrator,
    Pulse_pos_array,
    input_fun,
    Tanh_fun,
    Degrade_position,
)

# ---------------- Config ----------------
np.random.seed(42)

OUT_PARQUET = "synthetic_erk_dataset.parquet"
FIG_DIR = "figures"

N_CELLS = 2000
T = 10800            # total seconds (3 h)
H = 0.1              # ODE timestep
PTS = int(T / H)     # 108000 raw points
SUB_STRIDE = 600     # 1 frame / minute
N_TPTS = PTS // SUB_STRIDE  # 180

LEAVE_INIT_SPKS = 3
PULSE_START_BIAS = 100
PULSE_LEN_MIN = 3
PULSE_REPEAT = 30

PROTOCOLS = ["3_3", "3_10", "3_20", "3_60", "random"]
NAMED_BLANKS = {"3_3": 3, "3_10": 10, "3_20": 20, "3_60": 60}

ON_OPTS_MIN = np.array([1, 2, 3, 5, 10])
OFF_OPTS_MIN = np.array([1, 3, 5, 10, 20, 60])

X0 = [0, 0.3, 0, 0, 0.1, 0, 0, 0, 0, 0, 1, 1, 0.05]

# State order returned by integrator -> column names
# A=EGFRp B=RGa C=EGFEGFRp D=EGFEGFR E=N2a F=Ras_a G=Raf_a H=MEK_a
# I=ERK_a J=NFB_a K=dusp L=DUSP M=AKTa
STATE_COLS = [
    "egfrp", "rga", "egfegfrp", "egfegfr", "n2a",
    "ras_a", "raf_a", "mek_a", "erk", "nfb_a",
    "dusp", "dusp_caps", "akta",
]
ERK_IDX = 8  # column index of ERK_a in state vector


# ---------------- Input builders ----------------
def build_named_input(blank_min):
    spklst = Pulse_pos_array(
        PULSE_START_BIAS,
        PULSE_LEN_MIN * 60,
        blank_min * 60,
        PULSE_REPEAT,
    )
    spklst = np.asarray(spklst) / H
    Inp = np.zeros(PTS)
    for i in range(PTS):
        Inp[i] = input_fun(i, spklst)
    return Inp


def build_random_input(rng):
    """Alternating on/off blocks at H=0.1s resolution. Start with on-block.

    Block durations sampled (in minutes) from discrete uniform sets;
    truncate final block to fit PTS. Returns the H-resolution binary array
    (0/1) plus the sampled durations (full sampled values, not truncated).
    """
    arr = np.zeros(PTS, dtype=np.float64)
    on_blocks = []
    off_blocks = []
    pos = 0
    on = True
    while pos < PTS:
        if on:
            dur_min = int(rng.choice(ON_OPTS_MIN))
            on_blocks.append(dur_min)
        else:
            dur_min = int(rng.choice(OFF_OPTS_MIN))
            off_blocks.append(dur_min)
        steps = int(dur_min * 60 / H)
        end = min(pos + steps, PTS)
        if on:
            arr[pos:end] = 1.0
        pos = end
        on = not on
    return arr, on_blocks, off_blocks


# ---------------- Per-cell simulation ----------------
def simulate_one(cell_id, protocol, par_egfrt):
    # Per-cell deterministic noise: ODE uses np.random.normal on global state
    seed = 10_000 + cell_id
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    on_blocks, off_blocks = [], []
    if protocol == "random":
        Inp, on_blocks, off_blocks = build_random_input(rng)
    else:
        Inp = build_named_input(NAMED_BLANKS[protocol])

    deg = Degrade_position(Inp)
    deg_in = deg[LEAVE_INIT_SPKS:] if len(deg) > LEAVE_INIT_SPKS else np.array([], dtype=int)

    Y = integrator(X0, Inp, H, PTS, par_egfrt, deg_in)
    # Y: tuple of 13 ndarrays, each length PTS
    idxs = np.arange(0, PTS, SUB_STRIDE)
    states_sub = np.stack([np.asarray(y)[idxs] for y in Y], axis=0)  # (13, 180)
    inp_sub = (Inp[idxs] > 0).astype(np.int8)

    return {
        "cell_id": int(cell_id),
        "protocol": protocol,
        "par_egfrt": float(par_egfrt),
        "states": states_sub.astype(np.float64),
        "input": inp_sub,
        "on_blocks": on_blocks,
        "off_blocks": off_blocks,
    }


# ---------------- Assembly ----------------
def assign_protocols():
    a = []
    for i in range(N_CELLS):
        if i < 400:
            a.append("3_3")
        elif i < 800:
            a.append("3_10")
        elif i < 1200:
            a.append("3_20")
        elif i < 1600:
            a.append("3_60")
        else:
            a.append("random")
    return a


def results_to_dataframe(results):
    t_min = np.arange(N_TPTS, dtype=np.int32)
    frames = []
    for r in results:
        s = r["states"]
        d = {
            "cell_id": np.full(N_TPTS, r["cell_id"], dtype=np.int32),
            "t_min": t_min,
            "protocol": [r["protocol"]] * N_TPTS,
            "par_EGFRt": np.full(N_TPTS, r["par_egfrt"], dtype=np.float64),
            "erk": s[ERK_IDX].astype(np.float64),
            "input": r["input"].astype(np.int8),
        }
        for k, name in enumerate(STATE_COLS):
            if name == "erk":
                continue
            d[name] = s[k].astype(np.float64)
        frames.append(pd.DataFrame(d))
    df = pd.concat(frames, ignore_index=True)
    col_order = [
        "cell_id", "t_min", "protocol", "par_EGFRt", "erk", "input",
        "egfrp", "rga", "egfegfrp", "egfegfr", "n2a",
        "ras_a", "raf_a", "mek_a", "nfb_a",
        "dusp", "dusp_caps", "akta",
    ]
    return df[col_order]


# ---------------- Diagnostics ----------------
def make_plots(df, results, par_egfrt):
    os.makedirs(FIG_DIR, exist_ok=True)

    # 1. example cell per protocol: input + ERK
    fig, axs = plt.subplots(nrows=5, ncols=2, figsize=(12, 12),
                            dpi=120, sharex=True)
    for row, proto in enumerate(PROTOCOLS):
        sub = df[df["protocol"] == proto]
        first_cell = int(sub["cell_id"].iloc[0])
        c = sub[sub["cell_id"] == first_cell].sort_values("t_min")
        axs[row, 0].step(c["t_min"], c["input"], where="post", color="k")
        axs[row, 0].set_ylabel("input")
        axs[row, 0].set_title(f"{proto} — cell {first_cell} (input)")
        axs[row, 0].set_ylim(-0.1, 1.1)
        axs[row, 1].plot(c["t_min"], c["erk"], color="C2")
        axs[row, 1].set_ylabel("ERK")
        axs[row, 1].set_title(f"{proto} — cell {first_cell} (ERK)")
    axs[-1, 0].set_xlabel("t (min)")
    axs[-1, 1].set_xlabel("t (min)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "01_example_cells.png"))
    plt.close()

    # 2. mean ERK per cell, overlaid hist by protocol
    mean_erk = df.groupby(["cell_id", "protocol"], as_index=False)["erk"].mean()
    fig, ax = plt.subplots(figsize=(8, 5), dpi=120)
    for proto in PROTOCOLS:
        v = mean_erk[mean_erk["protocol"] == proto]["erk"].values
        ax.hist(v, bins=30, alpha=0.5, label=proto)
    ax.set_xlabel("mean ERK per cell")
    ax.set_ylabel("count")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "02_mean_erk_distribution.png"))
    plt.close()

    # 3. par_EGFRt distribution
    fig, ax = plt.subplots(figsize=(7, 4), dpi=120)
    ax.hist(par_egfrt, bins=40, color="C3")
    ax.set_xlabel("par_EGFRt")
    ax.set_ylabel("count")
    ax.set_title("par_EGFRt across cells")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "03_par_egfrt_distribution.png"))
    plt.close()

    # 4. ERK heatmap, 100 random cells per protocol
    pivot = df.pivot_table(index="cell_id", columns="t_min", values="erk")
    cell_proto = df.groupby("cell_id")["protocol"].first()
    fig, axs = plt.subplots(nrows=1, ncols=5, figsize=(22, 5), dpi=120)
    rng_plot = np.random.default_rng(0)
    for k, proto in enumerate(PROTOCOLS):
        cells = cell_proto[cell_proto == proto].index.values
        n = min(100, len(cells))
        sel = rng_plot.choice(cells, size=n, replace=False)
        mat = pivot.loc[sel].values
        im = axs[k].imshow(mat, aspect="auto", cmap="viridis",
                           vmin=0, vmax=1)
        axs[k].set_title(proto)
        axs[k].set_xlabel("t (min)")
        if k == 0:
            axs[k].set_ylabel("cell index")
        plt.colorbar(im, ax=axs[k], fraction=0.046)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "04_erk_heatmaps.png"))
    plt.close()

    # 5. random-protocol on/off block durations
    on_all, off_all = [], []
    for r in results:
        if r["protocol"] == "random":
            on_all.extend(r["on_blocks"])
            off_all.extend(r["off_blocks"])
    fig, axs = plt.subplots(nrows=1, ncols=2, figsize=(11, 4), dpi=120)
    on_c = Counter(on_all)
    off_c = Counter(off_all)
    on_keys = sorted(on_c.keys())
    off_keys = sorted(off_c.keys())
    axs[0].bar([str(k) for k in on_keys], [on_c[k] for k in on_keys], color="C0")
    axs[0].set_title(f"On-block durations (random protocol, n={len(on_all)})")
    axs[0].set_xlabel("minutes")
    axs[0].set_ylabel("count")
    axs[1].bar([str(k) for k in off_keys], [off_c[k] for k in off_keys], color="C1")
    axs[1].set_title(f"Off-block durations (random protocol, n={len(off_all)})")
    axs[1].set_xlabel("minutes")
    axs[1].set_ylabel("count")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "05_random_block_durations.png"))
    plt.close()


# ---------------- Main ----------------
def main():
    protocols = assign_protocols()
    par_egfrt = np.random.uniform(1.10, 1.30, size=N_CELLS)

    n_jobs = max(1, (os.cpu_count() or 2) - 1)
    print(f"Simulating {N_CELLS} cells on {n_jobs} workers...")

    results = Parallel(n_jobs=n_jobs)(
        delayed(simulate_one)(i, protocols[i], par_egfrt[i])
        for i in tqdm(range(N_CELLS), desc="cells")
    )

    df = results_to_dataframe(results)
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, OUT_PARQUET, compression="snappy")

    print()
    print(f"Saved {OUT_PARQUET}")
    print(f"Total cells: {N_CELLS}")
    print(f"Total rows: {len(df)}")
    print()
    print("Per-protocol summary:")
    print(f"{'protocol':<10} {'mean_ERK':>10} {'std_ERK':>10} {'frac_on':>10}")
    for proto in PROTOCOLS:
        sub = df[df["protocol"] == proto]
        print(f"{proto:<10} {sub['erk'].mean():>10.4f} "
              f"{sub['erk'].std():>10.4f} {sub['input'].mean():>10.4f}")

    make_plots(df, results, par_egfrt)
    print(f"\nFigures saved to {FIG_DIR}/")


if __name__ == "__main__":
    main()
