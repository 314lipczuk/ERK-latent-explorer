"""
run_batch.py

Run trajectory_vae, seq2seq_vae, and latent_ode_vae sequentially for
multiple latent-dimension settings, exporting each run as a static HTML
file for morning review.

Usage:
    python run_batch.py                      # batch: 300 epochs, k=[2,4,8]
    python run_batch.py --n_epochs 2         # quick smoke-test
    python run_batch.py --n_epochs 2 --k 2 4 # specific k values

Outputs go to: html_exports/<notebook>_k<K>_ep<N>.html
Checkpoints go to: checkpoints/<notebook>_k<K>_best.pt
"""

import argparse
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

NOTEBOOKS = ["trajectory_vae.py", "seq2seq_vae.py", "latent_ode_vae.py"]
DEFAULT_K_LATENT = [2, 4, 8]
DEFAULT_N_EPOCHS = 300
OUT_DIR = Path("html_exports")

# uvx --with injects extra packages into marimo's temp env
MARIMO_CMD = [
    "uvx",
    "--with", "numpy",
    "--with", "pandas",
    "--with", "pyarrow",
    "--with", "torch",
    "--with", "scikit-learn",
    "--with", "matplotlib",
    "--with", "seaborn",
    "--with", "torchdiffeq",
    "--with", "joblib",
    "marimo",
]


def run_export(marimo_cmd: list[str], notebook: str,
               k_latent: int, n_epochs: int) -> bool:
    stem = Path(notebook).stem
    out_path = OUT_DIR / f"{stem}_k{k_latent}_ep{n_epochs}.html"

    cmd = [
        *marimo_cmd,
        "export", "html", notebook,
        "-o", str(out_path),
        "--",
        "--k_latent", str(k_latent),
        "--n_epochs", str(n_epochs),
    ]

    tag = f"{stem} k={k_latent} ep={n_epochs}"
    print(f"\n{'='*60}")
    print(f"[{datetime.now():%H:%M:%S}]  START  {tag}")
    print(f"  cmd: {' '.join(cmd)}")
    print(f"  out: {out_path}")
    print(f"{'='*60}", flush=True)

    t0 = time.time()
    result = subprocess.run(cmd, cwd=Path(__file__).parent)
    elapsed = time.time() - t0

    ok = result.returncode == 0
    status = "OK" if ok else f"FAILED (rc={result.returncode})"
    print(f"\n[{datetime.now():%H:%M:%S}]  {status}  {tag}  ({elapsed/60:.1f} min)",
          flush=True)
    return ok


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=DEFAULT_N_EPOCHS)
    parser.add_argument("--k", type=int, nargs="+", default=DEFAULT_K_LATENT,
                        dest="k_latent_list")
    parser.add_argument("--notebooks", nargs="+", default=NOTEBOOKS,
                        help="subset of notebooks to run")
    args = parser.parse_args()

    OUT_DIR.mkdir(exist_ok=True)

    marimo_cmd = MARIMO_CMD
    print(f"marimo: {' '.join(marimo_cmd)}")

    runs = [
        (nb, k, args.n_epochs)
        for nb in args.notebooks
        for k in args.k_latent_list
    ]

    total = len(runs)
    print(f"\nbatch run: {total} jobs  "
          f"({len(args.notebooks)} notebooks × {len(args.k_latent_list)} k values, "
          f"{args.n_epochs} epochs each)")
    print(f"Notebooks : {args.notebooks}")
    print(f"K_LATENT  : {args.k_latent_list}")
    print(f"N_EPOCHS  : {args.n_epochs}")
    print(f"Output    : {OUT_DIR.resolve()}/")

    results = {}
    for i, (nb, k, ep) in enumerate(runs, 1):
        print(f"\n--- Job {i}/{total} ---")
        ok = run_export(marimo_cmd, nb, k, ep)
        results[(nb, k, ep)] = ok

    print(f"\n\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    for (nb, k, ep), ok in results.items():
        sym = "+" if ok else "x"
        stem = Path(nb).stem
        print(f"  [{sym}]  {stem}_k{k}_ep{ep}.html")

    failed = [r for r, ok in results.items() if not ok]
    if failed:
        print(f"\n{len(failed)} job(s) failed.")
        sys.exit(1)
    else:
        print(f"\nAll {total} jobs completed successfully.")


if __name__ == "__main__":
    main()
