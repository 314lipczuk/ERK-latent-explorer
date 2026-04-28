# Latent Explorer — VAE models for single-cell ERK trajectories

Marimo notebooks implementing three VAE architectures trained on synthetic
single-cell ERK signalling data generated from an EGFR cascade ODE model.

`html_exports` show the original results I presented during the meeting.
Below are listed steps for a full reproduction.

## Log

Since the meeting I attempted one more architectural change in the `trajectory_vae.py` notebook - a more advanced version of teacher forcing; This one has also failed to produce satisfactory results, but the failure mode is different than before. 

## Notebooks

| File | Description |
|------|-------------|
| `trajectory_vae.py` | LSTM-based trajectory VAE |
| `seq2seq_vae.py` | Per-timestep latent VAE |
| `latent_ode_vae.py` | uncommitted, work in progress; Based on Latent ODE VAE (Rubanova et al. 2019) |
| `generate_dataset.py` | Generate the synthetic ERK dataset (outputs `synthetic_erk_dataset.parquet`) |
| `EGFR_cascade_model.py` | EGFR cascade ODE model used by the dataset generator |

## Setup

Requires Python ≥ 3.11. Install with [uv](https://github.com/astral-sh/uv):

```bash
uv sync
```

## Dataset

`synthetic_erk_dataset.parquet` is **not** committed. Generate it before
running any notebook:

```bash
uv run python generate_dataset.py
```

## Running the notebooks

### Interactive mode (full marimo UI)

Open a single notebook in the browser:

```bash
uv run marimo edit trajectory_vae.py
uv run marimo edit seq2seq_vae.py
uv run marimo edit latent_ode_vae.py
```

Pass hyperparameters via the notebook UI, or supply them on the command line:

```bash
uv run marimo edit trajectory_vae.py -- --k_latent 4 --n_epochs 100
```

### Batch / headless mode (CLI export)

Export a single notebook to a static HTML file without opening a browser:

```bash
uv run marimo export html trajectory_vae.py -o html_exports/trajectory_vae.html \
    -- --k_latent 4 --n_epochs 300
```

### batch runner

`run_batch.py` sweeps all three notebooks over multiple latent dimensions
and exports each run as an HTML file for later review:

```bash
# default: 300 epochs, k ∈ {2, 4, 8}
python run_batch.py

# quick smoke-test (2 epochs)
python run_batch.py --n_epochs 2

# custom k values
python run_batch.py --n_epochs 50 --k 2 8

# run only specific notebooks
python run_batch.py --notebooks trajectory_vae.py seq2seq_vae.py
```

Outputs are written to `html_exports/` and model checkpoints to `checkpoints/`.
