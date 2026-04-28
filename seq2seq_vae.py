"""seq2seq_vae.py — marimo notebook: per-timestep latent VAE for synthetic ERK data."""

import marimo

__generated_with = "0.23.3"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Seq2Seq VAE — per-timestep latent model for synthetic ERK trajectories
    """)
    return


@app.cell
def _():
    import marimo as mo
    import os
    import numpy as np
    import pandas as pd
    import pyarrow.parquet as pq
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    from sklearn.decomposition import PCA
    import matplotlib.pyplot as plt
    import seaborn as sns

    return DataLoader, Dataset, F, PCA, mo, nn, np, os, pd, plt, sns, torch


@app.cell
def _(mo):
    _args = mo.cli_args()
    DATA_PATH = "synthetic_erk_dataset.parquet"
    CKPT_DIR = "checkpoints"

    T_LEN = 180
    K_LATENT = int(_args.get("k_latent", 3))
    HIDDEN = 64
    N_LAYERS = 2

    BATCH_SIZE = 64
    N_EPOCHS = int(_args.get("n_epochs", 100))
    LR = 1e-3
    BETA_RAMP_FRAC = 0.2
    BETA_MAX = 1.0
    SEED = 42
    CKPT_PATH = f"checkpoints/seq2seq_vae_k{K_LATENT}_best.pt"
    return (
        BATCH_SIZE,
        BETA_MAX,
        BETA_RAMP_FRAC,
        CKPT_DIR,
        CKPT_PATH,
        DATA_PATH,
        HIDDEN,
        K_LATENT,
        LR,
        N_EPOCHS,
        N_LAYERS,
        SEED,
        T_LEN,
    )


@app.cell
def _(SEED, np, torch):
    np.random.seed(SEED)
    torch.mps.manual_seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    return


@app.cell
def _(torch):
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else 'cpu')
    print(f"device: {DEVICE}")
    return (DEVICE,)


@app.cell
def _(DATA_PATH, T_LEN, np, pd):
    df = pd.read_parquet(DATA_PATH)
    df = df.sort_values(["cell_id", "t_min"]).reset_index(drop=True)
    cell_ids = np.sort(df["cell_id"].unique())
    N = len(cell_ids)

    _erk = df["erk"].to_numpy(dtype=np.float32).reshape(N, T_LEN)
    _inp = df["input"].to_numpy(dtype=np.float32).reshape(N, T_LEN)
    X = np.stack([_erk, _inp], axis=-1)

    _meta = (df.groupby("cell_id")
               .agg({"protocol": "first", "par_EGFRt": "first"})
               .loc[cell_ids]
               .reset_index())
    protocols = _meta["protocol"].to_numpy()
    par_egfrt = _meta["par_EGFRt"].to_numpy(dtype=np.float32)
    print(f"loaded {N} cells, T={T_LEN}, X shape {X.shape}")
    return N, X, cell_ids, par_egfrt, protocols


@app.cell
def _(N, SEED, np):
    _rng = np.random.default_rng(SEED)
    _perm = _rng.permutation(N)
    _ntr = int(0.8 * N)
    _nva = int(0.1 * N)
    train_idx = np.sort(_perm[:_ntr])
    val_idx = np.sort(_perm[_ntr:_ntr + _nva])
    test_idx = np.sort(_perm[_ntr + _nva:])
    print(f"split: train={len(train_idx)} val={len(val_idx)} test={len(test_idx)}")
    return test_idx, train_idx, val_idx


@app.cell
def _(X, train_idx):
    erk_mean = float(X[train_idx, :, 0].mean())
    erk_std = float(X[train_idx, :, 0].std() + 1e-8)
    Xn = X.copy()
    Xn[..., 0] = (Xn[..., 0] - erk_mean) / erk_std
    print(f"ERK normalize: mean={erk_mean:.4f} std={erk_std:.4f}")
    return Xn, erk_mean, erk_std


@app.cell
def _(Dataset, np, torch):
    class TrajectoryDataset(Dataset):
        def __init__(self, X_arr, indices, cell_ids_arr, protocols_arr, par_egfrt_arr):
            self.X_arr = X_arr
            self.indices = np.asarray(indices)
            self.cell_ids_arr = cell_ids_arr
            self.protocols_arr = protocols_arr
            self.par_egfrt_arr = par_egfrt_arr

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            j = int(self.indices[i])
            x = torch.from_numpy(self.X_arr[j]).float()
            return (x,
                    int(self.cell_ids_arr[j]),
                    str(self.protocols_arr[j]),
                    float(self.par_egfrt_arr[j]))

    return (TrajectoryDataset,)


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    TrajectoryDataset,
    Xn,
    cell_ids,
    par_egfrt,
    protocols,
    test_idx,
    train_idx,
    val_idx,
):
    train_ds = TrajectoryDataset(Xn, train_idx, cell_ids, protocols, par_egfrt)
    val_ds = TrajectoryDataset(Xn, val_idx, cell_ids, protocols, par_egfrt)
    test_ds = TrajectoryDataset(Xn, test_idx, cell_ids, protocols, par_egfrt)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,
                              drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    return test_ds, train_loader, val_loader


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Model definition

    `LSTMSeq2SeqVAE` maps each trajectory to a **sequence of latent vectors** `z(t) ∈ ℝᵏ`, one per timestep.
    Unlike the trajectory VAE, no autoregressive decoding is needed — the decoder takes the full latent
    sequence directly.

    **Encoder** — bidirectional LSTM over the input `(T, 2)` (ERK + input pulse).
    Bidirectionality lets each timestep attend to both past and future context before producing its latent code.
    The per-timestep output `(B, T, 2·hidden)` is projected by two linear heads to `μ(t)` and `log σ²(t)`;
    a latent sample `z(t)` is drawn by reparameterisation.

    Important part here is to mention that bidirectionality makes this model non-predictive/non-causal: `z(t)` is computed from both past and future inputs, so the model requires the complete trajectory at inference time and cannot produce predictions or latent codes incrementally as data arrives

    **Decoder** — unidirectional LSTM that takes the latent sequence `z(0:T)` as its input sequence.
    Each timestep maps `z(t) → hidden(t) → (ERK̂(t), input̂(t))`. No start token, no feedback loop.

    **Outputs & loss** — same two-channel output as the trajectory VAE:

    | channel | head | loss |
    |---------|------|------|
    | ERK amplitude | linear | MSE |
    | input pulse (binary) | linear → sigmoid | BCE |

    Total loss: `recon_loss (MSE + BCE) + β · KL`

    The KL term is larger than in the trajectory VAE because it is **summed over all T timesteps and K latent dims**
    before averaging over the batch: `KL = mean_B Σ_{t,k} −½(1 + log σ²_{t,k} − μ²_{t,k} − σ²_{t,k})`.

    **No teacher forcing.** Because the decoder takes `z(t)` directly rather than its own previous output,
    there is no autoregressive loop and no exposure-bias problem.
    """)
    return


@app.cell
def _(F, HIDDEN, K_LATENT, N_LAYERS, nn, torch):
    class LSTMSeq2SeqVAE(nn.Module):
        """Per-timestep latent VAE: encoder produces z(t), decoder takes z(t)."""

        def __init__(self, k_latent=K_LATENT, hidden=HIDDEN, n_layers=N_LAYERS):
            super().__init__()
            self.k_latent = k_latent
            self.hidden = hidden
            self.n_layers = n_layers

            # Bidirectional encoder; per-timestep output is concatenation of
            # forward + backward hidden, dim = 2*hidden.
            self.encoder = nn.LSTM(input_size=2, hidden_size=hidden,
                                   num_layers=n_layers,
                                   batch_first=True, bidirectional=True)

            # generally fc_* = fully connected *
            # projects some previous input into a new dimensions, here - latent space
            self.fc_mu = nn.Linear(2 * hidden, k_latent)
            self.fc_logvar = nn.Linear(2 * hidden, k_latent)

            # Decoder consumes z(t) directly.
            # input_size = k_latent.
            # output_size = hidden
            self.decoder = nn.LSTM(input_size=k_latent, hidden_size=hidden,
                                   num_layers=n_layers, batch_first=True)
        
            self.fc_out = nn.Linear(hidden, 2)
            # hidden -> (ERK, input) 

        def encode(self, x):
            # x: (B, T, 2). encoder out: (B, T, 2*hidden).
            enc, _ = self.encoder(x)
            mu = self.fc_mu(enc)            # (B, T, K)
            logvar = self.fc_logvar(enc)    # (B, T, K)
            return mu, logvar

        def reparam(self, mu, logvar):
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + std * eps

        def decode(self, z):
            # z: (B, T, K) -> (B, T, hidden) -> (B, T, 2)
            dec, _ = self.decoder(z)
            return self.fc_out(dec)

        def forward(self, x):
            mu, logvar = self.encode(x)
            z = self.reparam(mu, logvar)
            recon = self.decode(z)
            return recon, mu, logvar, z

    def vae_losses(recon, target, mu, logvar):
        # recon, target: (B, T, 2). mu, logvar: (B, T, K).
        B = target.size(0)
        erk_recon = recon[..., 0]
        erk_tgt = target[..., 0]
        inp_logit = recon[..., 1]
        inp_tgt = target[..., 1]
        mse = F.mse_loss(erk_recon, erk_tgt, reduction="sum") / B
        bce = F.binary_cross_entropy_with_logits(inp_logit, inp_tgt,
                                                  reduction="sum") / B
        recon_loss = mse + bce
        # KL summed over T and K, mean over B.
        kl_per = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp())
        kl = kl_per.sum(dim=(1, 2)).mean()
        return recon_loss, kl, mse, bce

    return LSTMSeq2SeqVAE, vae_losses


@app.cell
def _(
    BETA_MAX,
    BETA_RAMP_FRAC,
    CKPT_DIR,
    CKPT_PATH,
    DEVICE,
    LR,
    LSTMSeq2SeqVAE,
    N_EPOCHS,
    os,
    torch,
    train_loader,
    vae_losses,
    val_loader,
):
    os.makedirs(CKPT_DIR, exist_ok=True)
    model = LSTMSeq2SeqVAE().to(DEVICE)
    _opt = torch.optim.Adam(model.parameters(), lr=LR)

    _total_steps = N_EPOCHS * max(1, len(train_loader))
    _ramp_steps = max(1, int(BETA_RAMP_FRAC * _total_steps))

    history = {k: [] for k in
               ["train_loss", "val_loss",
                "train_recon", "val_recon",
                "train_kl", "val_kl"]}
    best_val = float("inf")
    _step = 0

    for _ep in range(N_EPOCHS):
        model.train()
        _agg = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "n": 0}
        _last_beta = 0.0
        for _x, _cid, _proto, _eg in train_loader:
            _x = _x.to(DEVICE)
            _beta = min(BETA_MAX, BETA_MAX * _step / _ramp_steps)
            _last_beta = _beta
            _recon, _mu, _logvar, _z = model(_x)
            _rl, _kl, _mse, _bce = vae_losses(_recon, _x, _mu, _logvar)
            _loss = _rl + _beta * _kl
            _opt.zero_grad()
            _loss.backward()
            _opt.step()
            _bs = _x.size(0)
            _agg["loss"] += _loss.item() * _bs
            _agg["recon"] += _rl.item() * _bs
            _agg["kl"] += _kl.item() * _bs
            _agg["n"] += _bs
            _step += 1
        _tl = _agg["loss"] / _agg["n"]
        _trec = _agg["recon"] / _agg["n"]
        _tkl = _agg["kl"] / _agg["n"]

        model.eval()
        _v = {"loss": 0.0, "recon": 0.0, "kl": 0.0, "n": 0}
        with torch.no_grad():
            for _x, _cid, _proto, _eg in val_loader:
                _x = _x.to(DEVICE)
                _recon, _mu, _logvar, _z = model(_x)
                _rl, _kl, _mse, _bce = vae_losses(_recon, _x, _mu, _logvar)
                _loss = _rl + BETA_MAX * _kl
                _bs = _x.size(0)
                _v["loss"] += _loss.item() * _bs
                _v["recon"] += _rl.item() * _bs
                _v["kl"] += _kl.item() * _bs
                _v["n"] += _bs
        _vl = _v["loss"] / _v["n"]
        _vrec = _v["recon"] / _v["n"]
        _vkl = _v["kl"] / _v["n"]

        history["train_loss"].append(_tl)
        history["val_loss"].append(_vl)
        history["train_recon"].append(_trec)
        history["val_recon"].append(_vrec)
        history["train_kl"].append(_tkl)
        history["val_kl"].append(_vkl)

        if _vl < best_val:
            best_val = _vl
            torch.save({"model": model.state_dict(),
                        "epoch": _ep, "val_loss": _vl}, CKPT_PATH)

        print(f"ep {_ep + 1:3d}/{N_EPOCHS}  "
              f"train={_tl:.3f} val={_vl:.3f}  "
              f"recon={_trec:.3f}/{_vrec:.3f}  "
              f"kl={_tkl:.3f}/{_vkl:.3f}  beta={_last_beta:.3f}")

    print(f"best val loss: {best_val:.3f} -> {CKPT_PATH}")
    return (history,)


@app.cell
def _(history, plt):
    fig_curves, _axs = plt.subplots(1, 3, figsize=(15, 4), dpi=100)
    _ep = list(range(1, len(history["train_loss"]) + 1))
    _axs[0].plot(_ep, history["train_loss"], label="train")
    _axs[0].plot(_ep, history["val_loss"], label="val")
    _axs[0].set_title("total loss"); _axs[0].set_xlabel("epoch"); _axs[0].legend()
    _axs[1].plot(_ep, history["train_recon"], label="train")
    _axs[1].plot(_ep, history["val_recon"], label="val")
    _axs[1].set_title("recon loss"); _axs[1].set_xlabel("epoch"); _axs[1].legend()
    _axs[2].plot(_ep, history["train_kl"], label="train")
    _axs[2].plot(_ep, history["val_kl"], label="val")
    _axs[2].set_title("KL"); _axs[2].set_xlabel("epoch"); _axs[2].legend()
    plt.tight_layout()
    fig_curves
    return


@app.cell
def _(CKPT_PATH, DEVICE, LSTMSeq2SeqVAE, history, torch):
    _ = history
    best_model = LSTMSeq2SeqVAE().to(DEVICE)
    _ck = torch.load(CKPT_PATH, map_location=DEVICE)
    best_model.load_state_dict(_ck["model"])
    best_model.eval()
    print(f"loaded best ckpt (val_loss={_ck['val_loss']:.3f}, ep={_ck['epoch']})")
    return (best_model,)


@app.cell
def _(DEVICE, best_model, erk_mean, erk_std, np, plt, test_ds, torch):
    _rng = np.random.default_rng(0)
    _sel = _rng.choice(len(test_ds), size=12, replace=False)
    fig_recon, _axs = plt.subplots(nrows=12, ncols=2, figsize=(13, 24),
                                   dpi=100, sharex=True)
    with torch.no_grad():
        for _row, _k in enumerate(_sel):
            _x, _cid, _proto, _eg = test_ds[int(_k)]
            _xin = _x.unsqueeze(0).to(DEVICE)
            _recon, _mu, _lv, _z = best_model(_xin)
            _r = _recon.cpu().squeeze(0).numpy()
            _xn = _x.numpy()
            _erk_gt = _xn[:, 0] * erk_std + erk_mean
            _erk_pr = _r[:, 0] * erk_std + erk_mean
            _inp_gt = _xn[:, 1]
            _inp_pr = 1.0 / (1.0 + np.exp(-_r[:, 1]))
            _t = np.arange(_erk_gt.shape[0])
            _axs[_row, 0].plot(_t, _erk_gt, color="C0", label="GT")
            _axs[_row, 0].plot(_t, _erk_pr, color="C3", alpha=0.8, label="recon")
            _axs[_row, 0].set_ylabel("ERK")
            _axs[_row, 0].set_title(f"cell {_cid} ({_proto}) — ERK")
            _axs[_row, 0].legend(fontsize=7)
            _axs[_row, 1].plot(_t, _inp_gt, color="k", label="GT")
            _axs[_row, 1].plot(_t, _inp_pr, color="C3", alpha=0.8, label="recon")
            _axs[_row, 1].set_ylabel("input")
            _axs[_row, 1].set_ylim(-0.1, 1.1)
            _axs[_row, 1].set_title(f"cell {_cid} ({_proto}) — input")
            _axs[_row, 1].legend(fontsize=7)
    _axs[-1, 0].set_xlabel("t (min)")
    _axs[-1, 1].set_xlabel("t (min)")
    plt.tight_layout()
    fig_recon
    return


@app.cell
def _(DEVICE, best_model, np, test_ds, torch):
    # Collect per-timestep latent (mu) trajectories on test set.
    _mus, _xs, _protos, _egs, _cids = [], [], [], [], []
    with torch.no_grad():
        for _i in range(len(test_ds)):
            _x, _cid, _proto, _eg = test_ds[_i]
            _xin = _x.unsqueeze(0).to(DEVICE)
            _mu, _lv = best_model.encode(_xin)
            _mus.append(_mu.cpu().squeeze(0).numpy())   # (T, K)
            _xs.append(_x.numpy())
            _protos.append(_proto)
            _egs.append(_eg)
            _cids.append(_cid)
    test_mu_seq = np.stack(_mus, axis=0)            # (N_test, T, K)
    test_X = np.stack(_xs, axis=0)                  # (N_test, T, 2)
    test_protocols = np.array(_protos)
    test_egfrt = np.array(_egs, dtype=np.float32)
    test_cids = np.array(_cids, dtype=np.int64)
    return test_X, test_cids, test_mu_seq, test_protocols


@app.cell
def _(
    K_LATENT,
    T_LEN,
    np,
    plt,
    test_X,
    test_cids,
    test_mu_seq,
    test_protocols,
):
    _rng = np.random.default_rng(1)
    _sel = _rng.choice(test_mu_seq.shape[0], size=6, replace=False)
    fig_z_traj, _axs = plt.subplots(nrows=6, ncols=1, figsize=(11, 14),
                                    dpi=100, sharex=True)
    _t = np.arange(T_LEN)
    _cmap = plt.cm.tab10
    for _row, _k in enumerate(_sel):
        _ax = _axs[_row]
        _inp = test_X[_k, :, 1]
        # input as shaded background
        _ax.fill_between(_t, -10, 10, where=(_inp > 0.5),
                         color="grey", alpha=0.18, step="post",
                         label="stim ON")
        for _d in range(K_LATENT):
            _ax.plot(_t, test_mu_seq[_k, :, _d],
                     color=_cmap(_d), label=f"z{_d}", lw=1.4)
        _ax.set_ylabel(f"z(t) — cell {test_cids[_k]}")
        _ax.set_title(f"cell {test_cids[_k]} ({test_protocols[_k]})")
        # autoscale based on data
        _zmin = test_mu_seq[_k].min(); _zmax = test_mu_seq[_k].max()
        _pad = 0.1 * max(1e-3, _zmax - _zmin)
        _ax.set_ylim(_zmin - _pad, _zmax + _pad)
        if _row == 0:
            _ax.legend(fontsize=7, ncol=K_LATENT + 1, loc="upper right")
    _axs[-1].set_xlabel("t (min)")
    plt.tight_layout()
    fig_z_traj
    return


@app.cell
def _(PCA, np, plt, test_mu_seq, test_protocols):
    # Time-averaged latent vector per cell, then PCA -> 2D, color by protocol.
    test_mu_mean = test_mu_seq.mean(axis=1)            # (N_test, K)
    pca_obj = PCA(n_components=2)
    z2_test = pca_obj.fit_transform(test_mu_mean)

    fig_z_pca, _ax = plt.subplots(figsize=(7, 6), dpi=100)
    for _p in sorted(np.unique(test_protocols).tolist()):
        _m = test_protocols == _p
        _ax.scatter(z2_test[_m, 0], z2_test[_m, 1],
                    s=14, alpha=0.65, label=_p)
    _ax.set_xlabel("PC1 (mean_t z(t))")
    _ax.set_ylabel("PC2 (mean_t z(t))")
    _ax.set_title("Time-averaged latent — PCA, by protocol")
    _ax.legend()
    plt.tight_layout()
    fig_z_pca
    return


@app.cell
def _(K_LATENT, np, plt, test_mu_seq, test_protocols):
    # Pairwise grid of latent dims, time-averaged (one point per cell).
    _zm = test_mu_seq.mean(axis=1)                       # (N_test, K)
    fig_z_pairs_mean, _axs = plt.subplots(K_LATENT, K_LATENT,
                                          figsize=(2.6 * K_LATENT,
                                                   2.6 * K_LATENT),
                                          dpi=100)
    if K_LATENT == 1:
        _axs = np.array([[_axs]])
    _protos_u = sorted(np.unique(test_protocols).tolist())
    _cmap = plt.cm.tab10
    for _i in range(K_LATENT):
        for _j in range(K_LATENT):
            _ax = _axs[_i, _j]
            if _i == _j:
                for _k, _p in enumerate(_protos_u):
                    _m = test_protocols == _p
                    _ax.hist(_zm[_m, _i], bins=30, alpha=0.45,
                             color=_cmap(_k),
                             label=_p if (_i == 0 and _j == 0) else None)
                _ax.set_yticks([])
            else:
                for _k, _p in enumerate(_protos_u):
                    _m = test_protocols == _p
                    _ax.scatter(_zm[_m, _j], _zm[_m, _i],
                                s=6, alpha=0.6, color=_cmap(_k))
            if _i == K_LATENT - 1:
                _ax.set_xlabel(f"L{_j}")
            if _j == 0:
                _ax.set_ylabel(f"L{_i}")
    _axs[0, 0].legend(fontsize=7, loc="upper right")
    plt.suptitle("Pairwise latent dims (time-averaged per cell)", y=1.0)
    plt.tight_layout()
    fig_z_pairs_mean
    return


@app.cell
def _(K_LATENT, np, plt, test_mu_seq, test_protocols):
    # Pairwise grid using all (cell, t) latent points (subsampled), shows
    # the latent manifold over time.
    _N, _T, _K = test_mu_seq.shape
    _z_flat = test_mu_seq.reshape(_N * _T, _K)
    _proto_flat = np.repeat(test_protocols, _T)
    _rng = np.random.default_rng(7)
    _max_pts = 8000
    if _z_flat.shape[0] > _max_pts:
        _sub = _rng.choice(_z_flat.shape[0], size=_max_pts, replace=False)
        _z_flat = _z_flat[_sub]
        _proto_flat = _proto_flat[_sub]

    fig_z_pairs_flat, _axs = plt.subplots(K_LATENT, K_LATENT,
                                           figsize=(2.6 * K_LATENT,
                                                    2.6 * K_LATENT),
                                           dpi=100)
    if K_LATENT == 1:
        _axs = np.array([[_axs]])
    _protos_u = sorted(np.unique(test_protocols).tolist())
    _cmap = plt.cm.tab10
    for _i in range(K_LATENT):
        for _j in range(K_LATENT):
            _ax = _axs[_i, _j]
            if _i == _j:
                for _k, _p in enumerate(_protos_u):
                    _m = _proto_flat == _p
                    _ax.hist(_z_flat[_m, _i], bins=40, alpha=0.45,
                             color=_cmap(_k),
                             label=_p if (_i == 0 and _j == 0) else None)
                _ax.set_yticks([])
            else:
                for _k, _p in enumerate(_protos_u):
                    _m = _proto_flat == _p
                    _ax.scatter(_z_flat[_m, _j], _z_flat[_m, _i],
                                s=2, alpha=0.25, color=_cmap(_k),
                                edgecolors="none")
            if _i == K_LATENT - 1:
                _ax.set_xlabel(f"L{_j}")
            if _j == 0:
                _ax.set_ylabel(f"L{_i}")
    _axs[0, 0].legend(fontsize=7, loc="upper right")
    plt.suptitle("Pairwise latent dims, all (cell, t) points", y=1.0)
    plt.tight_layout()
    fig_z_pairs_flat
    return


@app.cell
def _(K_LATENT, T_LEN, np, plt, test_mu_seq, test_protocols):
    fig_z_per_dim, _axs = plt.subplots(nrows=K_LATENT, ncols=1,
                                        figsize=(10, 2.4 * K_LATENT),
                                        dpi=100, sharex=True)
    if K_LATENT == 1:
        _axs = [_axs]
    _t = np.arange(T_LEN)
    _protos_u = sorted(np.unique(test_protocols).tolist())
    _cmap = plt.cm.tab10
    for _d in range(K_LATENT):
        _ax = _axs[_d]
        for _k, _p in enumerate(_protos_u):
            _m = test_protocols == _p
            _arr = test_mu_seq[_m, :, _d]
            _mean = _arr.mean(axis=0)
            _std = _arr.std(axis=0)
            _c = _cmap(_k)
            _ax.plot(_t, _mean, color=_c, label=_p, lw=1.5)
            _ax.fill_between(_t, _mean - _std, _mean + _std,
                             color=_c, alpha=0.15)
        _ax.set_ylabel(f"z{_d}(t)")
        if _d == 0:
            _ax.legend(fontsize=7, ncol=len(_protos_u), loc="upper right")
    _axs[-1].set_xlabel("t (min)")
    plt.suptitle("Per-dim latent dynamics by protocol (mean ± std)", y=1.0)
    plt.tight_layout()
    fig_z_per_dim
    return


@app.cell
def _(K_LATENT, np, plt, test_mu_seq, test_protocols):
    # Per-cell autocorr of each z_d(t) at lags 1..30; then mean per protocol.
    _N, _T, _K = test_mu_seq.shape
    _lags = np.arange(1, 31)
    _acf = np.zeros((_N, _K, len(_lags)), dtype=np.float64)
    for _i in range(_N):
        for _d in range(_K):
            _x = test_mu_seq[_i, :, _d]
            _x = _x - _x.mean()
            _denom = (_x * _x).sum() + 1e-12
            for _li, _lag in enumerate(_lags):
                _acf[_i, _d, _li] = (_x[:-_lag] * _x[_lag:]).sum() / _denom

    fig_z_acf, _axs = plt.subplots(nrows=K_LATENT, ncols=1,
                                    figsize=(10, 2.4 * K_LATENT),
                                    dpi=100, sharex=True)
    if K_LATENT == 1:
        _axs = [_axs]
    _protos_u = sorted(np.unique(test_protocols).tolist())
    _cmap = plt.cm.tab10
    for _d in range(K_LATENT):
        _ax = _axs[_d]
        for _k, _p in enumerate(_protos_u):
            _m = test_protocols == _p
            _mean = _acf[_m, _d, :].mean(axis=0)
            _ax.plot(_lags, _mean, color=_cmap(_k), label=_p, lw=1.5)
        _ax.axhline(0, color="grey", lw=0.5, ls="--")
        _ax.set_ylabel(f"ACF z{_d}")
        if _d == 0:
            _ax.legend(fontsize=7, ncol=len(_protos_u), loc="upper right")
    _axs[-1].set_xlabel("lag (min)")
    plt.suptitle("Latent autocorrelation by protocol (mean over cells)", y=1.0)
    plt.tight_layout()
    fig_z_acf
    return


@app.cell
def _(DEVICE, F, best_model, test_ds, torch):
    per_cell_loss = []
    with torch.no_grad():
        for _i in range(len(test_ds)):
            _x, _cid, _proto, _eg = test_ds[_i]
            _xin = _x.unsqueeze(0).to(DEVICE)
            _recon, _mu, _lv, _z = best_model(_xin)
            _erk_pred = _recon[..., 0]
            _erk_tgt = _xin[..., 0]
            _mse = F.mse_loss(_erk_pred, _erk_tgt, reduction="mean").item()
            _bce = F.binary_cross_entropy_with_logits(
                _recon[..., 1], _xin[..., 1], reduction="mean").item()
            per_cell_loss.append({"i": _i, "cell_id": int(_cid),
                                   "protocol": _proto,
                                   "mse_erk": _mse, "bce_input": _bce,
                                   "recon_loss": _mse + _bce})
    return (per_cell_loss,)


@app.cell
def _(pd, per_cell_loss, plt, sns):
    df_loss = pd.DataFrame(per_cell_loss)
    fig_box, _ax = plt.subplots(figsize=(8, 5), dpi=100)
    _order = ["3_3", "3_10", "3_20", "3_60", "random"]
    _order = [p for p in _order if p in df_loss["protocol"].unique()]
    sns.boxplot(data=df_loss, x="protocol", y="mse_erk",
                order=_order, ax=_ax)
    _ax.set_ylabel("per-cell ERK MSE (test)")
    _ax.set_title("Reconstruction MSE by protocol (seq2seq VAE)")
    plt.tight_layout()
    fig_box
    return


@app.cell(hide_code=True)
def _(K_LATENT, np, plt, test_mu_seq, test_protocols):
    # Per-protocol pairwise latent trajectories. One stacked figure: K x K
    # block per stimulation protocol; within each panel, n_per_proto example
    # cells drawn as trajectories with viridis color = time, dot at t=0,
    # X at t=T-1. Shared axis limits across blocks for fair comparison.
    from matplotlib.collections import LineCollection

    _protos_order = ["3_3", "3_10", "3_20", "3_60", "random"]
    _protos_present = [p for p in _protos_order
                       if p in np.unique(test_protocols)]
    _n_per_proto = 5
    _T = test_mu_seq.shape[1]
    _rng = np.random.default_rng(2)

    _flat = test_mu_seq.reshape(-1, K_LATENT)
    _lo = _flat.min(axis=0)
    _hi = _flat.max(axis=0)
    _pad = 0.05 * (_hi - _lo + 1e-6)
    _lo = _lo - _pad
    _hi = _hi + _pad

    _n_blocks = len(_protos_present)
    fig_z_traj_pairs, _axes = plt.subplots(
        nrows=K_LATENT * _n_blocks, ncols=K_LATENT,
        figsize=(2.7 * K_LATENT, 2.7 * K_LATENT * _n_blocks),
        dpi=100, squeeze=False,
    )
    for _bi, _p in enumerate(_protos_present):
        _cands = np.where(test_protocols == _p)[0]
        _take = min(_n_per_proto, len(_cands))
        _sel = _rng.choice(_cands, size=_take, replace=False)
        _trajs = test_mu_seq[_sel]
        for _i in range(K_LATENT):
            for _j in range(K_LATENT):
                _ax = _axes[_bi * K_LATENT + _i, _j]
                if _i == _j:
                    for _t in range(_take):
                        _ax.plot(np.arange(_T), _trajs[_t, :, _i],
                                 lw=1, alpha=0.7)
                    _ax.set_xticks([])
                    _ax.set_yticks([])
                else:
                    for _t in range(_take):
                        _xy = _trajs[_t][:, [_j, _i]]
                        _segs = np.stack([_xy[:-1], _xy[1:]], axis=1)
                        _lc = LineCollection(_segs, cmap="viridis", lw=1.3,
                                             norm=plt.Normalize(0, _T - 1))
                        _lc.set_array(np.arange(_T - 1))
                        _ax.add_collection(_lc)
                        _ax.scatter(_xy[0, 0], _xy[0, 1], s=12,
                                    color="black", marker="o", zorder=3)
                        _ax.scatter(_xy[-1, 0], _xy[-1, 1], s=22,
                                    color="red", marker="X", zorder=3)
                    _ax.set_xlim(_lo[_j], _hi[_j])
                    _ax.set_ylim(_lo[_i], _hi[_i])
                if _bi == _n_blocks - 1 and _i == K_LATENT - 1:
                    _ax.set_xlabel(f"L{_j}")
                if _j == 0:
                    _label = (f"L{_i}\n[{_p}]" if _i == K_LATENT // 2
                              else f"L{_i}")
                    _ax.set_ylabel(_label)
    plt.suptitle("Per-protocol pairwise latent trajectories "
                 "(viridis = time; ●=t=0, ✕=t=T-1)", y=1.0)
    plt.tight_layout()
    fig_z_traj_pairs
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # Discussion & notes

    ### Dataset composition and coverage of background dynamics

    The current dataset (`N=2000`) assigns equal weight to four named periodic protocols
    (`3_3`, `3_10`, `3_20`, `3_60`) and a single random-block protocol — giving 400 cells each,
    so **80 % of training trajectories follow stereotyped on/off patterns**.
    The `3_60` protocol (3 min on, 60 min off) comes closest to probing basal/recovery dynamics,
    but even there the on-pulse shape is identical across all 400 cells.

    The concern is that the model learns to recognise the stimulation fingerprint and
    reconstruct the associated ERK waveform, rather than learning the underlying
    signal-processing computation. Evidence that would support this worry:
    - reconstruction loss is slightly higher on the `random` group; Also, qualitatively we can see that reconstructions for a `random` stimulation patterns are the worst.

    **fix idea:** increase the fraction of `random`-protocol cells — e.g. 50 % random,
    12.5 % per named protocol. The random protocol already samples on/off durations from a
    broad discrete-uniform set, so it implicitly covers light/sparse stimulation regimes as well.
    Alternatively, add an explicit "sparse" or "single-pulse" protocol to ensure the background
    (unstimulated) ERK trajectory is well represented in training.

    ### Pre-composed shapes could be problems in themselves?

    With four named protocols that differ only in off-duration, the model is exposed to a very
    narrow manifold of input shapes. A seq2seq VAE that maps each timestep to its own `z(t)`
    could in principle memorise the four waveforms as fixed curves in latent space and simply
    look up the right one from the early input context.

    To probe this: compare reconstruction quality in **free-run** mode (feed a partial input
    for the first ~20 timesteps, then mask the remainder) against full-input reconstruction.
    A large degradation would suggest the model is relying on the known pattern rather than
    learning a generative model of ERK dynamics.
    Maybe also add regularization techniques to mitigate?


    ### other:

    The reconstruction does standard mse; Good for rough shapes and features, but will never capture oscillatory behavior; For this maybe we could add some frequency-based loss term to the reconstruction loss?
    Not that important, since here it's not a dominant behavior;
    """)
    return


if __name__ == "__main__":
    app.run()
