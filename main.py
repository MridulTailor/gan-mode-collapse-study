import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader, TensorDataset
import math
import copy
import sys
import os

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

Z_DIM  = 2
HIDDEN = 128
BATCH  = 512
LR_VAN = 1e-4
LR_WGN = 5e-5
CLIP   = 0.01
N_CRIT = 5

def build_ring(n=50000, modes=8, var=25e-4):
    if n % modes != 0:
        raise ValueError(f"n={n} not divisible by modes={modes}, adjust sample count")
    sd = math.sqrt(var)
    angs = np.linspace(0, 2*np.pi, modes, endpoint=False)
    mu = np.column_stack([np.cos(angs), np.sin(angs)])
    per_mode = n // modes
    chunks = []
    for m in mu:
        chunks.append(m + np.random.normal(0, sd, (per_mode, 2)))
    pts = np.vstack(chunks)
    np.random.shuffle(pts)
    return torch.tensor(pts, dtype=torch.float32), mu

class Gen(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(Z_DIM, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, 2)
        )
    def forward(self, z):
        return self.layers(z)

class Disc(nn.Module):
    def __init__(self, critic=False):
        super().__init__()
        self.critic = critic
        self.layers = nn.Sequential(
            nn.Linear(2, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, HIDDEN), nn.LeakyReLU(0.2),
            nn.Linear(HIDDEN, 1)
        )
    def forward(self, x):
        return self.layers(x)

def mode_hits(G, mu, n=10000, thresh_factor=3, thr_std=0.05):
    G.eval()
    with torch.no_grad():
        pts = G(torch.randn(n, Z_DIM).to(device)).cpu().numpy()
    dists   = np.linalg.norm(pts[:, None, :] - mu[None, :, :], axis=2)
    nearest = np.argmin(dists, axis=1)
    within  = np.min(dists, axis=1) < thresh_factor * thr_std
    covered = np.unique(nearest[within])
    return len(covered), pts

def run_vanilla(loader, mu, loss_mode, epochs=400, track=False, snap_at=None):
    if loss_mode not in ('saturating', 'non-saturating'):
        raise ValueError(f"Unknown loss_mode '{loss_mode}', must be saturating or non-saturating")

    G = Gen().to(device)
    D = Disc(critic=False).to(device)
    optG = optim.Adam(G.parameters(), lr=LR_VAN)
    optD = optim.Adam(D.parameters(), lr=LR_VAN)
    bce  = nn.BCEWithLogitsLoss()

    snap_at = snap_at or []
    g_losses, d_losses, cov_curve = [], [], []
    fake_snaps, disc_snaps = {}, {}
    n_covered, pts = 0, np.zeros((10000, 2))

    for ep in range(epochs):
        G.train(); D.train()
        for (xr,) in loader:
            xr = xr.to(device)
            bs = xr.size(0)
            ones  = torch.ones(bs, 1, device=device)
            zeros = torch.zeros(bs, 1, device=device)

            z  = torch.randn(bs, Z_DIM, device=device)
            xf = G(z)

            optD.zero_grad()
            loss_d = bce(D(xr), ones) + bce(D(xf.detach()), zeros)
            loss_d.backward()
            optD.step()

            optG.zero_grad()
            if loss_mode == 'saturating':
                loss_g = bce(D(xf), zeros)
            else:
                loss_g = bce(D(xf), ones)
            loss_g.backward()
            optG.step()

        g_losses.append(loss_g.item())
        d_losses.append(loss_d.item())

        if track:
            if ep % 5 == 0 or (ep + 1) in snap_at:
                n_covered, pts = mode_hits(G, mu)
            cov_curve.append(n_covered)
            if (ep + 1) in snap_at:
                fake_snaps[ep + 1] = pts.copy()
                disc_snaps[ep + 1] = copy.deepcopy(D)

        if (ep + 1) % 50 == 0:
            cov_str = f" | modes={cov_curve[-1]}/8" if track else ""
            print(f"  ep {ep+1}/{epochs}  [{loss_mode}]  d={loss_d.item():.4f}  g={loss_g.item():.4f}{cov_str}")

    if track:
        return G, D, g_losses, d_losses, cov_curve, fake_snaps, disc_snaps
    return G

def run_wgan(loader, epochs=300, lr=None, opt_name='RMSprop'):
    if opt_name not in ('RMSprop', 'Adam'):
        raise ValueError(f"opt_name must be RMSprop or Adam, got '{opt_name}'")

    lr = lr or (LR_WGN if opt_name == 'RMSprop' else LR_VAN)
    G  = Gen().to(device)
    C  = Disc(critic=True).to(device)

    def make_opt(params):
        if opt_name == 'RMSprop':
            return optim.RMSprop(params, lr=lr)
        return optim.Adam(params, lr=lr)

    optG = make_opt(G.parameters())
    optC = make_opt(C.parameters())

    g_losses, c_losses = [], []

    for ep in range(epochs):
        G.train(); C.train()
        for step, (xr,) in enumerate(loader):
            xr = xr.to(device)
            bs = xr.size(0)

            optC.zero_grad()
            xf = G(torch.randn(bs, Z_DIM, device=device)).detach()
            loss_c = -(C(xr).mean() - C(xf).mean())
            loss_c.backward()
            optC.step()
            for p in C.parameters():
                p.data.clamp_(-CLIP, CLIP)

            if step % N_CRIT == 0:
                optG.zero_grad()
                xf2 = G(torch.randn(bs, Z_DIM, device=device))
                loss_g = -C(xf2).mean()
                loss_g.backward()
                optG.step()

        g_losses.append(loss_g.item())
        c_losses.append(loss_c.item())

        if (ep + 1) % 50 == 0:
            print(f"ep {ep+1}/{epochs}  [WGAN-{opt_name}]  c={loss_c.item():.4f}  g={loss_g.item():.4f}")

    return G, C, g_losses, c_losses

def save_scatter(pts, title, fname, color='red'):
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.5, c=color)
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    ax.set_title(title); ax.set_xlabel("x1"); ax.set_ylabel("x2")
    ax.grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

def plot_cov_curve(curve, title, fname):
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(range(1, len(curve)+1), curve, color='steelblue', lw=1.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Modes covered (out of 8)")
    ax.set_title(title); ax.set_yticks(range(9))
    ax.grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

def plot_epoch_snapshots(snaps, cov_at, loss_mode):
    eps = sorted(snaps.keys())
    fig, axes = plt.subplots(1, len(eps), figsize=(5*len(eps), 5))
    if len(eps) == 1:
        axes = [axes]
    for ax, ep in zip(axes, eps):
        ax.scatter(snaps[ep][:, 0], snaps[ep][:, 1], s=2, alpha=0.5, c='tomato')
        ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
        ax.set_title(f"Epoch {ep}  modes={cov_at[ep]}/8")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
        ax.grid(True, linewidth=0.4)
    fig.suptitle(f"Sample evolution — {loss_mode} GAN")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/snapshots_{loss_mode.replace('-','_')}.png", dpi=150)
    plt.close()

def plot_disc_heatmaps(disc_snaps, label):
    xv = np.linspace(-1.5, 1.5, 100)
    yv = np.linspace(-1.5, 1.5, 100)
    xx, yy  = np.meshgrid(xv, yv)
    grid_t  = torch.tensor(np.c_[xx.ravel(), yy.ravel()], dtype=torch.float32).to(device)
    eps = sorted(disc_snaps.keys())
    fig, axes = plt.subplots(1, len(eps), figsize=(5*len(eps), 5))
    if len(eps) == 1:
        axes = [axes]
    for ax, ep in zip(axes, eps):
        Dsnap = disc_snaps[ep]
        Dsnap.eval()
        with torch.no_grad():
            raw  = Dsnap(grid_t)
            vals = torch.sigmoid(raw) if not Dsnap.critic else raw
        Z = vals.cpu().numpy().reshape(xx.shape)
        cf = ax.contourf(xx, yy, Z, levels=50, cmap='viridis')
        plt.colorbar(cf, ax=ax)
        ax.set_title(f"D heatmap  ep={ep}")
        ax.set_xlabel("x1"); ax.set_ylabel("x2")
    fig.suptitle(f"Discriminator output — {label}")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/disc_heatmap_{label.replace(' ','_')}.png", dpi=150)
    plt.close()

def fig3_grid(ns_res, sat_res, seeds):
    fig, axes = plt.subplots(2, len(seeds), figsize=(4*len(seeds), 8))
    for j, s in enumerate(seeds):
        for row, (res, col, tag) in enumerate([
            (ns_res, 'tomato', 'NS GAN'),
            (sat_res, 'mediumpurple', 'Sat GAN')
        ]):
            if s not in res:
                axes[row, j].set_visible(False)
                continue
            axes[row, j].scatter(res[s][:, 0], res[s][:, 1], s=2, alpha=0.5, c=col)
            axes[row, j].set_xlim(-1.5, 1.5); axes[row, j].set_ylim(-1.5, 1.5)
            axes[row, j].set_title(f"{tag}  seed={s}")
            axes[row, j].set_xlabel("x1"); axes[row, j].set_ylabel("x2")
            axes[row, j].grid(True, linewidth=0.4)
    fig.suptitle("Fig 3 — per-seed samples  (row 1: NS, row 2: Saturating)")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig3_seed_grid.png", dpi=150)
    plt.close()

def fig2_compare(van_pts, rms_pts, adam_pts):
    combos = [
        (van_pts, 'Reds', 'Vanilla GAN', 'tomato'),
        (rms_pts, 'Greens', 'WGAN-RMSprop', 'mediumseagreen'),
        (adam_pts, 'Oranges', 'WGAN-Adam', 'darkorange'),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    for j, (pts, cmap, ttl, col) in enumerate(combos):
        axes[0, j].scatter(pts[:, 0], pts[:, 1], s=2, alpha=0.5, c=col)
        axes[0, j].set_xlim(-1.5, 1.5); axes[0, j].set_ylim(-1.5, 1.5)
        axes[0, j].set_title(f"{ttl} — scatter")
        axes[0, j].set_xlabel("x1"); axes[0, j].set_ylabel("x2")
        axes[0, j].grid(True, linewidth=0.4)
        sns.kdeplot(x=pts[:, 0], y=pts[:, 1], cmap=cmap, fill=True,
                    bw_adjust=0.5, ax=axes[1, j])
        axes[1, j].set_xlim(-1.5, 1.5); axes[1, j].set_ylim(-1.5, 1.5)
        axes[1, j].set_title(f"{ttl} — KDE")
        axes[1, j].set_xlabel("x1"); axes[1, j].set_ylabel("x2")
    fig.suptitle("Fig 2 — Vanilla GAN vs WGAN variants")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_comparison.png", dpi=150)
    plt.close()

def plot_loss_curve(g_hist, d_hist, title, fname):
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(g_hist, label="G loss", lw=1.2)
    ax.plot(d_hist, label="D/C loss", lw=1.2)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(title); ax.legend(); ax.grid(True, linewidth=0.4)
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()

if __name__ == "__main__":
    out_dir = "hw3_outputs"
    os.makedirs(out_dir, exist_ok=True)

    print("Building dataset...")
    data, mu = build_ring(n=50000, modes=8, var=25e-4)
    if data.shape != (50000, 2):
        sys.exit(f"Data shape mismatch: {data.shape}")

    loader = DataLoader(TensorDataset(data), batch_size=BATCH, shuffle=True, num_workers=4, pin_memory=True)
    save_scatter(data.numpy(), "Real data - 8-mode ring", f"{out_dir}/real_data.png", color='steelblue')
    print("Real data plot saved.")

    SNAPS = [50, 100, 200, 400]

    print("\nTraining saturating GAN...")
    G_sat, D_sat, gL_sat, dL_sat, cov_sat, snaps_sat, dsnaps_sat = run_vanilla(
        loader, mu, loss_mode='saturating', epochs=400, track=True, snap_at=SNAPS
    )
    plot_cov_curve(cov_sat, "Mode coverage — Saturating GAN", f"{out_dir}/cov_saturating.png")
    plot_epoch_snapshots(snaps_sat, {ep: cov_sat[ep-1] for ep in SNAPS}, "saturating")
    plot_disc_heatmaps(dsnaps_sat, "Saturating GAN")

    print("\nTraining non-saturating GAN...")
    G_ns, D_ns, gL_ns, dL_ns, cov_ns, snaps_ns, dsnaps_ns = run_vanilla(
        loader, mu, loss_mode='non-saturating', epochs=400, track=True, snap_at=SNAPS
    )
    plot_cov_curve(cov_ns, "Mode coverage — NS GAN", f"{out_dir}/cov_ns.png")
    plot_epoch_snapshots(snaps_ns, {ep: cov_ns[ep-1] for ep in SNAPS}, "non-saturating")
    plot_disc_heatmaps(dsnaps_ns, "NS GAN")

    n_sat_final, pts_sat = mode_hits(G_sat, mu)
    n_ns_final, pts_ns  = mode_hits(G_ns,  mu)
    print(f"\nFinal mode coverage — saturating: {n_sat_final}/8,  NS: {n_ns_final}/8")

    N_SEEDS   = 15
    VIZ_SEEDS = [0, 2, 5, 7, 10, 13]
    print(f"\nMulti-seed eval ({N_SEEDS} seeds)...")
    ok, fail = 0, 0
    ns_per_seed  = {}
    sat_per_seed = {}

    for sd in range(N_SEEDS):
        torch.manual_seed(sd)
        np.random.seed(sd)
        Gtmp = run_vanilla(loader, mu, loss_mode='non-saturating', epochs=400, track=False)
        nc, fpts = mode_hits(Gtmp, mu)
        if sd in VIZ_SEEDS:
            ns_per_seed[sd] = fpts
        if nc == 8:
            ok += 1
        elif nc == 0:
            fail += 1

        if sd in VIZ_SEEDS:
            torch.manual_seed(sd)
            np.random.seed(sd)
            Gtmp2 = run_vanilla(loader, mu, loss_mode='saturating', epochs=400, track=False)
            _, fpts2 = mode_hits(Gtmp2, mu)
            sat_per_seed[sd] = fpts2

    print(f"Success rate (all 8 modes): {100*ok/N_SEEDS:.1f}%")
    print(f"Failure rate (0 modes): {100*fail/N_SEEDS:.1f}%")
    fig3_grid(ns_per_seed, sat_per_seed, VIZ_SEEDS)
    print("Fig 3 saved.")

    print("\nTraining WGAN (RMSprop)...")
    G_wrms, C_wrms, gL_wrms, cL_wrms = run_wgan(loader, epochs=300, opt_name='RMSprop')

    print("\nTraining WGAN (Adam)...")
    G_wadam, C_wadam, gL_wadam, cL_wadam = run_wgan(loader, epochs=300, lr=LR_VAN, opt_name='Adam')

    nc_rms,  pts_rms  = mode_hits(G_wrms, mu)
    nc_adam, pts_adam = mode_hits(G_wadam, mu)
    _, pts_ns_fig2 = mode_hits(G_ns, mu)

    print(f"WGAN-RMSprop modes: {nc_rms}/8")
    print(f"WGAN-Adam modes: {nc_adam}/8")

    fig2_compare(pts_ns_fig2, pts_rms, pts_adam)
    plot_loss_curve(gL_wrms,  cL_wrms, "Training loss — WGAN RMSprop", f"{out_dir}/loss_wgan_rms.png")
    plot_loss_curve(gL_wadam, cL_wadam, "Training loss — WGAN Adam", f"{out_dir}/loss_wgan_adam.png")
    plot_loss_curve(gL_sat, dL_sat, "Training loss — Saturating GAN", f"{out_dir}/loss_vanilla_sat.png")
    plot_loss_curve(gL_ns, dL_ns, "Training loss — Non-Saturating GAN", f"{out_dir}/loss_vanilla_ns.png")