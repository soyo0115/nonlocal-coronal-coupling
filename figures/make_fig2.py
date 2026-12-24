"""Figure 2: 2D coronal stratification maps and controlled wave-guidance waveforms."""
import copy
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle, Wedge
import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", "."))
CACHE = Path(os.environ.get("FIGURE_CACHE", "./cache"))
OUT = ROOT / "manuscripts/nonlocal_coronal_coupling/figures"

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8.2, "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
})
R_H = 1.0 + np.sqrt(1.0 - 0.25)


def load_hst(path):
    cols = []
    with open(path) as f:
        for line in f:
            if line.startswith("# ["):
                cols = [tok.split("=")[1] for tok in line[1:].split() if "=" in tok]
                break
    arr = np.loadtxt(path)
    return {c: arr[:, i] for i, c in enumerate(cols)}


def rec_diff(pa, pb, t0):
    ha, hb = load_hst(pa), load_hst(pb)
    cy = np.intersect1d(ha["agn_cycle"].astype(int), hb["agn_cycle"].astype(int))
    ia = np.searchsorted(ha["agn_cycle"].astype(int), cy)
    ib = np.searchsorted(hb["agn_cycle"].astype(int), cy)
    return ha["time"][ia] - t0, (ha["agn_qp_z0_sheath"][ia] + ha["agn_qp_z1_sheath"][ia]) - (hb["agn_qp_z0_sheath"][ib] + hb["agn_qp_z1_sheath"][ib])


def plot_2d_map(ax, r, th, db, b0, psi, title):
    RR, TH = np.meshgrid(r, th, indexing="ij")
    X, Z = RR * np.sin(TH), RR * np.cos(TH)
    lat = np.abs(np.pi / 2.0 - TH)
    # Mask evacuated polar funnel (|lat| > 52 deg) and inner horizon margin so coronal field-line transport is clear
    ratio = np.where((RR > 2.0) & (lat <= np.radians(52.0)), np.maximum(db, 1e-12) / np.maximum(b0, 1e-8), np.nan)
    cmap = copy.copy(plt.get_cmap("inferno"))
    cmap.set_bad("#1B2028")
    im = ax.pcolormesh(X, Z, ratio, cmap=cmap, norm=LogNorm(vmin=2.5e-5, vmax=1.2e-2), shading="auto", rasterized=True)
    lv = np.linspace(np.nanpercentile(psi, 16), np.nanpercentile(psi, 91), 9)
    ax.contour(X, Z, psi, levels=lv, colors="#E8F4FF", linewidths=0.52, alpha=0.58)
    ax.add_patch(Circle((0, 0), R_H, facecolor="black", edgecolor="#555555", lw=0.7, zorder=10))
    for sgn in (1, -1):
        th_arc = np.radians(np.linspace(20.0, 46.0, 80) * sgn)
        xs = np.concatenate([3.0 * np.cos(th_arc), 5.0 * np.cos(th_arc[::-1]), [3.0 * np.cos(th_arc[0])]])
        zs = np.concatenate([3.0 * np.sin(th_arc), 5.0 * np.sin(th_arc[::-1]), [3.0 * np.sin(th_arc[0])]])
        ax.plot(xs, zs, color="#00E5FF", lw=1.15, ls="--", zorder=8)
    for rr in (6.0, 8.0):
        ang = np.linspace(-np.radians(52.0), np.radians(52.0), 140)
        ax.plot(rr * np.cos(ang), rr * np.sin(ang), color="white", lw=0.8, ls=":", alpha=0.85, zorder=7)
    ax.text(1.5, 5.45, "funnel", color="#9CA8B8", fontsize=6.1, ha="center", style="italic", zorder=9)
    ax.set_xlim(0.0, 10.6); ax.set_ylim(-6.2, 6.2)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$R\;[r_{\rm g}]$")
    ax.set_title(title, fontsize=8.3, pad=4)
    return im


def main():
    d = np.load(CACHE)
    r, th = d["r"], d["th"]
    fig = plt.figure(figsize=(7.2, 5.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95])
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax2, ax3 = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])

    im = plot_2d_map(ax0, r, th, d["f652_offT_t65_db"], d["f652_offT_t65_b0"], d["f652_offT_t65_psi"],
                     r"(a) Off-plane launch ($\tau=6.5\,t_{\rm g}$)")
    plot_2d_map(ax1, r, th, d["f652_midT_t65_db"], d["f652_midT_t65_b0"], d["f652_midT_t65_psi"],
                r"(b) Midplane launch ($\tau=6.5\,t_{\rm g}$)")
    ax0.set_ylabel(r"$z\;[r_{\rm g}]$")
    plt.setp(ax1.get_yticklabels(), visible=False)
    cb = fig.colorbar(im, ax=[ax0, ax1], location="right", fraction=0.032, pad=0.02, aspect=24)
    cb.set_label(r"$|\delta\mathbf{B}|/|\mathbf{B}_0|$", fontsize=7.8)

    # Panel (c): Direct matched-norm 2x2 waveforms at t0=652
    base = ROOT / "runs/agn_corona/nonlocal_validation/cpu_staged/geometry_reference/replay"
    ctrl = base / "652/fields/C/C.hst"
    fdir = base / "switch_off_extensions/factorial_652/runs"
    t0 = 652.0000872162393
    ax2.axvspan(5.4, 7.33, color="#EEF5FA", zorder=0)
    ax2.axhline(0.0, color="#999999", lw=0.6)
    specs = [
        ("off_toroidal", "Off-plane toroidal", "#0072B2", "-", 1.7),
        ("off_poloidal", "Off-plane poloidal", "#009E73", "--", 1.5),
        ("mid_poloidal", "Midplane poloidal", "#D55E00", "-.", 1.25),
        ("mid_toroidal", "Midplane toroidal", "#888888", ":", 1.25),
    ]
    for arm, lbl, col, ls, lw in specs:
        age, dq = rec_diff(fdir / arm / f"{arm}.hst", ctrl, t0)
        ax2.plot(age, dq * 1e8, color=col, ls=ls, lw=lw, label=lbl)
    ax2.text(7.55, -0.18, "Midplane arms:\n" + r"$10^3\times$ weaker", fontsize=6.7, color="#8A3B00", ha="center", va="top")
    ax2.set_xlim(4.8, 8.5); ax2.set_ylim(-1.82, 0.22)
    ax2.set_xlabel(r"Time since onset $\tau\;[t_{\rm g}]$")
    ax2.set_ylabel(r"Inner-corona $\Delta Q\;[10^{-8}]$")
    ax2.set_title(r"(c) Equal-norm $2\times 2$ waveforms ($t_0\simeq 652$)", fontsize=8.3, pad=4)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.4, loc="lower right")
    ax2.tick_params(top=True, right=True)

    # Panel (d): Direction-selective Alfven pair at fixed delta B (t0=626)
    ddir = ROOT / "runs/agn_corona/nonlocal_validation/pline_strengthening/direction_626/runs"
    t0_626 = 626.000367401838
    ax3.axvspan(5.4, 10.0, color="#EEF5FA", alpha=0.6, zorder=0)
    ax3.axvspan(5.4, 7.33, color="#DCEAF6", alpha=0.75, zorder=0)
    ax3.axhline(0.0, color="#999999", lw=0.6)
    for arm, lbl, col, ls, lw in [
        ("inward", r"Inward $\delta\mathbf{v}_\perp$ (fixed $\delta\mathbf{B}$)", "#0072B2", "-", 1.75),
        ("outward", r"Outward $\delta\mathbf{v}_\perp$ (fixed $\delta\mathbf{B}$)", "#D55E00", "--", 1.55),
        ("tiny_in", r"Tiny baseline ($10^{-6}$)", "#777777", ":", 1.1),
    ]:
        age, dq = rec_diff(ddir / arm / f"{arm}.hst", ddir / "C/C.hst", t0_626)
        ax3.plot(age, dq * 1e8, color=col, ls=ls, lw=lw, label=lbl)
    ax3.text(0.03, 0.56, "Inner (3–5 $r_{\\rm g}$):\n  in/out = $6.0$–$6.2\\times$\nOuter (9–12 $r_{\\rm g}$):\n  out/in = $2.1\\times$ ($B$)",
             transform=ax3.transAxes, fontsize=6.0, ha="left", va="top",
             bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", lw=0.6))
    ax3.set_xlim(3.5, 10.3); ax3.set_ylim(-0.35, 5.25)
    ax3.set_xlabel(r"Time since onset $\tau\;[t_{\rm g}]$")
    ax3.set_ylabel(r"Inner-corona $\Delta Q\;[10^{-8}]$")
    ax3.set_title("(d) Direction-selective Alfvén pair ($t_0\\simeq 626$)", fontsize=8.3, pad=4)
    ax3.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.1, loc="upper left")
    ax3.tick_params(top=True, right=True)

    fig.savefig(OUT / "fig2_express_lane.pdf")
    fig.savefig(OUT / "fig2_express_lane.png", dpi=220)
    plt.close(fig)
    print("WROTE fig2_express_lane")


if __name__ == "__main__":
    main()
