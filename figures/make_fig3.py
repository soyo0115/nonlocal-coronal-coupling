"""Figure 3: 3D magnetization control of arrival time, landing geometry, and heating waveforms."""
import copy
import json
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", "."))
CACHE = ROOT / "talks/nonlocal_coupling/cache"
OUT = ROOT / "manuscripts/nonlocal_coronal_coupling/figures"

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8.2, "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
})


def plot_sph_db(ax, npz_path, prefix, phic_key, target_age, vmin, vmax, title):
    d = np.load(npz_path)
    ages, th, phi = d[f"{prefix}_ages"], d[f"{prefix}_th"], d[f"{prefix}_phi"]
    idx = int(np.argmin(np.abs(ages - target_age)))
    phic = float(d[phic_key])
    lat = np.degrees(np.pi / 2.0 - th)
    dphi = np.degrees(((phi - phic + np.pi) % (2.0 * np.pi)) - np.pi)
    po = np.argsort(dphi); dphi = dphi[po]
    keep = np.abs(lat) <= 50.0
    lat_k = lat[keep]; lo = np.argsort(lat_k); lat_k = lat_k[lo]
    arr = d[f"{prefix}_plus30_sph_dB"][idx][po, :][:, keep][:, lo].T
    arr = np.where((np.abs(lat_k) < 20.0)[:, None], np.nan, np.maximum(arr, vmin * 0.5))
    PP, LL = np.meshgrid(dphi, lat_k)
    cmap = copy.copy(plt.get_cmap("inferno"))
    cmap.set_bad("#E4E8EC")
    im = ax.pcolormesh(PP, LL, arr, cmap=cmap,
                       norm=LogNorm(vmin=vmin, vmax=vmax), shading="nearest", rasterized=True)
    for y0 in (-45.8, -20.0, 20.0, 45.8):
        ax.axhline(y0, color="white", lw=0.65, ls="--", alpha=0.8)
    ax.axvline(0.0, color="#00E5FF", lw=0.85, ls=":", alpha=0.9)
    ax.text(0.0, 0.0, "equatorial disk (masked)", color="#555555", fontsize=6.5, ha="center", va="center", style="italic")
    ax.set_xlim(dphi[0], dphi[-1]); ax.set_ylim(-50.0, 50.0)
    ax.set_xlabel(r"$\Delta\phi = \phi - \phi_{\rm src}$ [deg]")
    ax.set_title(f"{title} ($\\tau = {ages[idx]:.0f}\\,t_{{\\rm g}}$)", fontsize=8.3, pad=4)
    return im


def main():
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.15), constrained_layout=True)

    im0 = plot_sph_db(axes[0, 0], CACHE / "talk_3d_mad21.npz", "mad21", "mad_phi_c", 4.0,
                      1.0e-3, 3.0e-2, "(a) Strongly magnetized: direct")
    im1 = plot_sph_db(axes[0, 1], CACHE / "talk_3d_sane13.npz", "sane13", "sane_phi_c", 44.0,
                      1.0e-3, 3.0e-2, "(b) Weakly magnetized: delayed far-side")
    axes[0, 0].set_ylabel(r"Latitude $\pi/2 - \theta$ [deg]")
    axes[0, 0].text(-168, -33, "South receiver", color="white", fontsize=7.0, va="center", fontweight="bold")
    axes[0, 0].text(168, 33, "North control", color="white", fontsize=7.0, ha="right", va="center")
    axes[0, 1].text(168, -33, r"Opposite side ($S_{\rm far} > S_{\rm near}$)", color="white", fontsize=6.9, ha="right", va="center", fontweight="bold")
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.025).set_label(r"$|\delta\mathbf{B}|$ ($r\simeq 4\,r_{\rm g}$)", fontsize=7.4)
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.025).set_label(r"$|\delta\mathbf{B}|$ ($r\simeq 4\,r_{\rm g}$)", fontsize=7.4)

    # Panel (c): Static 11-checkpoint scaling law + dynamic endpoints
    acc = json.loads((ROOT / "runs/agn_corona/nonlocal_validation/gpu_pilot/phase1_192_mad/acceptance_t1000.json").read_text())
    times = np.asarray(acc["persistence"]["times"])
    tA_mad = np.asarray(acc["persistence"]["receiver_bands"]["sheath"]["conditional_anchored_median_tA_tg"])
    ht = np.asarray(acc["horizon_flux"]["time"])
    hphi = np.asarray(acc["horizon_flux"]["phi_gaussian"])
    phi_mad = np.array([hphi[int(np.argmin(np.abs(ht - t)))] for t in times])

    ax = axes[1, 0]
    ax.axhspan(15.31, 95.0, color="#FEF5EC", alpha=0.85, zorder=0)
    ax.axhspan(2.0, 15.31, color="#EEF5FA", alpha=0.85, zorder=0)
    ax.axhline(15.31, color="#222222", lw=1.0, ls="--", zorder=2)
    ax.text(3.8, 13.7, r"$t_{\rm shear}=15.3\,t_{\rm g}$ ($\chi=1$)", fontsize=6.7, color="#222222", va="top")
    ax.text(38.2, 62.0, r"Delayed advected ($\chi > 1$)", fontsize=6.9, color="#8A3B00", ha="right")
    ax.text(38.2, 13.4, r"Direct ($\chi < 1$)", fontsize=7.0, color="#1F4E79", ha="right", va="top")
    order = np.argsort(phi_mad)
    ax.plot(phi_mad[order], tA_mad[order], "-o", color="#0072B2", ms=4.2, lw=1.4, mfc="white", mew=1.3,
            label="Static (11 near-MAD times)", zorder=4)
    ax.scatter([5.4], [40.66], s=36, color="#D55E00", edgecolor="white", lw=0.7, zorder=5, label="Static (weak SANE)")
    ax.errorbar([5.4], [45.0], yerr=[[23.0], [23.0]], fmt="*", color="#A34400", ms=8.5, lw=1.4, capsize=2.5, zorder=6,
                label="3D dynamical (2 states)")
    ax.errorbar([33.98, 35.13], [7.0, 6.5], yerr=[[3.0, 3.0], [4.0, 4.5]], fmt="*", color="#004C78", ms=8.5, lw=1.4, capsize=2.5, zorder=6)
    ax.set_yscale("log"); ax.set_xlim(2.5, 39.5); ax.set_ylim(2.0, 88.0)
    ax.yaxis.set_major_locator(FixedLocator([3, 5, 10, 20, 40, 70]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: "%g" % v))
    ax.set_xlabel(r"Dimensionless horizon flux $\phi_{\rm BH}$ (Gaussian)")
    ax.set_ylabel(r"Coronal transit time $t_{\rm A}\;[t_{\rm g}]$")
    ax.set_title(r"(c) Transit speed scales with $\phi_{\rm BH}$", fontsize=8.3, pad=4)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.5, loc="lower left")
    ax.tick_params(top=True, right=True)

    # Panel (d): Unified 3D receiver heating traces (full 0-90 t_g SANE pulse vs near-MAD)
    import csv
    m1000 = json.loads((ROOT / "runs/agn_corona/nonlocal_validation/gpu_pilot/phase1_192_mad/finite_30pct/score.json").read_text())
    m950 = json.loads((ROOT / "runs/agn_corona/nonlocal_validation/gpu_pilot/phase1_192_mad/epoch_t950_30pct/score.json").read_text())
    sm = json.loads((ROOT / "runs/agn_corona/nonlocal_validation/gpu_pilot/phase1_192/finite_30pct_50tg/midplane_score.json").read_text())
    s_rows = list(csv.DictReader(open(ROOT / "runs/agn_corona/nonlocal_validation/pline_strengthening/sane_tail/history.csv")))
    s_age = np.array([float(r["age"]) for r in s_rows])
    s_dq = np.array([float(r["dQ"]) for r in s_rows]) * 1e6
    ax = axes[1, 1]
    ax.axvspan(4.0, 15.0, color="#EEF5FA", alpha=0.85, zorder=0)
    ax.axvspan(22.0, 90.0, color="#FEF5EC", alpha=0.8, zorder=0)
    ax.axhline(0.0, color="#999999", lw=0.6)
    ax.plot(m1000["heat_ages"], np.asarray(m1000["traces"]["off_plane"]["Q"]) * 1e6, color="#0072B2", lw=1.6, label=r"Near-MAD off-plane ($t_0=1000$)")
    ax.plot(m950["exact_common_heat_ages"], np.asarray(m950["Q_traces"]["off_30"]) * 1e6, color="#009E73", lw=1.25, ls="-.", label=r"Near-MAD off-plane ($t_0=950$)")
    ax.plot(s_age, s_dq, color="#D55E00", lw=1.75, label=r"Weak SANE off-plane ($0$–$90\,t_{\rm g}$)")
    ax.plot(sm["exact_common_heat_ages"], np.asarray(sm["Q_traces"]["midplane_30pct"]) * 1e6, color="#777777", lw=1.15, ls="--", label="Weak SANE midplane (eq. norm)")
    ax.annotate("Peak $+98\\%$ (67.8 $t_{\\rm g}$)\nFull pulse: $G = 7.0\\%$", xy=(67.5, 3.60), xytext=(33.0, 2.35),
                fontsize=6.3, color="#8A3B00", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="#FEF5EC", ec="#E0B896", lw=0.6),
                arrowprops=dict(arrowstyle="->", color="#D55E00", lw=0.95, connectionstyle="arc3,rad=-0.16"))
    ax.set_xlim(0.0, 91.5); ax.set_ylim(-0.30, 4.75)
    ax.set_xlabel(r"Time since kick $\tau\;[t_{\rm g}]$")
    ax.set_ylabel(r"Receiver $\Delta Q_{\rm anom}\;[10^{-6}]$")
    ax.set_title("(d) 3D heating: fast direct vs. delayed full pulse", fontsize=8.3, pad=4)
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=5.8, loc="upper left")
    ax.tick_params(top=True, right=True)

    fig.savefig(OUT / "fig3_3d_magnetization.pdf")
    fig.savefig(OUT / "fig3_3d_magnetization.png", dpi=220)
    plt.close(fig)
    print("WROTE fig3_3d_magnetization")


if __name__ == "__main__":
    main()
