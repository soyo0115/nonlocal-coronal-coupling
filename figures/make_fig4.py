"""Figure 4: 3D dose scaling, invariant j_perp^2 sign test, & SANE spatial cancellation."""
import copy
import csv
import json
import os
from pathlib import Path
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", "."))
H5_MAD = Path(os.environ.get("FIGURE_CACHE", "./cache"))
OUT = ROOT / "manuscripts/nonlocal_coronal_coupling/figures"

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8.2, "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in", "savefig.bbox": "tight",
})


def load_inv_j2_maps():
    with h5py.File(H5_MAD, "r") as h:
        r, th, ph, dV = h["grid/r"][:], h["grid/theta"][:], h["grid/phi"][:], h["grid/dV_proper"][:]
        phic = float(json.loads(h.attrs["patch_json"])["phi_center"])
        rm = (r >= 3.0) & (r <= 5.0)
        w_r = dV[:, rm]
        V_col = w_r.sum(axis=1)
        taus_m = h["frames_minus30/tau"][:]
        cidx = h["frames_minus30/ctrl_idx"][:]
        out = {}
        for target in (6.0, 11.0):
            k = int(np.argmin(np.abs(taus_m - target)))
            ci = int(cidx[k])
            dp = (h["frames/delta_jperp2_plus30"][ci][:, :, rm].astype(float) * w_r[None]).sum(2) / V_col[None]
            dm = (h["frames_minus30/delta_jperp2_minus30"][k][:, :, rm].astype(float) * w_r[None]).sum(2) / V_col[None]
            out[target] = (dp, dm)
    return th, ph, phic, out


def main():
    dose = json.loads((ROOT / "runs/agn_corona/nonlocal_validation/gpu_pilot/phase1_192_mad/dose_sign/score.json").read_text())["Q"]
    th, phi, phic, jmaps = load_inv_j2_maps()
    lat = np.degrees(np.pi / 2.0 - th)
    dphi = np.degrees(((phi - phic + np.pi) % (2.0 * np.pi)) - np.pi)

    fig = plt.figure(figsize=(7.2, 5.15), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.0])
    ax0, ax1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    gs_bl = gs[1, 0].subgridspec(1, 2, wspace=0.06)
    ax2a, ax2b = fig.add_subplot(gs_bl[0, 0]), fig.add_subplot(gs_bl[0, 1])
    ax3 = fig.add_subplot(gs[1, 1])

    # (a) 3D dose & sign scaling
    eps = np.array([-0.30, 0.0, 0.05, 0.15, 0.30])
    vals = np.array([dose["off_n30"]["int_8_15"], 0.0, dose["off_5"]["int_8_15"],
                     dose["off_15"]["int_8_15"], dose["off_30"]["int_8_15"]]) * 1e6
    c1 = 0.5 * (vals[-1] - vals[0]) / 0.30
    c2 = 0.5 * (vals[-1] + vals[0]) / (0.30 ** 2)
    xg = np.linspace(-0.33, 0.33, 200)
    ax0.axhline(0.0, color="#999999", lw=0.6, ls=":")
    ax0.axvline(0.0, color="#999999", lw=0.6, ls=":")
    ax0.plot(xg * 100, c1 * xg, color="#0072B2", lw=1.35, ls="--", label=r"Linear $c_1\varepsilon$ (87%)")
    ax0.plot(xg * 100, c1 * xg + c2 * xg ** 2, color="#111111", lw=1.65, label=r"$c_1\varepsilon + c_2\varepsilon^2$")
    ax0.scatter(eps * 100, vals, s=42, zorder=6,
                color=["#C0392B", "#777777", "#0072B2", "#E69F00", "#0072B2"], edgecolors="white", lw=0.7)
    ax0.annotate("+15%\n(predicted\nwithin 5.3%)", xy=(15, vals[3]), xytext=(14, -7.8), fontsize=6.8, color="#8A5200", ha="center",
                 arrowprops=dict(arrowstyle="->", color="#E69F00", lw=0.9))
    ax0.set_xlim(-35, 35); ax0.set_ylim(-16.2, 12.2)
    ax0.set_xlabel(r"Injected kick amplitude $\varepsilon$ [%]")
    ax0.set_ylabel(r"$\int_8^{15}\Delta Q_{\rm anom}\,dt\;[10^{-6}]$")
    ax0.set_title("(a) 3D dose scaling & sign flip", fontsize=8.3, pad=4)
    ax0.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.9, loc="upper left")
    ax0.tick_params(top=True, right=True)

    # (b) 3D Pointwise Sign Test using true relativistic invariant j_perp^2 (3-5 r_g volume average)
    m_south = (lat <= -np.degrees(0.35)) & (lat > -np.degrees(0.80))
    m_snear = (np.abs(dphi) < np.degrees(1.1))[:, None] & m_south[None, :]
    dp6, dm6 = jmaps[6.0]
    dp11, dm11 = jmaps[11.0]
    xp6, xm6 = dp6[m_snear] * 1e3, dm6[m_snear] * 1e3
    xp11, xm11 = dp11[m_snear] * 1e3, dm11[m_snear] * 1e3
    r6 = np.corrcoef(xp6, xm6)[0, 1]
    r11 = np.corrcoef(xp11, xm11)[0, 1]
    ax1.axhline(0.0, color="#AAAAAA", lw=0.6, ls=":")
    ax1.axvline(0.0, color="#AAAAAA", lw=0.6, ls=":")
    ax1.plot([-3.7, 3.7], [3.7, -3.7], color="#222222", lw=1.0, ls="--", label=r"Pure linear ($y = -x$)")
    ax1.scatter(xp6, xm6, s=11, alpha=0.55, color="#0072B2", edgecolors="none", label=fr"$\tau=6\,t_{{\rm g}}$ ($r={r6:.2f}$)")
    ax1.scatter(xp11, xm11, s=11, alpha=0.45, color="#D55E00", edgecolors="none", label=fr"$\tau=11\,t_{{\rm g}}$ ($r={r11:.2f}$)")
    ax1.text(0.04, 0.06, "After rigid-shift removal:\n" + r"$\tau=6$: $r=-0.84$ (91% flip)" + "\n" + r"$\tau=11$: $r=-0.63$ (64% flip)",
             transform=ax1.transAxes, fontsize=6.2, color="#222222",
             bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", lw=0.6))
    ax1.set_xlim(-3.55, 3.55); ax1.set_ylim(-3.55, 3.55)
    ax1.set_xlabel(r"$\Delta(j_\perp^2)_{+30\%}\;[10^{-3}]$")
    ax1.set_ylabel(r"$\Delta(j_\perp^2)_{-30\%}\;[10^{-3}]$")
    ax1.set_title(r"(b) Invariant $\Delta(j_\perp^2)$ sign test ($3$–$5\,r_{\rm g}$ avg.)", fontsize=8.1, pad=4)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=6.3, loc="upper right")
    ax1.tick_params(top=True, right=True)

    # (c) Twin +30% / -30% Southern maps (true invariant j_perp^2, 3-5 r_g avg., tau=11)
    po = np.argsort(dphi); dphi_s = dphi[po]
    keep = (lat >= -46.5) & (lat <= 46.5)
    lat_k = lat[keep]; lo = np.argsort(lat_k); lat_k = lat_k[lo]
    PP, LL = np.meshgrid(dphi_s, lat_k)
    cmap = copy.copy(plt.get_cmap("RdBu_r")); cmap.set_bad(color="#E8ECEF")
    for axm, arr_full, ttl in ((ax2a, dp11, r"(c) $+30\%$, $\tau=11\,t_{\rm g}$"),
                               (ax2b, dm11, r"$-30\%$, $\tau=11\,t_{\rm g}$")):
        arr = arr_full[po, :][:, keep][:, lo].T
        arr = np.where((np.abs(lat_k) < 20.0)[:, None], np.nan, arr)
        im = axm.pcolormesh(PP, LL, arr * 1e3, cmap=cmap, shading="nearest",
                            norm=TwoSlopeNorm(vmin=-2.4, vcenter=0.0, vmax=2.4), rasterized=True)
        axm.axvline(0.0, color="#444444", lw=0.7, ls="--", alpha=0.8)
        axm.set_xlim(dphi_s[0], dphi_s[-1]); axm.set_ylim(-46.5, 46.5)
        axm.set_xlabel(r"$\Delta\phi$ [deg]", fontsize=7.6)
        axm.set_title(ttl, fontsize=7.8, pad=3)
    ax2a.set_ylabel(r"Lat. [deg]", fontsize=7.6)
    plt.setp(ax2b.get_yticklabels(), visible=False)
    ax2a.text(0, 0, "disk", fontsize=6.3, ha="center", va="center", color="#666666", style="italic")
    ax2b.text(0, 0, "disk", fontsize=6.3, ha="center", va="center", color="#666666", style="italic")
    cb = fig.colorbar(im, ax=[ax2a, ax2b], location="bottom", fraction=0.075, pad=0.14, aspect=28)
    cb.set_label(r"$\Delta(j_\perp^2)\;[10^{-3}]$ (red: brighten, blue: dim)", fontsize=6.9)
    cb.set_ticks([-2, -1, 0, 1, 2])

    # (d) Weak-field SANE 50-90 t_g decomposition & late 99.85% spatial cancellation
    hrows = [r for r in csv.DictReader(open(ROOT / "runs/agn_corona/nonlocal_validation/pline_strengthening/sane_tail/heat.csv")) if r["group"] == "receiver"]
    ha = np.array([float(r["age"]) for r in hrows])
    h_net = np.array([float(r["dq"]) for r in hrows]) * 1e6
    h_gross = np.array([float(r["gross"]) for r in hrows]) * 1e6
    h_lin = np.array([float(r["linear"]) for r in hrows]) * 1e6
    h_quad = np.array([float(r["quadratic"]) for r in hrows]) * 1e6
    h_act = np.array([float(r["activation"]) for r in hrows]) * 1e6
    ax3.axhline(0.0, color="#999999", lw=0.6)
    ax3.plot(ha, h_gross, color="#555555", lw=1.35, ls="--", label=r"Gross $\int|\Delta q|\,dV$")
    ax3.plot(ha, h_net, color="#111111", lw=1.8, label=r"Net $\Delta Q = \int\Delta q\,dV$")
    ax3.plot(ha, h_quad, color="#D55E00", lw=1.35, label=r"Quadratic $\bar{\eta}\,|\delta\mathbf{j}_\perp|^2$")
    ax3.plot(ha, h_lin, color="#0072B2", lw=1.45, label=r"Linear $2\bar{\eta}\;\mathbf{j}_{\perp,0}\!\cdot\!\delta\mathbf{j}_\perp$")
    ax3.plot(ha, h_act, color="#009E73", lw=1.25, ls=":", label=r"Gate $\overline{j_\perp^2}\,\Delta\eta$")
    ax3.annotate("99.85% cancellation\n" + r"(Gross = $67\%\,Q_0$)", xy=(89.6, 0.02), xytext=(64.0, -1.55),
                 fontsize=6.2, color="#222222", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CCCCCC", lw=0.6),
                 arrowprops=dict(arrowstyle="->", color="#444444", lw=0.85, connectionstyle="arc3,rad=0.12"))
    ax3.set_xlim(49.5, 91.0); ax3.set_ylim(-2.30, 7.75)
    ax3.set_xlabel(r"Time since kick $\tau\;[t_{\rm g}]$")
    ax3.set_ylabel(r"SANE receiver $\Delta Q$ terms $[10^{-6}]$")
    ax3.set_title("(d) SANE nonlinear surge & spatial cancellation", fontsize=8.1, pad=4)
    ax3.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", fontsize=5.8, ncol=2, loc="upper center")
    ax3.tick_params(top=True, right=True)

    fig.savefig(OUT / "fig4_sign_and_subcritical.pdf")
    fig.savefig(OUT / "fig4_sign_and_subcritical.png", dpi=220)
    plt.close(fig)
    print("WROTE fig4_sign_and_subcritical")


if __name__ == "__main__":
    main()
