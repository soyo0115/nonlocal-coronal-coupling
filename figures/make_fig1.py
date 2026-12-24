"""Figure 1: (a) Coronal coupling schematic; (b, c) 2D causal carrier decomposition."""
import os
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Wedge, FancyArrowPatch
import numpy as np

ROOT = Path(os.environ.get("DATA_ROOT", "."))
OUT = ROOT / "manuscripts/nonlocal_coronal_coupling/figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Serif", "font.size": 8.2, "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.7, "axes.edgecolor": "#333333",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "savefig.bbox": "tight",
})
INK, BLUE, RED, TEAL, GRAY = "#111111", "#0072B2", "#D55E00", "#009E73", "#888888"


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


def draw_schematic(ax):
    ax.set_facecolor("#FAFBFD")
    # Disk wedge (slow, beta~30)
    ax.add_patch(Wedge((0, 0), 10.5, -20, 20, width=8.6, facecolor="#F5D7C6", edgecolor="none", alpha=0.85, zorder=1))
    # Magnetized corona shading
    for sgn in (1, -1):
        a1, a2 = (20, 55) if sgn > 0 else (-55, -20)
        ax.add_patch(Wedge((0, 0), 10.5, a1, a2, width=8.6, facecolor="#DCEAF7", edgecolor="none", alpha=0.55, zorder=1))
    # Subtle concentric guide arcs at r=3, 5 r_g so receiver annular sector curvature is unmistakably circular
    for rr in (3.0, 5.0):
        ang = np.linspace(-np.radians(50), np.radians(50), 120)
        ax.plot(rr * np.cos(ang), rr * np.sin(ang), color="#0072B2", lw=0.45, ls=":", alpha=0.45, zorder=2)
    # Receiver sheath annular sector (3-5 r_g, 20-46 deg) drawn smoothly on polar grid
    for sgn in (1, -1):
        th_arc = np.radians(np.linspace(20.0, 46.0, 80) * sgn)
        xs = np.concatenate([3.0 * np.cos(th_arc), 5.0 * np.cos(th_arc[::-1]), [3.0 * np.cos(th_arc[0])]])
        zs = np.concatenate([3.0 * np.sin(th_arc), 5.0 * np.sin(th_arc[::-1]), [3.0 * np.sin(th_arc[0])]])
        ax.fill(xs, zs, facecolor="#0072B2", edgecolor="none", alpha=0.25, zorder=3)
        ax.plot(xs, zs, color="#0072B2", lw=1.15, ls="--", zorder=4)
    # Source shell (6-8 r_g)
    ax.add_patch(Wedge((0, 0), 8.0, -48, 48, width=2.0, facecolor="#D55E00", edgecolor="#A34400", lw=0.9, alpha=0.14, zorder=2))
    for rr in (6.0, 8.0):
        ang = np.linspace(-0.85, 0.85, 100)
        ax.plot(rr * np.cos(ang), rr * np.sin(ang), color="#A34400", lw=0.85, ls=":", zorder=4)
    # Curved coronal field lines (3 per hemisphere) + guided wave arrows
    for sgn in (1, -1):
        for th_base, alpha_l, lw_l in ((24.0, 0.55, 0.7), (33.0, 0.9, 1.0), (42.5, 0.55, 0.7)):
            rline = np.linspace(1.9, 9.9, 160)
            thl = np.radians(sgn * (th_base + 15.0 * np.exp(-(rline - 1.9) / 3.8)))
            ax.plot(rline * np.cos(thl), rline * np.sin(thl), color="#2B5B84", lw=lw_l, alpha=alpha_l, zorder=5)
        ax.annotate("", xy=(3.65 * np.cos(np.radians(sgn * 37)), 3.65 * np.sin(np.radians(sgn * 37))),
                    xytext=(6.65 * np.cos(np.radians(sgn * 31)), 6.65 * np.sin(np.radians(sgn * 31))),
                    arrowprops=dict(arrowstyle="-|>", color="#0072B2", lw=1.7, connectionstyle="arc3,rad=%.2f" % (0.16 * sgn)), zorder=7)
    ax.add_patch(Circle((0, 0), 1.87, facecolor="#111111", edgecolor="#333333", lw=0.8, zorder=10))
    ax.text(7.15, 0.0, "Slow disk\n" + r"($v_{\rm A}\!\sim\!0.03\,c$)", fontsize=6.7, ha="center", va="center", color="#7A3200", zorder=9)
    ax.text(7.25, 5.1, "Source\n" + "(6\u20138 " + r"$r_{\rm g}$)", fontsize=6.8, ha="center", va="center", color="#A34400", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FAFBFD", ec="none", alpha=0.8), zorder=9)
    ax.text(2.85, 4.85, "Inner corona\n" + "(3\u20135 " + r"$r_{\rm g}$)", fontsize=6.8, ha="center", va="center", color="#004C78", fontweight="bold", zorder=9)
    ax.text(7.05, -4.15, "Fast corona\n" + r"($v_{\rm A}\!\sim\!0.6\,c$)", fontsize=6.7, ha="center", va="center", color="#004C78",
            bbox=dict(boxstyle="round,pad=0.12", fc="#FAFBFD", ec="none", alpha=0.8), zorder=9)
    ax.text(0.35, -6.15, r"Twin runs: $\Delta Q = Q_{\rm event} - Q_{\rm control}$", fontsize=6.5, color="#222222",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#BBBBBB", lw=0.6), zorder=11)
    ax.set_xlim(0.0, 10.4); ax.set_ylim(-6.75, 6.45)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$R\;[r_{\rm g}]$"); ax.set_ylabel(r"$z\;[r_{\rm g}]$")
    ax.set_title("(a) Controlled twin-run geometry", fontsize=8.3, pad=4)


def plot_epoch(ax, ep, t0, title, scale, ylim, legend=False):
    base = ROOT / "runs/agn_corona/nonlocal_validation/cpu_staged/geometry_reference"
    a_ev, d_ev = rec_diff(base / f"{ep}/strong/strong.hst", base / f"calibrated_geometry/{ep}/C/C.hst", t0)
    a_fb, d_fb = rec_diff(base / f"replay/{ep}/fields/full/full.hst", base / f"replay/{ep}/fields/C/C.hst", t0)
    a_ga, d_ga = rec_diff(
        base / f"replay/switch_off_extensions/complement_{ep}/runs/complement_fixed_E/complement_fixed_E.hst",
        base / f"replay/switch_off_extensions/complement_{ep}/runs/C/C.hst", t0,
    )
    a_sc, d_sc = rec_diff(base / f"calibrated_geometry/{ep}/A_minus/A_minus.hst", base / f"calibrated_geometry/{ep}/C/C.hst", t0)
    d_sum = d_fb + np.interp(a_fb, a_ga, d_ga)
    ax.axvspan(5.4, 10.0, color="#EEF5FA", zorder=0)
    ax.axhline(0.0, color="#999999", lw=0.6)
    ax.plot(a_ev, d_ev * scale, color=INK, lw=1.8, label="Resistive event", zorder=5)
    ax.plot(a_fb, d_fb * scale, color=BLUE, lw=1.35, ls="--", label=r"Magnetic imprint ($\delta\mathbf{B}$)", zorder=4)
    ax.plot(a_ga, d_ga * scale, color=RED, lw=1.3, ls="-.", label=r"Gas complement", zorder=3)
    ax.plot(a_fb, d_sum * scale, color=TEAL, lw=1.45, label=r"$\delta\mathbf{B}$ + gas sum", zorder=4)
    ax.plot(a_sc, d_sc * scale, color=GRAY, lw=1.15, ls=":", label=r"Toroidal $B_\phi$ loss", zorder=2)
    ax.set_xlim(4.8, 10.2); ax.set_ylim(*ylim)
    ax.set_xlabel(r"Time since onset $\tau\;[t_{\rm g}]$")
    ax.set_title(title, fontsize=8.3, pad=4)
    if legend:
        ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#CCCCCC", fontsize=7.1, loc="lower left")


def main():
    fig = plt.figure(figsize=(7.2, 2.85), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.0, 1.0])
    ax0, ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[0, 2])
    draw_schematic(ax0)
    plot_epoch(ax1, "626", 626.000367401838, r"(b) Early brightening ($t_0\simeq 626\,t_{\rm g}$)", 1e9, (-3.6, 2.35), legend=True)
    plot_epoch(ax2, "652", 652.0000872162393, r"(c) Dimming ($t_0\simeq 652\,t_{\rm g}$)", 1e8, (-1.15, 0.55), legend=False)
    ax1.set_ylabel(r"Inner-corona $\Delta Q\;[10^{-9}]$")
    ax2.set_ylabel(r"Inner-corona $\Delta Q\;[10^{-8}]$")
    fig.savefig(OUT / "fig1_concept_carrier.pdf")
    fig.savefig(OUT / "fig1_concept_carrier.png", dpi=220)
    plt.close(fig)
    print("WROTE fig1_concept_carrier")


if __name__ == "__main__":
    main()
