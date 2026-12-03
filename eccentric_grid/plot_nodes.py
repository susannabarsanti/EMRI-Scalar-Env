"""Plots of FEW's node clouds against Lorenzo's validity box.

Reads fewnodes_A.npz and fewnodes_B.npz (saved by grids_buildup.py) and writes
    plot1_slice_fractions.png   valid fraction per slice, along each grid axis
    plot2_p_e_plane.png         nodes in the (p - p_sep, e) plane at fixed spin

The .npz files must contain: a, p, e, u, inside, p_lso  (flat arrays, C order over (u, w, z)).

Usage:  python plot_nodes.py [folder_with_npz_files]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# Math labels use matplotlib's built-in LaTeX-style renderer (Computer Modern fonts), which needs no
# LaTeX installation. Set USE_TEX = True to use a real LaTeX install instead (slower, must be installed).
USE_TEX = False

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
outputs = folder / "outputs"                    # .json and .npz files are saved and read here
outputs.mkdir(exist_ok=True)
plots = folder / "plots"                        # figures (.png) are saved here
plots.mkdir(exist_ok=True)

DIMS = {"A": (129, 65, 65), "B": (65, 33, 33)}      # (u, w, z) node counts of FEW's regions
COLOR = {"A": "#c8372d", "B": "#f28c28"}            # A (near the separatrix): red, B (far): orange
OUTSIDE = "#d4d3cf"                                  # excluded points: light grey

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"

plt.rcParams.update({
    "text.usetex": USE_TEX, "mathtext.fontset": "cm", "font.family": "serif" if USE_TEX else "DejaVu Sans",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "normal", "axes.titlelocation": "center",
})

data = {k: np.load(outputs / f"fewnodes_{k}.npz") for k in "AB"}

REGION_LABEL = {"A": r"region A (near the separatrix)", "B": r"region B (far from the separatrix)"}


# ------------------------------------------------------------------ Plot 1
fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), sharey=True)
axis_titles = {"u": r"radial axis $u$", "w": r"eccentricity axis $w$", "z": r"spin axis $z$"}

for col, (axis_name, reduce_axes) in enumerate([("u", (1, 2)), ("w", (0, 2)), ("z", (0, 1))]):
    ax = axes[col]
    for name in "AB":
        mask3d = data[name]["inside"].reshape(DIMS[name])
        frac = mask3d.mean(axis=reduce_axes)
        pos = np.linspace(0, 1, frac.size)          # same 0..1 scale for both regions
        ax.plot(pos, frac, color=COLOR[name], lw=2)
        ax.annotate(f"{frac.max():.2f}", (pos[frac.argmax()], frac.max()), xytext=(0, 6),
                    textcoords="offset points", ha="center", fontsize=9, color=INK2)
    ax.axhline(1.0, color=INK2, lw=1, ls=(0, (4, 3)))
    ax.set_ylim(-0.02, 1.12)
    ax.set_xlabel(rf"position along ${axis_name}$ (0 to 1)")
    ax.set_title(axis_titles[axis_name])
axes[0].set_ylabel("fraction of valid nodes in the slice")

handles = [Line2D([], [], color=COLOR["A"], lw=2, label=REGION_LABEL["A"]),
           Line2D([], [], color=COLOR["B"], lw=2, label=REGION_LABEL["B"]),
           Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label="fully valid slice")]
fig.suptitle(r"Fraction of FEW grid nodes inside Lorenzo's box, slice by slice (numbers: best slice)",
             fontsize=13, fontweight="normal")
fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.08, 1, 0.94))
fig.savefig(plots / "plot1_slice_fractions.png", dpi=200)


# ------------------------------------------------------------------ Plot 2
target_spins = [0.9, -0.9]
fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)

for ax, a_target in zip(axes, target_spins):
    for name in "AB":
        d = data[name]
        shape = DIMS[name]
        a3 = d["a"].reshape(shape)
        k = np.argmin(np.abs(a3[0, 0, :] - a_target))         # spin depends on z only
        sl = lambda key: d[key].reshape(shape)[:, :, k].ravel()
        dp = sl("p") - sl("p_lso")
        e, ok = sl("e"), sl("inside")
        ax.scatter(dp[~ok], e[~ok], s=7, color=OUTSIDE, lw=0, rasterized=True, zorder=2)
        ax.scatter(dp[ok], e[ok], s=7, color=COLOR[name], lw=0, rasterized=True, zorder=3)
        spin_shown = a3[0, 0, k]
    ax.axhline(0.5, color=INK2, lw=1, ls=(0, (4, 3)), zorder=4)
    ax.text(1.1e-3, 0.505, r"Lorenzo's limit $e = 0.5$", fontsize=9, color=INK2, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel(r"$p - p_{\rm sep}$")
    kind = "prograde" if spin_shown > 0 else "retrograde"
    ax.set_title(rf"$a = {spin_shown:+.3f}$ ({kind})")
axes[0].set_ylabel(r"eccentricity $e$")

handles = [Line2D([], [], marker="o", ls="", color=COLOR["A"], label=r"region A, inside the box"),
           Line2D([], [], marker="o", ls="", color=COLOR["B"], label=r"region B, inside the box"),
           Line2D([], [], marker="o", ls="", color=OUTSIDE, label=r"outside the box"),
           Line2D([], [], color=INK2, lw=1, ls=(0, (4, 3)), label=r"$e = 0.5$ limit")]
fig.suptitle(r"FEW nodes in the $(p - p_{\rm sep},\, e)$ plane at fixed spin", fontsize=13, fontweight="normal")
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
fig.tight_layout(rect=(0, 0.07, 1, 0.94))
fig.savefig(plots / "plot2_p_e_plane.png", dpi=200)
print("wrote plot1_slice_fractions.png and plot2_p_e_plane.png")
