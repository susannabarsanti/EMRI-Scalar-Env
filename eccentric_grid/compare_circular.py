"""Compare Lorenzo's fit at e = 0 with the circular scalar-flux tables of the repo.

Why: an eccentric flux must reduce to the circular one when e -> 0. The circular class
(KerrCircEqFluxScalar) uses tabA_ScalarKerr.dat and tabB_ScalarKerr.dat, with the total energy flux
F = column 4 (horizon) + column 5 (infinity), as in mew/flux.py. If Lorenzo's fit uses the same charge
normalisation, the ratio  Edot_Lorenzo(a, p, e=0) / F  must be 1. A constant ratio of about 4 means his fluxes
are 4 times larger, i.e. a factor 1/4 is needed to make the two classes agree in the circular limit.

For circular orbits everything is closed-form, so FEW is not needed here:
    x = |1 / (p^1.5 + a)|^(2/3)             (a < 0: retrograde)
    x_LSO = same with p = p_ISCO(a)         (Bardeen-Press-Teukolsky ISCO)
    u_L = x / x_LSO                          (e = 0, so the factor (1 + e) is 1)

Reads   the two tables in mew/data (searched automatically, or give the folder as the first argument)
Writes  plots/compare_circular_ratio.png
Usage:  python compare_circular.py [folder_with_the_tab_files]
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from lorenzo_fit import Edot, A_MAX, U_L_MIN, U_L_MAX

here = Path(__file__).resolve().parent


# ---------------------------------------------------------------- find the circular tables
def find_tables():
    candidates = [Path(sys.argv[1])] if len(sys.argv) > 1 else []
    candidates += [here.parent / "mew" / "data",                                # grid_building inside ModifiedEMRIWaveforms
                   here.parent / "ModifiedEMRIWaveforms" / "mew" / "data",      # grid_building next to ModifiedEMRIWaveforms
                   here / "mew" / "data"]
    for folder in candidates:
        if (folder / "tabA_ScalarKerr.dat").exists() and (folder / "tabB_ScalarKerr.dat").exists():
            return folder
    raise FileNotFoundError("tabA_ScalarKerr.dat / tabB_ScalarKerr.dat not found. Looked in:\n  "
                            + "\n  ".join(str(c) for c in candidates)
                            + "\nGive the folder that contains them as the first argument.")


# ---------------------------------------------------------------- circular-orbit helpers (closed form)
def isco(a_signed):
    """Radius of the innermost stable circular orbit; a_signed < 0 is retrograde."""
    aa = np.abs(a_signed)
    z1 = 1 + (1 - aa**2) ** (1 / 3) * ((1 + aa) ** (1 / 3) + (1 - aa) ** (1 / 3))
    z2 = np.sqrt(3 * aa**2 + z1**2)
    sign = np.where(a_signed >= 0, -1.0, 1.0)              # prograde: minus, retrograde: plus
    return 3 + z2 + sign * np.sqrt((3 - z1) * (3 + z1 + 2 * z2))


def u_lorenzo_circular(a, p):
    x = np.abs(1.0 / (p**1.5 + a)) ** (2 / 3)
    x_lso = np.abs(1.0 / (isco(a) ** 1.5 + a)) ** (2 / 3)
    return x / x_lso


# ---------------------------------------------------------------- compare
folder = find_tables()
print("circular tables from", folder)

results = {}
for name in "AB":
    d = np.loadtxt(folder / f"tab{name}_ScalarKerr.dat")
    a, p = d[:, 0], d[:, 1]
    F_table = d[:, 4] + d[:, 5]                            # horizon + infinity, as in mew/flux.py
    u = u_lorenzo_circular(a, p)
    inside = (np.abs(a) <= A_MAX) & (u >= U_L_MIN) & (u <= U_L_MAX)    # where the fit is valid
    ratio = Edot(a[inside], u[inside], 0.0, p[inside]) / F_table[inside]
    results[name] = dict(a=a[inside], dp=p[inside] - isco(a[inside]), ratio=ratio)

    print(f"\ntab{name}: {len(a)} rows, {inside.sum()} inside the validity box of the fit")
    print(f"   Lorenzo / table:  median {np.median(ratio):.4f}   16-84% [{np.percentile(ratio, 16):.4f}, {np.percentile(ratio, 84):.4f}]"
          f"   min {ratio.min():.4f}   max {ratio.max():.4f}")
    print(f"   within 1% of 4: {100 * np.mean(np.abs(ratio / 4 - 1) < 0.01):.1f}%    "
          f"within 5% of 4: {100 * np.mean(np.abs(ratio / 4 - 1) < 0.05):.1f}%")

allratio = np.concatenate([r["ratio"] for r in results.values()])
print(f"\nboth tables: median ratio {np.median(allratio):.4f}  ->  factor to apply to Lorenzo's fluxes: {1 / np.median(allratio):.4f}")

# ---------------------------------------------------------------- one representative plot
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLOR = {"A": "#c8372d", "B": "#f28c28"}
plt.rcParams.update({
    "mathtext.fontset": "cm", "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 11,
})

fig, ax = plt.subplots(figsize=(9.5, 5.6))
for name in "AB":
    r = results[name]
    ax.scatter(r["dp"], r["ratio"], s=9, color=COLOR[name], alpha=0.55, lw=0, rasterized=True)
ax.axhline(4, color=INK, lw=1.3, ls=(0, (4, 3)))
ax.axhline(1, color=INK2, lw=1.0, ls=(0, (1, 2)))
ax.text(0.01, 4.08, "ratio = 4", transform=ax.get_yaxis_transform(), fontsize=9.5, color=INK, va="bottom")
ax.text(0.01, 1.08, "ratio = 1 (same normalisation)", transform=ax.get_yaxis_transform(), fontsize=9.5, color=INK2, va="bottom")
ax.set_xscale("log")
ax.set_ylim(0, 4.8)
ax.set_xlabel(r"$p - p_{\rm ISCO}$")
ax.set_ylabel(r"Lorenzo's fit at $e=0$  /  circular table")
ax.set_title(r"Energy flux: Lorenzo's fit at $e = 0$ divided by the circular tables of the repo", fontweight="normal")
ax.text(0.985, 0.55,
        f"median ratio: {np.median(allratio):.3f}\n"
        f"$\\Rightarrow$ factor $1/4$ makes the two agree\n"
        f"({len(allratio)} table points inside the fit's box)",
        transform=ax.transAxes, ha="right", va="top", fontsize=10, color=INK)

handles = [Line2D([], [], marker="o", ls="", color=COLOR["A"], label="tabA_ScalarKerr.dat"),
           Line2D([], [], marker="o", ls="", color=COLOR["B"], label="tabB_ScalarKerr.dat"),
           Line2D([], [], color=INK, lw=1.3, ls=(0, (4, 3)), label="ratio = 4")]
ax.legend(handles=handles, loc="center left", frameon=False, fontsize=10)                          # empty region of the plot
fig.tight_layout()

plots = here / "plots"
plots.mkdir(exist_ok=True)
fig.savefig(plots / "compare_circular_ratio.png", dpi=200)
print("\nwrote", plots / "compare_circular_ratio.png")
