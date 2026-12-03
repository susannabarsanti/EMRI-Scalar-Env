"""3D plots of the largest fully valid box found by cut_grid.py.

Reads, from the folder given on the command line (default: current folder):
    mask3d_A.npz, mask3d_B.npz     validity masks (saved earlier)
    fewnodes_A.npz, fewnodes_B.npz node positions in (a, p, e), with p_lso
    box_limits.json                box index ranges, written by cut_grid.py

Writes:
    plot3_largest_box.png            grid coordinates (u, w, z), shades of blue
    plot4_largest_box_physical.png   physical coordinates (a, e, log10(p - p_sep)), red / orange

Usage:  python plot_box.py [folder]
"""
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
outputs = folder / "outputs"                    # .json and .npz files are saved and read here
outputs.mkdir(exist_ok=True)
plots = folder / "plots"                        # figures (.png) are saved here
plots.mkdir(exist_ok=True)

masks = {k: np.load(outputs / f"mask3d_{k}.npz") for k in "AB"}

with open(outputs / "box_limits.json") as f:
    _limits = json.load(f)
boxes = {name: {"size": v["size"], "i": tuple(v["i"]), "j": tuple(v["j"]), "k": tuple(v["k"])}
         for name, v in _limits.items()}                       # same structure largest_box() returns


# ------------------------------------------------------------------ 3D plots of the largest valid box
# Two figures, built by the same function:
#   plot3_largest_box.png            FEW's grid coordinates (u, w, z), each scaled to [0, 1]: shades of blue.
#                                    The box is a true rectangular block here.
#   plot4_largest_box_physical.png   physical coordinates (a, e, log10(p - p_sep)): red (A) / orange (B).
#                                    The same box is curved here, because the grid is distorted by the maps.
# Excluded nodes are grey in both. Nodes are thinned so the figures stay light.
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

USE_TEX = False                                      # True needs a real LaTeX installation
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
OUTSIDE = "#a9a8a2"                                  # excluded points: grey
COLOR_GRID = {"A": "#1d4f9c", "B": "#5a9be6"}        # (u, w, z) figure: dark blue (A), light blue (B)
COLOR_PHYS = {"A": "#c8372d", "B": "#f28c28"}        # physical figure: red (A, near the separatrix), orange (B, far)
STRIDE_GREY = {"A": (8, 6, 6), "B": (6, 4, 4)}       # thinning per axis (u, w, z) for the excluded (grey) nodes: sparse
STRIDE_OUT = {"A": (3, 2, 2), "B": (2, 1, 1)}        # thinning for valid nodes outside the crop box
STRIDE_IN = {"A": (6, 4, 4), "B": (4, 2, 2)}         # coarser for nodes inside it, so the box does not hide the rest
REGION_NAME = {"A": "region A (near the separatrix)", "B": "region B (far from the separatrix)"}

plt.rcParams.update({
    "text.usetex": USE_TEX, "mathtext.fontset": "cm", "font.family": "serif" if USE_TEX else "DejaVu Sans",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "grid.color": GRID, "axes.titlesize": 12, "axes.titleweight": "normal",
    "font.size": 11,
})

# node positions in physical space, saved by grids_buildup.py (same order as the masks)
nodes = {k: np.load(outputs / f"fewnodes_{k}.npz") for k in "AB"}


def grid_coords(name):
    """(u, w, z) of every node, each scaled to [0, 1], as three arrays of the mask's shape."""
    nu, nw, nz = masks[name]["mask3d"].shape
    I, J, K = np.meshgrid(np.arange(nu) / (nu - 1), np.arange(nw) / (nw - 1), np.arange(nz) / (nz - 1), indexing="ij")
    return I, J, K


def physical_coords(name):
    """(a, e, log10(p - p_sep)) of every node, as three arrays of the mask's shape."""
    shape = masks[name]["mask3d"].shape
    d = nodes[name]
    return (d["a"].reshape(shape), d["e"].reshape(shape),
            np.log10((d["p"] - d["p_lso"]).reshape(shape)))


def box_figure(coords, colors, labels, title, outfile, view=(20, -58)):
    fig = plt.figure(figsize=(13, 6.2))
    for col, name in enumerate(boxes):
        mask = masks[name]["mask3d"]
        nu, nw, nz = mask.shape
        (i0, i1), (j0, j1), (k0, k1) = boxes[name]["i"], boxes[name]["j"], boxes[name]["k"]
        X, Y, Z = coords(name)

        I, J, K = np.meshgrid(np.arange(nu), np.arange(nw), np.arange(nz), indexing="ij")
        in_box = (I >= i0) & (I < i1) & (J >= j0) & (J < j1) & (K >= k0) & (K < k1)

        thin_grey = np.zeros(mask.shape, dtype=bool)
        thin_grey[::STRIDE_GREY[name][0], ::STRIDE_GREY[name][1], ::STRIDE_GREY[name][2]] = True
        thin_out = np.zeros(mask.shape, dtype=bool)
        thin_out[::STRIDE_OUT[name][0], ::STRIDE_OUT[name][1], ::STRIDE_OUT[name][2]] = True
        thin_in = np.zeros(mask.shape, dtype=bool)
        thin_in[::STRIDE_IN[name][0], ::STRIDE_IN[name][1], ::STRIDE_IN[name][2]] = True

        groups = [(~mask & thin_grey, OUTSIDE, 0.22, 3),                # excluded by Lorenzo's box (sparse)
                  (mask & ~in_box & thin_out, colors[name], 0.45, 6),   # valid, but not in the crop box
                  (mask & in_box & thin_in, colors[name], 0.85, 7)]     # valid and inside the crop box

        ax = fig.add_subplot(1, 2, col + 1, projection="3d")
        for sel, colr, alpha, size in groups:
            ax.scatter(X[sel], Y[sel], Z[sel], s=size, color=colr, alpha=alpha, lw=0,
                       depthshade=False, rasterized=True)

        # the 6 faces of the crop box as translucent surfaces, drawn through the nodes along their borders
        # (flat in grid coordinates, curved in physical coordinates), then the 12 edges on top
        def loop(ii, jj, kk):
            return np.column_stack([X[ii, jj, kk], Y[ii, jj, kk], Z[ii, jj, kk]])

        ri, rj, rk = np.arange(i0, i1), np.arange(j0, j1), np.arange(k0, k1)
        faces = []
        for iv in (i0, i1 - 1):                                   # faces of constant u: loop over (w, z)
            faces.append(np.vstack([loop(iv, rj, k0), loop(iv, j1 - 1, rk), loop(iv, rj[::-1], k1 - 1), loop(iv, j0, rk[::-1])]))
        for jv in (j0, j1 - 1):                                   # faces of constant w: loop over (u, z)
            faces.append(np.vstack([loop(ri, jv, k0), loop(i1 - 1, jv, rk), loop(ri[::-1], jv, k1 - 1), loop(i0, jv, rk[::-1])]))
        for kv in (k0, k1 - 1):                                   # faces of constant z: loop over (u, w)
            faces.append(np.vstack([loop(ri, j0, kv), loop(i1 - 1, rj, kv), loop(ri[::-1], j1 - 1, kv), loop(i0, rj[::-1], kv)]))
        ax.add_collection3d(Poly3DCollection(faces, facecolors=colors[name], edgecolors="none", alpha=0.10))

        for jv in (j0, j1 - 1):
            for kv in (k0, k1 - 1):
                ax.plot(X[i0:i1, jv, kv], Y[i0:i1, jv, kv], Z[i0:i1, jv, kv], color=INK, lw=1.8)
        for iv in (i0, i1 - 1):
            for kv in (k0, k1 - 1):
                ax.plot(X[iv, j0:j1, kv], Y[iv, j0:j1, kv], Z[iv, j0:j1, kv], color=INK, lw=1.8)
        for iv in (i0, i1 - 1):
            for jv in (j0, j1 - 1):
                ax.plot(X[iv, jv, k0:k1], Y[iv, jv, k0:k1], Z[iv, jv, k0:k1], color=INK, lw=1.8)

        ax.set_xlim(X.min(), X.max()); ax.set_ylim(Y.min(), Y.max()); ax.set_zlim(Z.min(), Z.max())
        ax.set_xlabel(labels[0], labelpad=8)
        ax.set_ylabel(labels[1], labelpad=8)
        ax.set_zlabel(labels[2], labelpad=8)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(plt.MaxNLocator(5))        # fewer ticks, so labels do not overlap
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=view[0], azim=view[1])
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1, 1, 1, 0))
        keep = boxes[name]["size"] / mask.sum()
        ax.set_title(f"{REGION_NAME[name]}\nbox keeps {keep:.0%} of the valid nodes", pad=-4)

    c = colors["A"]
    handles = [Line2D([], [], marker="o", ls="", color=OUTSIDE, label=r"outside Lorenzo's box"),
               Line2D([], [], marker="o", ls="", color=c, alpha=0.5, label=r"valid, outside the crop box"),
               Line2D([], [], marker="o", ls="", color=c,
                      label=r"valid, inside the crop box (region A dark, region B light)" if colors is COLOR_GRID
                      else r"valid, inside the crop box (A red, B orange)"),
               Line2D([], [], color=INK, lw=1.8, label=r"crop box")]
    fig.suptitle(title, fontsize=13, fontweight="normal")
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=10)
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    fig.savefig(plots / outfile, dpi=200)
    plt.close(fig)
    print("wrote", outfile)


box_figure(grid_coords, COLOR_GRID,
           (r"$u$ (radial)", r"$w$ (eccentricity)", r"$z$ (spin)"),
           r"Largest fully valid box in FEW's grid coordinates $(u, w, z)$",
           "plot3_largest_box.png")

box_figure(physical_coords, COLOR_PHYS,
           (r"spin $a$", r"eccentricity $e$", r"$\log_{10}(p - p_{\rm sep})$"),
           r"The same box in physical coordinates $(a, e, p - p_{\rm sep})$",
           "plot4_largest_box_physical.png", view=(22, -62))


# ------------------------------------------------------------------ 2D projections of the valid nodes
# For each pair of grid axes, the colour of a cell is the FRACTION OF VALID NODES along the third axis
# (mean of the mask over that axis). 1 = every node behind this cell is valid, 0 = none is.
# The rectangle is the crop box seen from that side. Valid cells outside it are what the crop cuts.
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

CMAP = LinearSegmentedColormap.from_list("valid", [SURFACE, "#a9c8f0", "#1d4f9c"])
PAIRS = [("u", "w", 2), ("u", "z", 1), ("w", "z", 0)]      # (x axis, y axis, axis averaged over)
AXIS_NUM = {"u": 0, "w": 1, "z": 2}
AXIS_LABEL = {"u": r"$u$ (radial)", "w": r"$w$ (eccentricity)", "z": r"$z$ (spin)"}

fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4), sharex=False, gridspec_kw={"hspace": 0.55})
for row, name in enumerate(boxes):
    mask = masks[name]["mask3d"]
    ranges = {"u": boxes[name]["i"], "w": boxes[name]["j"], "z": boxes[name]["k"]}
    for col, (ax_x, ax_y, avg_axis) in enumerate(PAIRS):
        ax = axes[row, col]
        frac = mask.mean(axis=avg_axis)                      # shape (n_first_axis, n_second_axis)
        nx, ny = mask.shape[AXIS_NUM[ax_x]], mask.shape[AXIS_NUM[ax_y]]
        xs, ys = np.linspace(0, 1, nx), np.linspace(0, 1, ny)
        im = ax.pcolormesh(xs, ys, frac.T, cmap=CMAP, vmin=0, vmax=1, shading="nearest", rasterized=True)

        x0, x1 = ranges[ax_x][0] / (nx - 1), (ranges[ax_x][1] - 1) / (nx - 1)
        y0, y1 = ranges[ax_y][0] / (ny - 1), (ranges[ax_y][1] - 1) / (ny - 1)
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=INK, lw=1.8))

        ax.set_xlabel(AXIS_LABEL[ax_x])
        ax.set_ylabel(AXIS_LABEL[ax_y])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.grid(False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if col == 1:
            ax.set_title(REGION_NAME[name], pad=14)

cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.09, aspect=45)
cbar.set_label("fraction of valid nodes along the projected axis")
fig.suptitle(r"Valid nodes projected onto the grid planes, with the crop box", fontsize=13, fontweight="normal")
fig.savefig(plots / "plot5_projections.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote plot5_projections.png")


# ------------------------------------------------------------------ 2D projections in physical coordinates
# The nodes do not sit on a regular grid in (a, e, p - p_sep), so instead of averaging along an axis we
# bin the nodes in each plane and colour each bin by the FRACTION OF ITS NODES THAT ARE VALID.
# White = no node falls in that bin. The black contour outlines the bins that contain at least one node of
# the crop box, i.e. the shadow of the box on that plane.
CMAP_PHYS = LinearSegmentedColormap.from_list("valid_phys", [SURFACE, "#f6b36f", "#c8372d"])
CMAP_PHYS.set_bad(SURFACE)
PHYS_AXES = {"a": (0, r"spin $a$"), "e": (1, r"eccentricity $e$"), "dp": (2, r"$\log_{10}(p - p_{\rm sep})$")}
PHYS_PAIRS = [("a", "e"), ("a", "dp"), ("e", "dp")]
NBINS = 36


def bin_edges(v, max_discrete=80):
    """Bin edges for one axis. A few distinct values (the spin, and e in region B, take only as many values
    as the grid has nodes on that axis) get one bin each, so no bin is empty; otherwise equal-width bins."""
    vals = np.unique(np.round(v, 9))
    if vals.size <= max_discrete:
        mid = 0.5 * (vals[1:] + vals[:-1])
        return np.concatenate(([vals[0] - (mid[0] - vals[0])], mid, [vals[-1] + (vals[-1] - mid[-1])]))
    return np.linspace(v.min(), v.max(), NBINS + 1)

fig, axes = plt.subplots(2, 3, figsize=(12.5, 8.4), gridspec_kw={"hspace": 0.55})
for row, name in enumerate(boxes):
    mask = masks[name]["mask3d"]
    nu, nw, nz = mask.shape
    (i0, i1), (j0, j1), (k0, k1) = boxes[name]["i"], boxes[name]["j"], boxes[name]["k"]
    coords = physical_coords(name)                                       # (a, e, log10(p - p_sep))
    I, J, K = np.meshgrid(np.arange(nu), np.arange(nw), np.arange(nz), indexing="ij")
    in_box = (I >= i0) & (I < i1) & (J >= j0) & (J < j1) & (K >= k0) & (K < k1)

    for col, (ax_x, ax_y) in enumerate(PHYS_PAIRS):
        ax = axes[row, col]
        x = coords[PHYS_AXES[ax_x][0]].ravel()
        y = coords[PHYS_AXES[ax_y][0]].ravel()
        xe, ye = bin_edges(x), bin_edges(y)

        total, _, _ = np.histogram2d(x, y, bins=(xe, ye))
        valid, _, _ = np.histogram2d(x, y, bins=(xe, ye), weights=mask.ravel().astype(float))
        boxed, _, _ = np.histogram2d(x, y, bins=(xe, ye), weights=in_box.ravel().astype(float))

        with np.errstate(invalid="ignore", divide="ignore"):
            frac_valid = np.where(total > 0, valid / total, np.nan)
            occupied = (boxed > 0).astype(float)                         # 1 where the bin holds at least one crop-box node

        im = ax.pcolormesh(xe, ye, frac_valid.T, cmap=CMAP_PHYS, vmin=0, vmax=1, rasterized=True)
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        ax.contour(xc, yc, occupied.T, levels=[0.5], colors=INK, linewidths=1.8)

        ax.set_xlabel(PHYS_AXES[ax_x][1])
        ax.set_ylabel(PHYS_AXES[ax_y][1])
        ax.grid(False)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        if col == 1:
            ax.set_title(REGION_NAME[name], pad=14)

cbar = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.04, pad=0.09, aspect=45)
cbar.set_label("fraction of the nodes in each bin that are valid")
fig.suptitle(r"Valid nodes projected onto the physical planes, with the crop box", fontsize=13, fontweight="normal")
fig.savefig(plots / "plot6_projections_physical.png", dpi=200, bbox_inches="tight")
plt.close(fig)
print("wrote plot6_projections_physical.png")
