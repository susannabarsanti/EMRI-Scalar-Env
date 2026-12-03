import numpy as np

import sys
from pathlib import Path

# need to load the 3dmask 

folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(".")
outputs = folder / "outputs"                    # .json and .npz files are saved and read here
outputs.mkdir(exist_ok=True)
mask3d = {}

def load_3dmask(folder):
    mask3d = {
        k: np.load(folder / f"mask3d_{k}.npz")
        for k in "AB"
    }
    return mask3d

def longest_true_run(v):
    """(start, stop) of the longest run of consecutive True in a 1D bool array; (0, 0) if none."""

    padded = np.concatenate(([False], v, [False])) # place false at start and end of 1D grid
    edges = np.flatnonzero(np.diff(padded.astype(int)))     # alternating run starts and stops, saves indices of where padded changes from True to False or viceversa
    starts, stops = edges[::2], edges[1::2] # finds indices of start and stop of True - only --> by taking odd/even pairs
    if starts.size == 0: # is the size is null then return 0
        return 0, 0
    k = np.argmax(stops - starts) # find max series of truths 
    return starts[k], stops[k]


def largest_box(mask3d, min_nodes=4):
    """Largest box mask3d[i0:i1, j0:j1, k0:k1] that is all True, with at least min_nodes along each axis."""
    nu, nw, nz = mask3d.shape # lengths of grid as it is already filtered for Lorenzo
    best = {"size": 0}

    for k0 in range(nz): # range of zs, every time we shrink the box to see if we find the largest box
        slab = np.ones((nu, nw), dtype=bool)                # valid for every z in [k0, k1), shape (u, w)
        for k1 in range(k0 + 1, nz + 1):
            slab &= mask3d[:, :, k1 - 1] # for every z dimension bool-sum the grids and see if there are valid points 
            if not slab.any(): # if no True values between k0 and k1 (1st iteration is the full dimensions , second may remove valid nodes) --> break for 
                break                                       # a longer z range can only remove valid nodes --> because summing up will always be false
            if k1 - k0 < min_nodes: # if the number of nodes is smaller than the requirement for functioning of the Spline
                continue

            for j0 in range(nw):
                ok_u = np.ones(nu, dtype=bool)              # valid for every w in [j0, j1)
                for j1 in range(j0 + 1, nw + 1):
                    ok_u &= slab[:, j1 - 1] # for every w dimension bool-sum the array and see if there are valid points (this produces one array)
                    if j1 - j0 < min_nodes:
                        continue
                    i0, i1 = longest_true_run(ok_u) # find the largest u range of Trues
                    if i1 - i0 < min_nodes:
                        break                               # a longer w range can only shrink it
                    size = (i1 - i0) * (j1 - j0) * (k1 - k0)  
                    if size > best["size"]:
                        best = {"size": size, "i": (i0, i1), "j": (j0, j1), "k": (k0, k1)} 

    return best


# --- from here on, outside the function: load the masks, find the box, check it ---------------

masks = load_3dmask(outputs)
boxes = {}                                        # best box of each region, kept for the 3D plot

for name in "AB":
    mask = masks[name]["mask3d"]                  # the boolean array/mask for each region of space
    box = largest_box(mask) # find box

    if box["size"] == 0:
        print(name, ": no valid box with at least 4 nodes along every axis")
        continue

    boxes[name] = box

    (i0, i1), (j0, j1), (k0, k1) = box["i"], box["j"], box["k"]
    print(f"Region {name}: box u[{i0}:{i1}] w[{j0}:{j1}] z[{k0}:{k1}], size {int(box['size'])}, "
          f"fraction of grid: {box['size'] / mask.size:.3f}, fraction of valid nodes: {box['size'] / mask.sum():.3f}")

    # 1. the box is fully valid
    print("  fully valid:", mask[i0:i1, j0:j1, k0:k1].all()) # is the box fully of valid points?

    # 2. every side has at least 4 nodes
    print("  lengths (u, w, z):", i1 - i0, j1 - j0, k1 - k0)

    # 3. it cannot be extended by one node on any face (False = good, unless at the grid edge)
    for label, grown in [
        ("u-low",  (slice(i0 - 1, i1), slice(j0, j1), slice(k0, k1)) if i0 > 0 else None),
        ("u-high", (slice(i0, i1 + 1), slice(j0, j1), slice(k0, k1)) if i1 < mask.shape[0] else None),
        ("w-low",  (slice(i0, i1), slice(j0 - 1, j1), slice(k0, k1)) if j0 > 0 else None),
        ("w-high", (slice(i0, i1), slice(j0, j1 + 1), slice(k0, k1)) if j1 < mask.shape[1] else None),
        ("z-low",  (slice(i0, i1), slice(j0, j1), slice(k0 - 1, k1)) if k0 > 0 else None),
        ("z-high", (slice(i0, i1), slice(j0, j1), slice(k0, k1 + 1)) if k1 < mask.shape[2] else None),
    ]:
        if grown is None:
            print(f"  {label}: at the grid edge")
        else:
            print(f"  {label}: extended box still all valid? {mask[grown].all()}")


# --- save the box limits, so that plot_box.py (and later the grid-building script) can read them ---
import json

limits = {}
for name, box in boxes.items():
    mask = masks[name]["mask3d"]
    limits[name] = {
        "shape": [int(n) for n in mask.shape],                    # (u, w, z) nodes of the region's grid
        "i": [int(x) for x in box["i"]],                          # u indices [start, stop)
        "j": [int(x) for x in box["j"]],                          # w indices [start, stop)
        "k": [int(x) for x in box["k"]],                          # z indices [start, stop)
        "size": int(box["size"]),
        "fraction_of_grid": float(box["size"] / mask.size),
        "fraction_of_valid": float(box["size"] / mask.sum()),
    }

with open(outputs / "box_limits.json", "w") as f:
    json.dump(limits, f, indent=2)
print("wrote", outputs / "box_limits.json")
