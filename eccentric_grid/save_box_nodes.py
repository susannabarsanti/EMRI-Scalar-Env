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

with open(outputs / "box_limits.json") as f:
    limits = json.load(f)

nodes = {k: np.load(outputs / f"fewnodes_{k}.npz") for k in "AB"}

for name in "AB":
    lim = limits[name]
    nu, nw, nz = lim["shape"]                    # full grid size of this region
    (i0, i1), (j0, j1), (k0, k1) = lim["i"], lim["j"], lim["k"]

    # FEW coordinates of the box nodes (end index is exclusive)
    u_F = np.linspace(0, 1, nu)[i0:i1]
    w_F = np.linspace(0, 1, nw)[j0:j1]
    z_F = np.linspace(0, 1, nz)[k0:k1]

    # inputs of the polynomial at the box nodes, keeping the 3D shape (n_u, n_w, n_z)
    box = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
    a   = nodes[name]["a"].reshape(nu, nw, nz)[box]
    e   = nodes[name]["e"].reshape(nu, nw, nz)[box]
    p   = nodes[name]["p"].reshape(nu, nw, nz)[box]
    u_L = nodes[name]["u"].reshape(nu, nw, nz)[box]       # Lorenzo's u, not FEW's u_F

    np.savez(outputs / f"box_nodes_{name}.npz",
             u_F=u_F, w_F=w_F, z_F=z_F,                   # 1D axes of the box grid
             a=a, e=e, p=p, u_L=u_L,                      # 3D arrays, the polynomial inputs
             i=lim["i"], j=lim["j"], k=lim["k"], shape=lim["shape"])
    print("  wrote", outputs / f"box_nodes_{name}.npz")


    