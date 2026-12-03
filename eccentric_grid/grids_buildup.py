import numpy as np
from few.utils.mappings.kerrecceq import apex_of_uwyz, apex_of_UWYZ
from few.utils.geodesic import get_separatrix, get_fundamental_frequencies
import matplotlib 
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

outputs = Path(__file__).resolve().parent / "outputs"   # .json and .npz files are saved here
outputs.mkdir(exist_ok=True)

def lorenzo_u(a, p, e):

    "Define Lorenzo's u-variable as in the notebook (done with the help of Claudia, I am not a pro in Mathematica language yet)."

    # sign of the orbit: a < 0 means retrograde (FEW wants a >= 0 and x = -1 for that)
    x_dir = np.where(a < 0, -1.0, 1.0)
    a_abs = np.abs(a)

    # separatrix for each node
    p_lso = get_separatrix(a_abs, e, x_dir) # isco

    # x_LSO: circular-orbit frequency at r_circular = p_lso/(1+e), with the SIGNED spin
    r = p_lso / (1.0 + e) 
    omega_lso = 1.0 / (r**1.5 + a) 
    x_lso = np.abs(omega_lso) ** (2.0 / 3.0)

    # x for the node itself
    omega_phi = get_fundamental_frequencies(a_abs, p, e, x_dir)[0]
    x = np.abs(omega_phi) ** (2.0 / 3.0)

    return (1.0 + e) * x / x_lso

# define dimensions as in the few grids of the u, w, z variables which are sampled UNIFORMLY from 0,1 as per https://arxiv.org/pdf/2506.09470v3
uAdim = 129
uBdim = 65

wAdim = 65
wBdim = 33

zAdim = 65
zBdim = 33

# =============================================================================
# Sampling and converting parameters in physical ones:
# =============================================================================

# Region A

# uniform ordering of the vars
uA = np.linspace(0, 1, uAdim)
wA = np.linspace(0, 1, wAdim)
zA = np.linspace(0, 1, zAdim)

# flatten the tensors -> from size = (N, 65, 65) we get size = N * 65 * 65 array
ug, wg, zg = (g.ravel() for g in np.meshgrid(uA, wA, zA, indexing="ij"))

a_A, p_A, e_A, x_A = apex_of_uwyz(ug, wg, np.ones_like(zg), zg)   # region A nodes in (a, p, e)

print("region A:", a_A.size, "volume nodes")
print("  a:", a_A.min(), a_A.max(), " p:", p_A.min(), p_A.max(), " e:", e_A.min(), e_A.max())

# Region B

# uniform ordering of the vars
uB = np.linspace(0, 1, uBdim)
wB = np.linspace(0, 1, wBdim)
zB = np.linspace(0, 1, zBdim)

ug1, wg1, zg1 = (g.ravel() for g in np.meshgrid(uB, wB, zB, indexing="ij"))
a_B, p_B, e_B, _ = apex_of_UWYZ(ug1, wg1, np.ones_like(zg1), zg1, True)   # region B nodes in (a, p, e)

print("region B:", a_B.size, "volume nodes")
print("  a:", a_B.min(), a_B.max(), " p:", p_B.min(), p_B.max(), " e:", e_B.min(), e_B.max())

# =================================================================================
# Converting into Lorenzo's flux variable u (--> Claude's help) and checking limits
# =================================================================================

u_A = lorenzo_u(a_A, p_A, e_A)

print("u_A spans (", u_A.min(), ", ", u_A.max(), ")")

# find how much of FEW's region A is inside Lorenzo's box
inside_A = (np.abs(a_A) <= 0.99) & (e_A <= 0.5) & (u_A >= 0.08) & (u_A <= 0.97)
print("region A inside Lorenzo's box:", 100 * inside_A.mean(), "%")

u_B = lorenzo_u(a_B, p_B, e_B)

print("u_B spans (", u_A.min(), ", ", u_A.max(), ")")

# find how much of FEW's region B is inside Lorenzo's box
inside_B = (np.abs(a_B) <= 0.99) & (e_B <= 0.5) & (u_B >= 0.08) & (u_B <= 0.97)
print("region B inside Lorenzo's box:", 100 * inside_B.mean(), "%")

# save few nodes + u and mask for Lorenzo's box
p_lso_A = get_separatrix(np.abs(a_A), e_A, np.where(a_A < 0, -1.0, 1.0))
p_lso_B = get_separatrix(np.abs(a_B), e_B, np.where(a_B < 0, -1.0, 1.0))
np.savez(outputs / "fewnodes_A.npz", a=a_A, p=p_A, e=e_A, u=u_A, inside=inside_A, p_lso=p_lso_A)
np.savez(outputs / "fewnodes_B.npz", a=a_B, p=p_B, e=e_B, u=u_B, inside=inside_B, p_lso=p_lso_B)

# mini-test to see what happens on retrograde orbits --> not super clear Claude

# if 83 ~ 84 FEW is right and no patch is needed
# if 83 ~ 85 FEW is wrong and patch is needed
#a_signed = -0.9
#e_ = 0.0 
#p_ = 10.0
#abs_a = np.abs(a_signed)
#print(get_fundamental_frequencies(abs_a, p_, e_, -1.0)[0]) 
#print(1/(p_**1.5 + a_signed)) 
#print(1/(p_**1.5 + 0.9))

# =================================================================================
# Checking limits for each parameter singularly taken per region + global
# =================================================================================
#  count each condition separately for each axis: 
regions = {
    "A": (a_A, e_A, u_A),
    "B": (a_B, e_B, u_B),
} # easier to compute if we loop in regions

for name, (a, e, u) in regions.items():
    conditions = {
        "|a| <= 0.99":     np.abs(a) <= 0.99,
        "e <= 0.5":        e <= 0.5,
        "u >= 0.08":       u >= 0.08,
        "u <= 0.97":       u <= 0.97,
    } # set up conditions for each slice

    print(f"Region {name}:")
    for label, ok in conditions.items():
        print(f"  fails {label:<12}: {100 * (~ok).mean():5.1f} %")

    inside = np.logical_and.reduce(list(conditions.values()))
    print(f"  inside all conditions : {100 * inside.mean():5.1f} %")

# =================================================================================
# Nodes validity: 
# Is there a rectangular sub-box of the grid, 
# a range of i, a range of j and a range of k, 
# where every node is valid? If yes, we could 
# crop to that box and keep a tensor grid. 
# If no, boh. 
# =================================================================================

insides = {
    "A": inside_A,
    "B": inside_B,
} # easier to compute

dimensions = {
    "A": (uAdim, wAdim, zAdim),
    "B": (uBdim, wBdim, zBdim),
} # easier to compute

for name in insides:

    mask3d = insides[name].reshape(dimensions[name])
    slices = {}

    slices['u'] = mask3d.mean(axis=(1, 2))
    slices['w'] = mask3d.mean(axis=(0, 2))
    slices['z'] = mask3d.mean(axis=(0, 1))

    np.savez(outputs / f"mask3d_{name}.npz", mask3d=mask3d)

    for axis, fractions in slices.items():
        n_full = (fractions == 1.0).sum()
        print(f"region {name}, axis {axis}: {n_full} fully valid slices of {fractions.size}, "
          f"best fraction {fractions.max():.3f}, worst {fractions.min():.3f}")
        
# what is the biggest valid box, and how much of FEW’s grid does it keep?

