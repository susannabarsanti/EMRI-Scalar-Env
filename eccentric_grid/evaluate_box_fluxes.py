from lorenzo_fit import P_E, P_L, Edot, Ldot, check_in_fit_range
import numpy as np

# loading box

data = {k: np.load(f"outputs/box_nodes_{k}.npz") for k in "AB"}

P_E_vals = {}
P_L_vals = {}
E_dot_vals = {}
L_dot_vals = {}
E_dot_func = {}
L_dot_func = {}

for region in "AB":

    # check bad points in the regions outside of flux 
    check_in_fit_range(data[f'{region}']['a'], data[f'{region}']['u_L'], data[f'{region}']['e'])

    P_E_vals[f'{region}'] = P_E(data[f'{region}']['a'], data[f'{region}']['u_L'], data[f'{region}']['e'])
    P_L_vals[f'{region}'] = P_L(data[f'{region}']['a'], data[f'{region}']['u_L'], data[f'{region}']['e']) 

    # fluxes --> no 1/4 charge factor applied 
    E_dot_vals[f'{region}'] = P_E_vals[f'{region}'] / data[f'{region}']['p']**4
    L_dot_vals[f'{region}'] = P_L_vals[f'{region}'] / data[f'{region}']['p']**(2.5)

    print('Checking a_shape... :', data[f'{region}']['a'].shape)
    print('Checking P_shape... :', E_dot_vals[f'{region}'].shape, ', ', L_dot_vals[f'{region}'].shape)
    print('Are there negative vals for poly_E? ', np.array([P_E_vals[f'{region}'] < 0]).any())
    print('Are there negative vals for poly_L? ', np.array([P_L_vals[f'{region}'] < 0]).any())

    # is E_dot_vals matching the one in the function E_dot?

    E_dot_func[f'{region}']  = Edot(data[f'{region}']['a'], data[f'{region}']['u_L'], data[f'{region}']['e'], data[f'{region}']['p'])
    L_dot_func[f'{region}']  = Ldot(data[f'{region}']['a'], data[f'{region}']['u_L'], data[f'{region}']['e'], data[f'{region}']['p'])

    print('Is E_dot_vals matching the one in the function E_dot (no output --> good)?') # if nothing prints --> good!
    np.testing.assert_equal(E_dot_func[f'{region}'], E_dot_vals[f'{region}']) # ,rtol=1e-12
    print('Is L_dot_vals matching the one in the function L_dot (no output --> good)?') # if nothing prints --> good!
    np.testing.assert_equal(L_dot_func[f'{region}'], L_dot_vals[f'{region}']) # ,rtol=1e-12

    print('Saving files...')

    a   = data[f'{region}']['a']
    e   = data[f'{region}']['e']
    p   = data[f'{region}']['p']
    u_L = data[f'{region}']['u_L']     # Lorenzo's u, not FEW's u_F

    u_F = data[f'{region}']['u_F']     # FEW's u_F
    w_F = data[f'{region}']['w_F']
    z_F = data[f'{region}']['z_F']

    i = data[f'{region}']['i']    
    j = data[f'{region}']['j']
    k = data[f'{region}']['k']

    p_e = P_E_vals[f'{region}']
    p_l = P_L_vals[f'{region}']

    e_dot = E_dot_vals[f'{region}']
    l_dot = L_dot_vals[f'{region}']

    shape = data[f'{region}']['shape']
    
    np.savez(f"outputs/flux_{region}.npz",
                 u_F=u_F, w_F=w_F, z_F=z_F,                   # 1D axes of the box grid
                 a=a, e=e, p=p, u_L=u_L,                      # 3D arrays, the polynomial inputs
                 p_e=p_e, p_l=p_l,                            # polynomials from Lorenzo's fit
                 e_dot=e_dot, l_dot=l_dot,                    # fluxes from Lorenzo's polynomials
                 i=i, j=j, k=k, shape=shape)
    print("  wrote", f"outputs/flux_{region}.npz")

# ------------------------------------------------------------------ example plots of the fluxes
# Three plots, each drawn twice:
#   *_grid.png      FEW's grid coordinates (u_F, w_F, z_F), shades of blue (dark: region A, light: region B)
#   *_physical.png  physical coordinates (a, e, p), red (region A, near the separatrix) / orange (region B, far)
#   flux1_vs_radius      flux against radius, at fixed spin (and fixed e in the physical version)
#   flux2_vs_eccentricity flux against eccentricity, at fixed spin and a few radial nodes
#   flux3_polynomial_maps colour maps of the polynomials P_E and P_L, the smooth quantity the spline will use
# The fluxes are the RAW fit: no 1/4 charge-normalisation factor is applied (see compare_circular.py).
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from pathlib import Path

plots = Path("plots")                                   # figures are saved here
plots.mkdir(exist_ok=True)

USE_TEX = False                                         # True needs a real LaTeX installation
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
COLOR = {"physical": {"A": "#c8372d", "B": "#f28c28"},  # red (A), orange (B)
         "grid": {"A": "#1d4f9c", "B": "#5a9be6"}}      # dark blue (A), light blue (B)
REGION_NAME = {"A": "region A (near the separatrix)", "B": "region B (far from the separatrix)"}
NOTE = r"Raw fit of Lorenzo: the $1/4$ charge-normalisation factor is NOT applied (see compare_circular.py)"

SPINS = [-0.8, 0.0, 0.8]          # spins shown (nearest grid value is used)
E_FIXED = 0.3                     # eccentricity of plot 1 in physical coordinates
FLUX_LABEL = {"E": r"$\dot E$", "L": r"$\dot L$"}
POLY_LABEL = {"E": r"$P_E$", "L": r"$P_L$"}

plt.rcParams.update({
    "text.usetex": USE_TEX, "mathtext.fontset": "cm", "font.family": "serif" if USE_TEX else "DejaVu Sans",
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "font.size": 11, "axes.titlesize": 12, "axes.titleweight": "normal", "axes.titlelocation": "center",
})

FLUX = {"E": E_dot_vals, "L": L_dot_vals}              # fluxes, by region, computed above
POLY = {"E": P_E_vals, "L": P_L_vals}                  # polynomials, by region


def shades(color, n, lightest=0.45):
    """n shades of one colour, from light to full strength (used to tell lines apart)."""
    base = np.array(to_rgb(color))
    return [tuple(1 - (1 - base) * f) for f in np.linspace(lightest, 1, n)]


def nearest(values, target):
    return int(np.argmin(np.abs(np.asarray(values) - target)))


def finish(fig, name, title):
    fig.suptitle(title, fontsize=13, fontweight="normal")
    fig.text(0.99, 0.005, NOTE, ha="right", va="bottom", fontsize=8.5, color=INK2)
    fig.tight_layout(rect=(0, 0.025, 1, 0.95))
    fig.savefig(plots / name, dpi=200)
    plt.close(fig)
    print("  wrote", plots / name)


# ---- plot 1: flux against radius
def plot_vs_radius(kind):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for row, region in enumerate("AB"):
        d = data[region]
        a_axis = d["a"][0, 0, :]                                   # the spin depends on the z index only
        for col, name in enumerate("EL"):
            ax, F = axes[row, col], FLUX[name][region]
            for spin, colr in zip(SPINS, shades(COLOR[kind][region], len(SPINS))):
                k = nearest(a_axis, spin)
                if kind == "grid":
                    w = nearest(d["w_F"], 0.5 * (d["w_F"][0] + d["w_F"][-1]))   # middle of the box in w
                    x, y = d["u_F"], F[:, w, k]
                else:
                    # fixed e: for each radial node interpolate the flux along w to e = E_FIXED
                    x, y = [], []
                    for i in range(F.shape[0]):
                        e_line = d["e"][i, :, k]                   # increases with w
                        if e_line[0] <= E_FIXED <= e_line[-1]:
                            y.append(np.exp(np.interp(E_FIXED, e_line, np.log(F[i, :, k]))))
                            x.append(np.interp(E_FIXED, e_line, d["p"][i, :, k]))
                ax.plot(x, y, color=colr, lw=2, label=rf"$a = {a_axis[k]:+.2f}$")
            ax.set_yscale("log")
            if kind == "physical":
                ax.set_xscale("log")
            ax.set_xlabel(r"$u_F$ (radial grid coordinate)" if kind == "grid" else r"semi-latus rectum $p$")
            ax.set_ylabel(FLUX_LABEL[name] + " (unit scalar charge)")
            sub = r"fixed $w_F$ = middle of the box" if kind == "grid" else rf"$e = {E_FIXED}$"
            ax.set_title(f"{REGION_NAME[region]}\n{FLUX_LABEL[name]} at {sub}", fontsize=11)
            ax.legend(frameon=False, fontsize=9, loc="upper right" if kind == "grid" else "lower left")
    finish(fig, f"flux1_vs_radius_{kind}.png",
           "Flux against radius, in " + ("FEW grid coordinates" if kind == "grid" else "physical coordinates"))


# ---- plot 2: flux against eccentricity
def plot_vs_eccentricity(kind):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for row, region in enumerate("AB"):
        d = data[region]
        a_axis = d["a"][0, 0, :]
        k = nearest(a_axis, 0.0)                                   # fixed spin, close to zero
        nu = d["u_F"].size
        radial = sorted({int(round(f * (nu - 1))) for f in (0.1, 0.5, 0.9)})   # three radial nodes in the box
        for col, name in enumerate("EL"):
            ax, F = axes[row, col], FLUX[name][region]
            for i, colr in zip(radial, shades(COLOR[kind][region], len(radial))):
                x = d["w_F"] if kind == "grid" else d["e"][i, :, k]
                ax.plot(x, F[i, :, k], color=colr, lw=2,
                        label=rf"$u_F = {d['u_F'][i]:.2f}$ ($p \approx {d['p'][i, 0, k]:.1f}$ at $e=0$)")
            ax.set_yscale("log")
            ax.set_xlabel(r"$w_F$ (eccentricity grid coordinate)" if kind == "grid" else r"eccentricity $e$")
            ax.set_ylabel(FLUX_LABEL[name] + " (unit scalar charge)")
            ax.set_title(f"{REGION_NAME[region]}\n{FLUX_LABEL[name]} at $a = {a_axis[k]:+.2f}$", fontsize=11)
            ax.legend(frameon=False, fontsize=9, loc="upper left")
    finish(fig, f"flux2_vs_eccentricity_{kind}.png",
           "Flux against eccentricity, in " + ("FEW grid coordinates" if kind == "grid" else "physical coordinates")
           + " (lines of constant radial grid node)")


# ---- plot 3: colour maps of the polynomials
def plot_polynomial_maps(kind):
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.2))
    for row, region in enumerate("AB"):
        d = data[region]
        i = d["u_F"].size // 2                                     # a radial node in the middle of the box
        cmap = LinearSegmentedColormap.from_list("ramp", [SURFACE, COLOR[kind][region]])
        for col, name in enumerate("EL"):
            ax, P = axes[row, col], POLY[name][region]
            if kind == "grid":
                im = ax.pcolormesh(d["z_F"], d["w_F"], P[i], cmap=cmap, shading="nearest", rasterized=True)
                ax.set_xlabel(r"$z_F$ (spin grid coordinate)")
                ax.set_ylabel(r"$w_F$ (eccentricity grid coordinate)")
            else:
                im = ax.pcolormesh(d["a"][i], d["e"][i], P[i], cmap=cmap, shading="gouraud", rasterized=True)
                ax.set_xlabel(r"spin $a$")
                ax.set_ylabel(r"eccentricity $e$")
                ax.xaxis.set_major_locator(plt.MaxNLocator(6))            # fewer ticks, so the labels do not overlap
            ax.grid(False)
            cb = fig.colorbar(im, ax=ax)
            cb.set_label(POLY_LABEL[name])
            ax.set_title(f"{REGION_NAME[region]}\n{POLY_LABEL[name]} at radial node $u_F = {d['u_F'][i]:.2f}$", fontsize=11)
    finish(fig, f"flux3_polynomial_maps_{kind}.png",
           "The polynomials of the fit ($\\dot E = P_E/p^4$, $\\dot L = P_L/p^{5/2}$), in "
           + ("FEW grid coordinates" if kind == "grid" else "physical coordinates"))


print("Plotting examples...")
for kind in ("grid", "physical"):
    plot_vs_radius(kind)
    plot_vs_eccentricity(kind)
    plot_polynomial_maps(kind)
