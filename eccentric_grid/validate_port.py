"""Check the Python translation of Lorenzo's fit against his raw data.

lorenzo_hh/reference_rows.dat has one row per raw data point (2873 rows), columns:
    a, p, e, u_L, p^4 (Edot_hor + Edot_inf), p^2.5 (Ldot_hor + Ldot_inf)
with u_L computed in Mathematica (KerrGeodesics), independently of FEW, and the flux columns taken from
scalar_total_level12.wdx. If the translation is right, P_E(a, u_L, e) and |P_L(a, u_L, e)| reproduce the
last two columns to rounding precision (the fit was built on exactly these points).
(The raw Ldot has mixed signs between blocks of rows, while the fit gives the magnitude: compare |Ldot|.)

Usage:  python validate_port.py
"""
from pathlib import Path

import numpy as np

import lorenzo_fit as fit

ref = np.loadtxt(Path(__file__).resolve().parent / "lorenzo_hh" / "reference_rows.dat")
a, p, e, u_L, E_ref, L_ref = ref.T
print(f"{len(a)} rows; a in [{a.min():+.3f}, {a.max():+.3f}], e in [{e.min():.3f}, {e.max():.3f}], "
      f"u_L in [{u_L.min():.4f}, {u_L.max():.4f}]")

fit.check_in_fit_range(a, u_L, e, tol=1e-6)

err_E = np.abs(fit.P_E(a, u_L, e) / E_ref - 1)
err_L = np.abs(fit.P_L(a, u_L, e) / np.abs(L_ref) - 1)
for name, err in (("Edot", err_E), ("Ldot", err_L)):
    print(f"{name}: relative error  median {np.median(err):.1e}   max {err.max():.1e}   "
          f"rows above 1e-6: {(err > 1e-6).sum()}")
    worst = np.argsort(err)[-3:][::-1]
    for i in worst:
        print(f"    worst: a={a[i]:+.3f} e={e[i]:.3f} u_L={u_L[i]:.4f}  err={err[i]:.1e}")
