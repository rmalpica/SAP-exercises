"""
Exercise 600.4 - Phase diagrams of parahydrogen.

1) p-T plane: melting and vaporization curves, triple and critical points,
   normal boiling point, regions of subcooled liquid, superheated vapor and
   supercritical fluid.
2) p-v plane: saturation dome, a few isotherms, the critical point and the
   isochores followed by sealed tanks filled to different levels at 1.2 bar.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import CoolProp.CoolProp as CP
from CoolProp.CoolProp import PropsSI

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

FLUID = "ParaHydrogen"
T_c, p_c, rho_c = (PropsSI(k, FLUID) for k in ("Tcrit", "pcrit", "rhocrit"))
T_tr = PropsSI("Ttriple", FLUID)

# Saturation dome
T_sat = np.concatenate([np.linspace(T_tr + 0.01, T_c - 0.5, 200),
                        np.linspace(T_c - 0.5, T_c - 1e-4, 100)])
p_sat = np.array([PropsSI("P", "T", T, "Q", 0, FLUID) for T in T_sat]) / 1e5
v_l = np.array([1 / PropsSI("D", "T", T, "Q", 0, FLUID) for T in T_sat])
v_v = np.array([1 / PropsSI("D", "T", T, "Q", 1, FLUID) for T in T_sat])

# --------------------------------------------------------------------------
# 1) p-T diagram
# --------------------------------------------------------------------------
p_tr = PropsSI("ptriple", FLUID)
AS = CP.AbstractState("HEOS", FLUID)
T_melt = np.linspace(T_tr + 0.005, 40.0, 200)
p_melt = np.array([AS.melting_line(CP.iP, CP.iT, T) for T in T_melt]) / 1e5
T_nbp = PropsSI("T", "P", 101325, "Q", 0, FLUID)

fig, ax = plt.subplots(figsize=(7, 5))
ax.plot(T_sat, p_sat, "b-", lw=2, label="vaporization curve (saturation)")
ax.plot(np.concatenate([[T_tr], T_melt]), np.concatenate([[p_tr / 1e5], p_melt]),
        "k-", lw=2, label="melting curve")
ax.plot(T_tr, p_tr / 1e5, "ko")
ax.annotate(f"triple point\n{T_tr:.2f} K, {p_tr/1e5:.3f} bar", (T_tr, p_tr / 1e5),
            (15.0, 0.012), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.plot(T_c, p_c / 1e5, "ko")
ax.annotate(f"critical point\n{T_c:.2f} K, {p_c/1e5:.2f} bar", (T_c, p_c / 1e5),
            (33.5, 3.0), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.plot(T_nbp, 1.01325, "bo")
ax.annotate(f"normal boiling point\n{T_nbp:.2f} K, 1 atm", (T_nbp, 1.01325),
            (21.5, 0.25), arrowprops=dict(arrowstyle="->"), fontsize=8)
ax.vlines(T_c, p_c / 1e5, 100, colors="gray", linestyles=":")
ax.hlines(p_c / 1e5, T_c, 40, colors="gray", linestyles=":")
ax.text(11.0, 3.0, "solid", fontsize=10)
ax.text(17.0, 8.0, "subcooled\n(compressed)\nliquid", fontsize=10)
ax.text(26.0, 0.12, "superheated vapor", fontsize=10)
ax.text(34.5, 30.0, "supercritical\nfluid", fontsize=10)
ax.set_yscale("log")
ax.set_xlim(10, 40)
ax.set_ylim(0.005, 100)
ax.set_xlabel("Temperature T [K]")
ax.set_ylabel("Pressure p [bar]")
ax.set_title("Parahydrogen (CoolProp)")
ax.grid(True, which="both", lw=0.3)
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout()
plt.savefig(OUTPUTS / "h2_pT_diagram.png", dpi=300)

# --------------------------------------------------------------------------
# 2) p-v diagram
# --------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 6))
ax.plot(v_l, p_sat, "b-", lw=2, label="saturated liquid")
ax.plot(v_v, p_sat, "r-", lw=2, label="saturated vapor")
ax.plot(1 / rho_c, p_c / 1e5, "ko")
ax.annotate("critical point", (1 / rho_c, p_c / 1e5), (0.08, 25),
            arrowprops=dict(arrowstyle="->"))

# Isotherms: single phase from the EoS, flat line inside the dome
v_grid = np.logspace(np.log10(0.0125), np.log10(3.0), 400)
for T in (16, 20, 24, 28, round(T_c, 2), 38):
    p = []
    for v in v_grid:
        try:
            p.append(PropsSI("P", "T", T, "D", 1 / v, FLUID) / 1e5)
        except ValueError:
            p.append(np.nan)
    if T < T_c:   # replace the (metastable) EoS loop with the saturation line
        vl, vv = 1 / PropsSI("D", "T", T, "Q", 0, FLUID), 1 / PropsSI("D", "T", T, "Q", 1, FLUID)
        ps = PropsSI("P", "T", T, "Q", 0, FLUID) / 1e5
        p = [ps if vl <= v <= vv else pi for v, pi in zip(v_grid, p)]
    ax.plot(v_grid, p, "k--", lw=0.8)
    i = np.argmin(np.abs(v_grid - 0.07))   # label on the plateau (or above the dome)
    ax.text(v_grid[i], p[i] * 1.06, f"{T} K", fontsize=8)

# Isochores of sealed tanks filled at 1.2 bar
p0 = 1.2e5
rho_l0, rho_v0 = PropsSI("D", "P", p0, "Q", 0, FLUID), PropsSI("D", "P", p0, "Q", 1, FLUID)
for fill, c in ((0.30, "tab:green"), (0.90, "tab:orange"), (0.98, "tab:purple")):
    v = 1 / (fill * rho_l0 + (1 - fill) * rho_v0)
    ax.axvline(v, color=c, lw=1.5, label=f"sealed tank, {fill:.0%} liquid at 1.2 bar")

ax.annotate("subcooled\n(compressed)\nliquid", (0.0137, 6.0), (0.016, 0.12),
            arrowprops=dict(arrowstyle="->"), fontsize=9)
ax.text(0.06, 0.4, "liquid + vapor\n(two-phase)", fontsize=9)
ax.text(0.35, 5.0, "superheated vapor", fontsize=9)
ax.text(0.25, 25.0, "supercritical fluid", fontsize=9)
ax.axhline(3.0, color="gray", lw=0.8)
ax.text(1.2, 3.2, "3 bar", color="gray", fontsize=8)
ax.axhline(1.2, color="gray", lw=0.8)
ax.text(1.2, 1.3, "1.2 bar", color="gray", fontsize=8)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.0125, 3.0)
ax.set_ylim(0.05, 40)
ax.set_xlabel("Specific volume v [m$^3$/kg]")
ax.set_ylabel("Pressure p [bar]")
ax.set_title("Parahydrogen (CoolProp)")
ax.grid(True, which="both", lw=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
fig.tight_layout()
plt.savefig(OUTPUTS / "h2_pv_diagram.png", dpi=300)
plt.show()
