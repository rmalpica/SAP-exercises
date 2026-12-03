"""
Exercise 600.4 - Dormancy of a sealed liquid-hydrogen tank.

A rigid, closed tank contains liquid and vapor parahydrogen in equilibrium.
A constant heat leak Q enters the tank. Since the tank is rigid and closed,
the specific volume v = V/m does not change: the state moves along an
isochore (a vertical line in the p-v plane). The first law gives

    m du/dt = Q   ->   u(t) = u(0) + Q t / m

so, at any time, the thermodynamic state is fixed by (v, u). CoolProp returns
pressure, temperature and vapor quality for that state, both inside the
two-phase dome and outside it (compressed liquid or superheated vapor).

The script computes, for several fill levels, how long the tank can stay
closed before the pressure reaches the venting pressure (the dormancy).
This is the "homogeneous" (equilibrium) model: it neglects thermal
stratification, which in real tanks makes the pressure rise faster.
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from CoolProp.CoolProp import PropsSI

HERE = Path(__file__).resolve().parent
OUTPUTS = HERE.parent / "outputs"
OUTPUTS.mkdir(parents=True, exist_ok=True)

FLUID = "ParaHydrogen"   # liquid hydrogen is stored as parahydrogen

# --------------------------------------------------------------------------
# Input data
# --------------------------------------------------------------------------
V_tank = 10.0      # m^3, tank volume
p_fill = 1.2e5     # Pa, pressure at the end of refueling (saturated mixture)
p_vent = 3.0e5     # Pa, venting pressure
Q_leak = 88.0      # W, heat leak (0.1 %/h boil-off of a full 10 m^3 tank, see h2_tank_insulation.py)
fills = [0.50, 0.80, 0.90, 0.95, 0.98]   # liquid volume fraction after refueling
t_max_h = 100.0    # h, simulated time


def initial_state(fill):
    """Total mass [kg] and specific internal energy [J/kg] of a saturated
    mixture at p_fill with liquid volume fraction `fill`."""
    rho_l = PropsSI("D", "P", p_fill, "Q", 0, FLUID)
    rho_v = PropsSI("D", "P", p_fill, "Q", 1, FLUID)
    m_l, m_v = fill * V_tank * rho_l, (1 - fill) * V_tank * rho_v
    u_l = PropsSI("U", "P", p_fill, "Q", 0, FLUID)
    u_v = PropsSI("U", "P", p_fill, "Q", 1, FLUID)
    m = m_l + m_v
    return m, (m_l * u_l + m_v * u_v) / m


def state(rho, u):
    """Pressure [Pa], temperature [K] and liquid volume fraction [-] for given
    density and specific internal energy (two-phase or single-phase)."""
    p = PropsSI("P", "D", rho, "U", u, FLUID)
    T = PropsSI("T", "D", rho, "U", u, FLUID)
    x = PropsSI("Q", "D", rho, "U", u, FLUID)      # outside [0, 1] if single-phase
    if 0.0 <= x <= 1.0:
        rho_v = PropsSI("D", "T", T, "Q", 1, FLUID)
        liquid_fraction = 1.0 - x * rho / rho_v
    else:
        liquid_fraction = 1.0 if rho > PropsSI("rhocrit", FLUID) else 0.0
    return p, T, liquid_fraction


def dormancy(fill):
    """Mass [kg], time to go from p_fill to p_vent [h], and pressure [Pa] at
    which the tank becomes full of liquid (None if not before p_vent)."""
    m, u0 = initial_state(fill)
    rho = m / V_tank
    u_vent = PropsSI("U", "D", rho, "P", p_vent, FLUID)
    t_vent = m * (u_vent - u0) / Q_leak / 3600.0
    p_full = None
    if rho > PropsSI("rhocrit", FLUID):   # the isochore leaves the dome on the liquid side
        p_sat_full = PropsSI("P", "D", rho, "Q", 0, FLUID)
        if p_sat_full < p_vent:
            p_full = p_sat_full
    return m, t_vent, p_full


if __name__ == "__main__":
    print(f"Tank {V_tank} m^3, filled at {p_fill/1e5} bar, vent at {p_vent/1e5} bar, "
          f"heat leak {Q_leak} W")
    print(f"{'fill':>6} {'mass [kg]':>10} {'dormancy [h]':>13} {'liquid-full at [bar]':>21}")
    for f in fills:
        m, t_vent, p_full = dormancy(f)
        full = f"{p_full/1e5:.2f}" if p_full else "-"
        print(f"{f:6.2f} {m:10.1f} {t_vent:13.1f} {full:>21}")

    # Time histories
    t = np.linspace(0.0, t_max_h, 400)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for f in fills:
        m, u0 = initial_state(f)
        rho = m / V_tank
        p, lf = [], []
        for th in t:
            pi, Ti, li = state(rho, u0 + Q_leak * th * 3600.0 / m)
            p.append(pi / 1e5)
            lf.append(li)
        ax[0].plot(t, p, label=f"fill {f:.0%}")
        ax[1].plot(t, lf, label=f"fill {f:.0%}")
    ax[0].axhline(p_vent / 1e5, color="k", ls="--", lw=1)
    ax[0].text(1, p_vent / 1e5 + 0.05, "venting pressure")
    ax[0].set_ylim(1.0, 4.0)
    ax[0].set_xlabel("Time [h]")
    ax[0].set_ylabel("Pressure [bar]")
    ax[1].set_xlabel("Time [h]")
    ax[1].set_ylabel("Liquid volume fraction [-]")
    for a in ax:
        a.grid(True)
        a.legend()
    fig.tight_layout()
    plt.savefig(OUTPUTS / "h2_tank_dormancy.png", dpi=300)
    plt.show()
