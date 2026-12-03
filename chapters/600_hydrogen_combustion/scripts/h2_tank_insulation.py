"""
Exercise 600.4 - Insulation of a liquid-hydrogen tank sized for a boil-off target.

A spherical tank of inner radius r1 is full of saturated liquid parahydrogen at
about 1 atm. The insulation (thermal conductivity k, thickness L = r2 - r1)
must keep the heat leak below the value that evaporates a fraction `bor` of
the hydrogen per hour:

    Q_allowed = bor * m_H2 * h_fg / 3600

Steady conduction through a spherical shell gives

    Q = 4 pi k (T_amb - T_LH2) r1 r2 / (r2 - r1)

so that r2 = r1 / (1 - 4 pi k dT r1 / Q_allowed). If 4 pi k dT r1 >= Q_allowed,
no thickness is sufficient: even an infinitely thick layer leaks too much heat.
The planar approximation L = k A dT / Q is also printed for comparison.

The conductivities are representative values: foam 0.01-0.02 W/(m K);
multilayer insulation (MLI) under high vacuum 3e-5 to 2e-4 W/(m K)
(Stautner et al., Aircraft Cryogenics, Springer 2024, ch. 3).
"""
import numpy as np
from CoolProp.CoolProp import PropsSI

FLUID = "ParaHydrogen"
T_amb = 300.0                    # K, ambient temperature
p_tank = 101325.0                # Pa
bor = 0.001                      # boil-off rate target: 0.1 % of the mass per hour
volumes = [1.0, 10.0, 100.0, 1000.0]      # m^3
insulations = {"foam, k = 0.02": 0.02,
               "foam, k = 0.01": 0.01,
               "MLI, k = 1e-4": 1e-4,
               "MLI, k = 3e-5": 3e-5}
MLI_areal_mass_10_layers = 0.31  # kg/m^2 for 10 layers (Stautner et al., ch. 3)

rho_l = PropsSI("D", "P", p_tank, "Q", 0, FLUID)
T_l = PropsSI("T", "P", p_tank, "Q", 0, FLUID)
h_fg = PropsSI("H", "P", p_tank, "Q", 1, FLUID) - PropsSI("H", "P", p_tank, "Q", 0, FLUID)
dT = T_amb - T_l
print(f"LH2: rho = {rho_l:.1f} kg/m^3, T = {T_l:.2f} K, h_fg = {h_fg/1e3:.0f} kJ/kg\n")

for V in volumes:
    r1 = (3 * V / (4 * np.pi)) ** (1 / 3)
    A = 4 * np.pi * r1**2
    m = rho_l * V
    Q = bor * m * h_fg / 3600.0
    print(f"V = {V:6.0f} m^3  r1 = {r1:5.2f} m  m_H2 = {m:8.0f} kg  "
          f"Q_allowed = {Q:8.1f} W  ({Q/A:.2f} W/m^2)")
    for name, k in insulations.items():
        Q_min = 4 * np.pi * k * dT * r1          # heat leak with infinite thickness
        L_planar = k * A * dT / Q
        if Q_min >= Q:
            print(f"    {name:16s}: impossible (Q with infinite thickness = {Q_min:.0f} W)")
        else:
            r2 = r1 / (1 - Q_min / Q)
            print(f"    {name:16s}: L = {100*(r2 - r1):8.2f} cm  (planar: {100*L_planar:8.2f} cm)")
    print(f"    mass of 20 MLI layers: {2 * MLI_areal_mass_10_layers * A:.0f} kg "
          f"({100 * 2 * MLI_areal_mass_10_layers * A / m:.1f} % of the hydrogen)\n")
