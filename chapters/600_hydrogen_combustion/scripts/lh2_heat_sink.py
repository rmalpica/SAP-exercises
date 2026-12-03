"""
Exercise 600.4 - Liquid hydrogen as a heat sink.

Before it is burned, the fuel must be brought from saturated liquid (about 20 K)
to a gas near ambient temperature. The heat it absorbs can be taken from the
engine (for example, to cool the air entering the compressor). This script
computes the heat-sink capacity per kg of hydrogen and an order of magnitude
of the cooling it can provide to the core air.

Notes
- Parahydrogen is assumed throughout. The conversion to the equilibrium
  ortho/para mixture at ambient temperature would absorb additional heat,
  but it needs a catalyst and is not included.
- The core fuel-to-air ratio is estimated from a simple energy balance on the
  combustor with a constant cp of the air.
"""
from CoolProp.CoolProp import PropsSI

FLUID = "ParaHydrogen"
p_tank = 1.2e5        # Pa
p_inj = 20e5          # Pa, fuel pressure at injection (assumed)
LHV = 120e6           # J/kg

h_liq = PropsSI("H", "P", p_tank, "Q", 0, FLUID)
for T_out in (100.0, 200.0, 300.0, 400.0):
    h_out = PropsSI("H", "P", p_inj, "T", T_out, FLUID)
    dh = h_out - h_liq
    print(f"LH2 (sat. liquid, {p_tank/1e5} bar) -> gas at {T_out:.0f} K: "
          f"{dh/1e6:5.2f} MJ/kg = {100*dh/LHV:4.1f} % of LHV")

# Order of magnitude of the cooling of the core air
cp_air = 1150.0       # J/(kg K), average between T3 and T4 (assumed)
T3, T4 = 800.0, 1700.0
far = cp_air * (T4 - T3) / LHV
dh = PropsSI("H", "P", p_inj, "T", 300.0, FLUID) - h_liq
dT_air = far * dh / 1005.0
print(f"\nCore fuel-to-air ratio for T3 = {T3:.0f} K -> T4 = {T4:.0f} K: {far:.4f}")
print(f"Heat sink per kg of core air: {far*dh/1e3:.0f} kJ/kg "
      f"-> cooling of the air at compressor inlet of about {dT_air:.0f} K")
