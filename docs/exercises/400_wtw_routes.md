# Exercise 400.1 — Well-to-wake energy and CO₂ of aviation energy routes

## Reference and scope

This exercise reproduces Fig. 4.15 of the lecture notes, Section 4.6.2:

> **“Well-to-wake comparison of aircraft energy routes”**

Read that section first. The assumptions and the sources of every number are listed there and in the header of the script.

🧪 **Script**  
[`wtw_routes.py`](https://github.com/rmalpica/SAP-exercises/blob/main/chapters/400_energy/scripts/wtw_routes.py)

Run it with

```bash
python wtw_routes.py
```

It prints a check against the CE Delft grid-to-shaft chains (Fig. 4.13 of the notes), then a table of the bounds of every route and segment, and saves `wtw_routes.pdf`.

---

## Model

The functional unit is **1 MJ of mechanical work at the drivetrain shaft**.

For each route, with \(E\) the energy and \(G\) the emissions:

- **Well-to-tank (WtT)**: energy entering the chain per MJ of carrier in the tank, \(E_\mathrm{WtT}\) [MJ/MJ], and upstream emissions per MJ of carrier, \(G_\mathrm{WtT}\) [gCO₂e/MJ].
- **Tank-to-wake (TtW)**: carrier energy per MJ at the shaft, \(E_\mathrm{TtW} = 1/\eta_\mathrm{TtW}\), and CO₂ emitted in flight per MJ at the shaft.
- **Well-to-wake (WtW)**:

\[
E_\mathrm{WtW} = E_\mathrm{WtT}\,E_\mathrm{TtW},
\qquad
G_\mathrm{WtW} = \left(G_\mathrm{WtT} + G_\mathrm{comb}\right) E_\mathrm{TtW},
\]

where \(G_\mathrm{comb} \approx 73\) gCO₂/MJ for any hydrocarbon fuel and zero for hydrogen and batteries.

For HEFA and e-SAF the CO₂ taken from the atmosphere (by plants or by direct air capture) is a **negative** WtT term. The combustion CO₂ stays in the TtW segment.

Every step efficiency or emission factor is a range (low, high). Every output is monotone in every input, so the bounds of a box are obtained by combining the worst values and the best values. The boxes are **orders of magnitude, not statistics**.

---

## Tasks

1. Run the script and check that the CE Delft totals (1.23, 2.89, 4.24 and 5.24 MJ of electricity per MJ at the shaft) are reproduced within rounding.
2. Find the electricity carbon intensity at which e-SAF has the same well-to-wake emissions as fossil kerosene. Do the same for liquid hydrogen in a gas turbine and in a fuel cell.
3. Replace the EU 2025 grid value (Ember, 211 gCO₂e/kWh) with the carbon intensity of your own country. Which routes change side with respect to fossil kerosene?
4. Narrow the HEFA range to one feedstock (for example used cooking oil, 13.9 gCO₂e/MJ, or palm oil without methane capture, 96.6 gCO₂e/MJ). How much of the HEFA box is due to the feedstock choice?
5. Panel (c) is per MJ at the shaft. Discuss why a per passenger-kilometer comparison would penalize batteries and hydrogen, and which data you would need to make it.

---

## Takeaway

The engine does not know where its fuel comes from: every drop-in fuel emits the same CO₂ in flight, and all the differences are made upstream. For the routes based on electricity, the carbon intensity of that electricity decides the result. With wind power every route beats fossil kerosene, but e-SAF needs four to eight times more electricity than a battery for the same shaft work.
