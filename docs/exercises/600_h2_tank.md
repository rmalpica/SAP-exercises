# Exercise 600.4 — Liquid hydrogen tank thermodynamics  
## Phase diagram, insulation, dormancy and heat sink

🧪 **Scripts** (folder `chapters/600_hydrogen_combustion/scripts`)

- [`h2_pv_diagram.py`](https://github.com/rmalpica/SAP-exercises/blob/main/chapters/600_hydrogen_combustion/scripts/h2_pv_diagram.py): phase diagrams of parahydrogen in the p–T and p–v planes
- [`h2_tank_insulation.py`](https://github.com/rmalpica/SAP-exercises/blob/main/chapters/600_hydrogen_combustion/scripts/h2_tank_insulation.py): insulation thickness for a boil-off target
- [`h2_tank.py`](https://github.com/rmalpica/SAP-exercises/blob/main/chapters/600_hydrogen_combustion/scripts/h2_tank.py): dormancy of a sealed tank (homogeneous model)
- [`lh2_heat_sink.py`](https://github.com/rmalpica/SAP-exercises/blob/main/chapters/600_hydrogen_combustion/scripts/lh2_heat_sink.py): liquid hydrogen as a heat sink

🧭 **Interactive tool**  
[Hydrogen phase playground](../tools/h2_phase_playground.html): move along isotherms and isochores of parahydrogen and watch the liquid and vapor fill a cylinder.

### Reference
This exercise follows **Sections 6.4.4–6.4.6** of the course notes  
(*Thermodynamics of a liquid hydrogen tank*; *Example: insulation sized for a boil-off target*; *Example: dormancy of a sealed tank*), and the paragraph on the heat-sink capacity of hydrogen in **Section 6.2.2** (*Unconventional cycles*).

Students are expected to **read the reference sections carefully** before working on this exercise.

---

## How to run

From the script folder (`chapters/600_hydrogen_combustion/scripts`):

```bash
python h2_pv_diagram.py
python h2_tank_insulation.py
python h2_tank.py
python lh2_heat_sink.py
```

All scripts use [CoolProp](http://www.coolprop.org) for the properties of parahydrogen
(`conda install -c conda-forge coolprop`, already listed in `environment.yml`).
Figures are saved in `chapters/600_hydrogen_combustion/outputs`.

---

## Learning objectives

By completing this exercise, you will learn to:

- Read the **saturation dome** of hydrogen in the p–v plane and apply the **lever rule**
- Explain why a sealed, rigid tank follows an **isochore**, and why a nearly full tank ends up **full of liquid**
- Size the **insulation** of a tank for a given boil-off rate, and understand the role of **tank size**
- Compute the **dormancy** of a sealed tank and explain why there is an **optimal fill level**
- Recognize the limits of the **homogeneous model** (thermal stratification)
- Estimate the **heat-sink capacity** of liquid hydrogen for engine thermal management

---

## Physical problem (context)

A liquid hydrogen tank contains saturated liquid and vapor. Heat leaks in continuously from the environment.

- If the tank **vents** at constant pressure, the heat evaporates liquid: this is the **boil-off**, and the insulation must keep it below a target (about 0.1 % of the mass per hour for aircraft).
- If the tank is **closed** (aircraft parked after refueling), mass and volume are constant: the specific volume $v = V/m$ does not change, and the state moves **vertically** in the p–v plane. With liquid and vapor in equilibrium (homogeneous model), the first law gives

    $$ m\,\frac{du}{dt} = Q \quad\Rightarrow\quad u(t) = u(0) + \frac{Q\,t}{m}, $$

    and the pair $(v, u)$ fixes the state at any time. No differential equation has to be integrated: `h2_tank.py` simply evaluates the equation of state along the isochore.

---

## What the scripts do

### `h2_pv_diagram.py`
Plots two figures:

- the **p–T diagram**: melting and vaporization curves, triple point, normal boiling point, critical point, and the regions of subcooled (compressed) liquid, superheated vapor and supercritical fluid;
- the **p–v diagram**: saturation dome, some isotherms, the critical point, and the isochores of sealed tanks filled at 1.2 bar with 30 %, 90 % and 98 % of liquid.

### `h2_tank_insulation.py`
For spherical tanks of 1 to 1000 m³, full of liquid hydrogen, computes the heat leak that gives a boil-off of 0.1 %/h and the insulation thickness required with foam ($k$ = 0.01–0.02 W/(m K)) and with multilayer insulation under vacuum ($k$ = 3·10⁻⁵–10⁻⁴ W/(m K)), using steady conduction through a spherical shell.

### `h2_tank.py`
For a sealed 10 m³ tank filled at 1.2 bar with different fractions of liquid, with a heat leak of 88 W, computes:

- the **dormancy** (time to reach the venting pressure, 3 bar),
- the pressure at which the tank becomes **full of liquid**, if this happens before venting,
- the time histories of pressure and liquid volume fraction.

### `lh2_heat_sink.py`
Computes the enthalpy needed to bring parahydrogen from saturated liquid to gas at 100–400 K, and an order of magnitude of the cooling it can provide to the core air of a turbofan.

---

## Guided questions

### 1) Phase diagrams and the saturation dome
- Hydrogen at 3 bar and 20 K: is it a subcooled liquid, a saturated liquid or a superheated vapor? By how many kelvin can it be heated before it boils?
- Using the lever rule, compute the vapor volume fraction for a vapor quality of 1 % at 20.27 K. Why is it so large?
- In the playground, set 20.27 K and move from the liquid to the vapor preset. What happens to the pressure inside the dome? And outside?

### 2) Isochores
- Why does a sealed rigid tank follow an isochore, whatever the heat leak?
- Compute the fill level (at 1.2 bar) that corresponds to the critical isochore. What happens, on heating, to a tank filled below this level? And above?
- In the playground, choose a mixture at 20.27 K and increase the temperature at constant volume and mass. Where does the state leave the dome?

### 3) Insulation and tank size
- Why can the heat leak through a spherical layer not go below $4\pi k \Delta T r_1$, however thick the layer is?
- How does the allowed heat flux per unit area scale with the tank radius? What does this imply for the number and size of the tanks on an aircraft?

### 4) Dormancy and fill level
- Why does the dormancy first increase and then decrease with the fill level?
- Relate the sudden pressure jump of the 95 % and 98 % cases to the p–v diagram.
- Why are aircraft tanks not filled beyond 95–98 %?

### 5) Limits of the model
- The homogeneous model assumes a uniform temperature. Why does a stratified tank pressurize faster?
- In the 1956 B-57 flights, the sloshing during taxi slowed the pressure rise, and the take-off run made the pressure drop. Explain these observations.

---

## Student tasks

### Task 1 — Baseline reproduction
Run the four scripts and reproduce the figures and tables of Sections 6.4.4–6.4.6.

### Task 2 — Insulation design
Modify `h2_tank_insulation.py` to compute the thickness for boil-off targets of 0.05 %, 0.1 % and 0.5 %/h. For the 10 m³ tank with foam ($k$ = 0.01 W/(m K)), which targets become feasible?

### Task 3 — Dormancy sensitivity
In `h2_tank.py`, change:

- the venting pressure (1.5, 2, 3 bar),
- the heat leak (halve and double it),
- the fill level (from 85 % to 99 %).

Find the fill level that maximizes the dormancy for each venting pressure, and explain the trend.

### Task 4 — Venting instead of waiting
If the tank vents at 1.2 bar instead of being closed, how much hydrogen is lost per day with a heat leak of 88 W? Compare with the dormancy computed above.

### Task 5 — Heat sink
Using `lh2_heat_sink.py`, estimate the cooling of the core air for fuel temperatures at injection of 200 K and 300 K. Discuss where in the engine this heat sink could be used (intercooling, cooling of the turbine cooling air, recovery of exhaust heat).

### Task 6 — Engineering interpretation
In ~10–12 lines, answer:

- Why is hydrogen storage primarily a **thermal management problem**?
- Why are few large tanks better than many small ones?
- Which design or operational strategies (venting pressure, fill level, feeding the boil-off to the engines or the APU) could extend the dormancy of a parked aircraft?

---

## Limitations (important)

The scripts use **lumped-parameter, equilibrium models**. They do **not** account for:

- thermal stratification and sloshing (the homogeneous model can be off by a factor of two),
- heat leaks through supports, pipes and penetrations,
- the temperature dependence of the insulation conductivity,
- tank structural mechanics and thermal contraction,
- the ortho–para conversion of hydrogen.

The goal is **physical insight**, not certification-level modeling.

---

## Key takeaway

The p–v diagram explains most of the behavior of a liquid hydrogen tank:
a sealed tank moves along an isochore, and a nearly full tank becomes full of liquid,
with a sudden pressure rise. Tank size, insulation, venting pressure and fill level
must be chosen together.
