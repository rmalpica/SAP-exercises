"""Well-to-wake energy and CO2e of aviation energy routes (min-max boxes).

Companion script for Chapter 4 (Energy carriers), Sec. "Well-to-Wheel and
Well-to-Wake Assessments", of the lecture notes "Sustainable Aircraft
Propulsion".

Functional units: 1 MJ of mechanical work at the drivetrain shaft (Fig. 4.15,
main()) and 1 passenger-km (Fig. 4.16, main_pkm()). Per passenger-km, the
well-to-tank values are multiplied by the aircraft energy intensity, i.e. the
MJ taken from the tank per passenger-km (see E_TANK_PKM_DATA).
Every route is a chain of conversion steps. Each step efficiency or emission
factor is given as a (low, high) range taken from the sources listed next to
it; the script propagates the bounds and draws min-max boxes. No statistics
are implied: a box only says "somewhere in here, for the sourced ranges".

Segments
  WtT (well-to-tank): energy entering the chain per MJ of carrier in the tank
      [MJ/MJ] and upstream emissions per MJ of carrier [gCO2e/MJ].
  TtW (tank-to-wake): carrier energy per MJ at the shaft [MJ/MJ] and in-flight
      CO2 per MJ at the shaft [gCO2/MJ].
  WtW (well-to-wake): energy entering the chain per MJ at the shaft
      E_WtW = E_WtT * E_TtW, and G_WtW = (G_WtT + G_comb) * E_TtW,
      where G_comb is the combustion CO2 per MJ of carrier.

Energy entering the chain: grid electricity for the electric routes (battery,
liquid hydrogen, e-SAF); crude oil or vegetable oil plus process energy for
fossil kerosene and HEFA (JEC "total energy expended", feedstock included).

Note: the direct labels of panels (a) and (c) are placed by hand for the
default ranges. If you change the inputs, move or remove them. Grid transmission losses are excluded, as in CE Delft.

Carbon accounting: the CO2 released by burning any hydrocarbon fuel is counted
in flight (TtW, about 73 g/MJ). For HEFA and e-SAF the carbon taken up from the
atmosphere (by plants or by direct air capture) is booked as a negative WtT
term, so that WtW equals the usual life-cycle value. Non-CO2 effects
(contrails, NOx, water vapor) and embodied emissions of aircraft, batteries,
tanks and plants are NOT included.

Sources (keys refer to references.bib of the lecture notes)
  [CED]   CE Delft (2025), Climate change impact analysis of electric aviation,
          Report 240152 (CEDelft2025_ElectricAviationClimateImpact): step
          efficiencies of the grid-to-shaft chains (Fig. gridtoshaft1).
  [ch4]   Lecture notes, Ch. 4: electrolysis 55-70 % (LHV); liquefaction
          10-13 kWh/kg = 30-40 % of LHV (doe2009compression); PtL 35-45 %
          (grahn2022electrofuel); fossil jet WtW 85-89 gCO2e/MJ, 73 g/MJ in
          flight (icao_corsia_lca, jing2022jetfuel).
  [ch7]   Lecture notes, Ch. 7: gas-turbine fuel-to-shaft efficiency 0.30
          (PW127 example); PEM cell efficiency 55.9 % LHV at 0.7 V.
  [ch8]   Lecture notes, Ch. 8: Li-ion round trip 83-87 % (mongird2020storage);
          500 kW motor at 95 %.
  [AR5]   IPCC AR5 WGIII Annex III, Table A.III.2 (ipcc_ar5_annex3): onshore
          wind life cycle 7 / 11 / 56 gCO2e/kWh (min / median / max).
  [EMB]   Ember, Yearly electricity data (release of 1 Dec 2026): EU-27 total
          generation, 2025, emissions intensity 210.8 gCO2e/kWh. Ember's
          methodology aims at full life-cycle emissions (all gases, GWP100),
          the same basis as [AR5].
  [ICAO06] ICAO (2026), CORSIA Default Life Cycle Emissions Values for CORSIA
          Eligible Fuels, ICAO document 06, 9th ed., Tables 2 and 9
          (icao_corsia_default_2026).
  [JEC]   Prussi et al. (2020), JEC Well-to-Tank report v5, EUR 30269 EN,
          doi:10.2760/959137, Fig. 132: total energy expended (min-max), diesel
          0.26-0.32 and HVO 0.16-2.52 MJ per MJ of fuel. The JEC study covers
          road fuels; diesel and HVO are used as proxies for kerosene and HEFA.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

MJ_PER_KWH = 3.6
G_COMB = 73.0  # gCO2 per MJ of hydrocarbon jet fuel burned [ch4]

# ----------------------------------------------------------------------------
# Step ranges (low, high). For efficiencies: (worst, best).
# ----------------------------------------------------------------------------
ETA_GT = (0.30, 0.40)          # fuel-to-shaft, gas turbine        [ch7], [CED]
ETA_ELY = (0.55, 0.71)         # electrolysis, LHV                 [ch4], [CED]
W_LIQ = (0.40, 0.46 / 1.73)    # liquefaction el. per MJ LH2       [ch4], [CED]
ETA_H2_STORE = (0.99, 0.99)    # storage and refueling             [CED]
ETA_PTL = (0.35, 0.48)         # electricity-to-e-SAF              [ch4], [CED]
ETA_FC = (0.559, 0.65)         # fuel cell (cells only at 0.7 V / system) [ch7], [CED]
ETA_MOT = (0.90, 0.95)         # motor and drive                   [CED], [ch8]
ETA_BAT_LEG = (np.sqrt(0.83), 0.95)  # one leg (charge or discharge); round
                               # trip 83 % [ch8] to 0.95^2 [CED]

CI_WIND = (7.0 / MJ_PER_KWH, 56.0 / MJ_PER_KWH)  # gCO2e per MJ el.   [AR5]
CI_WIND_MED = 11.0 / MJ_PER_KWH
CI_GRID = (210.8 / MJ_PER_KWH, 210.8 / MJ_PER_KWH)  # gCO2e per MJ el. [EMB]

# Fossil kerosene: WtW 85-89 gCO2e/MJ of which 73 in flight  [ch4]
G_WTT_FOSSIL = (85.0 - G_COMB, 89.0 - G_COMB)
# Energy in per MJ of fuel = 1 + total energy expended (feedstock basis).
# Proxy: JEC crude-oil diesel pathway (COD1), 0.26-0.32 MJ/MJ  [JEC]
E_WTT_FOSSIL = (1.26, 1.32)
# HEFA: life-cycle gCO2e/MJ, CORSIA default values over all HEFA feedstocks,
# from 7.6 (jatropha, India) to 96.6 (palm oil, <85 % POME biogas captured,
# Malaysia and Indonesia), core LCA + ILUC  [ICAO06]
G_WTW_HEFA = (7.6, 96.6)
# HEFA energy: proxy = HVO (renewable diesel from the same hydrotreating
# process), total energy expended 0.16 (waste oil) to 2.52 (imported soybeans)
# MJ per MJ of fuel, feedstock-energy basis  [JEC]
E_WTT_HEFA = (1.16, 3.52)

# ----------------------------------------------------------------------------
# Aircraft energy intensity: MJ taken from the tank per passenger-km.
# It contains the drivetrain efficiency and the mass and drag of the aircraft.
# All values are converted to an 85 % load factor (as in [CED]): values per
# available seat (ICCT: every seat filled; FlyZero: per seat nautical mile)
# are divided by 0.85; MJ/ASNM are divided by 1.852 km/nmi.
# Regional and narrow-body aircraft, missions of 400-1,600 km.
#   [CED]  CE Delft (2025), Tables 6 and 9: 800 km, 85 % occupancy.
#   [ICCT22] Mukhopadhaya and Rutherford (2022), ICCT, Tables 6-7: today's
#          technology; ATR 72 and LH2 turboprop at 400 and 750 km, A320neo and
#          LH2 narrow-body at 1,500 km; LH2 tank gravimetric index 0.2 / 0.35.
#   [FZ]   ATI FlyZero (2022), FZO-AIN-REP-0007, typical missions: ATR72-600
#          and FZR-1E (fuel cell) at 375 nmi, A320neo and FZN-1E (LH2 turbofan)
#          at 850 nmi; concepts with 2030s technology.
#   [ICCT23] Mukhopadhaya (2023), ICCT: ATR 72, LH2 fuel-cell retrofit (58
#          seats instead of 78) and LH2 combustion retrofit, 400 and 700 km.
# ----------------------------------------------------------------------------
LF = 0.85
NMI = 1.852
E_TANK_PKM_DATA = {
    "drop-in": [  # kerosene, HEFA and e-SAF in today's aircraft
        ("CED A320neo 800 km", 0.99),
        ("ICCT22 ATR 72 400 km", 0.96 / LF), ("ICCT22 ATR 72 750 km", 0.89 / LF),
        ("ICCT22 A320neo 1500 km", 0.78 / LF),
        ("FZ ATR72-600 375 nmi", 1.92 / NMI / LF),
        ("FZ A320neo 850 nmi", 1.17 / NMI / LF),
        ("ICCT23 ATR 72 400 km", 0.86 / LF), ("ICCT23 ATR 72 700 km", 0.80 / LF)],
    "LH$_2$ gas turbine": [
        ("CED FZN-1E 800 km", 0.64),
        ("ICCT22 turboprop GI 0.2 400 km", 1.15 / LF),
        ("ICCT22 turboprop GI 0.35 400 km", 1.03 / LF),
        ("ICCT22 turboprop GI 0.2 750 km", 1.06 / LF),
        ("ICCT22 turboprop GI 0.35 750 km", 0.97 / LF),
        ("ICCT22 narrow-body GI 0.2 1500 km", 1.06 / LF),
        ("ICCT22 narrow-body GI 0.35 1500 km", 0.88 / LF),
        ("FZ FZN-1E 850 nmi", 0.92 / NMI / LF),
        ("ICCT23 LH2 combustion 400 km", 0.96 / LF),
        ("ICCT23 LH2 combustion 700 km", 0.90 / LF)],
    "LH$_2$ fuel cell": [
        ("CED FZR-1E 800 km", 1.27),
        ("FZ FZR-1E 375 nmi", 2.01 / NMI / LF),
        ("ICCT23 LH2 fuel cell 400 km", 0.54 / LF),
        ("ICCT23 LH2 fuel cell 700 km", 0.53 / LF)],
    "Battery-electric": [("CED E9X 800 km", 0.70)],
}
E_TANK_PKM = {k: (min(v for _, v in d), max(v for _, v in d))
              for k, d in E_TANK_PKM_DATA.items()}


def rng(lo, hi):
    return (min(lo, hi), max(lo, hi))


def routes(ci_el, tag):
    """Return {name: dict(E_wtt, G_wtt, E_ttw, G_ttw)} with (min, max) tuples
    for the electric routes, given an electricity carbon intensity range."""
    out = {}
    # battery-electric
    e_wtt = rng(1 / ETA_BAT_LEG[0], 1 / ETA_BAT_LEG[1])
    e_ttw = rng(1 / (ETA_BAT_LEG[0] * ETA_MOT[0]), 1 / (ETA_BAT_LEG[1] * ETA_MOT[1]))
    out["Battery-electric" + tag] = dict(
        E_wtt=e_wtt, G_wtt=(ci_el[0] * e_wtt[0], ci_el[1] * e_wtt[1]),
        E_ttw=e_ttw, G_ttw=(0.0, 0.0), comb=0.0)
    # liquid hydrogen: electricity per MJ of LH2 in the tank
    e_h2 = rng((1 / ETA_ELY[0] + W_LIQ[0]) / ETA_H2_STORE[0],
               (1 / ETA_ELY[1] + W_LIQ[1]) / ETA_H2_STORE[1])
    g_h2 = (ci_el[0] * e_h2[0], ci_el[1] * e_h2[1])
    out["LH$_2$ fuel cell" + tag] = dict(
        E_wtt=e_h2, G_wtt=g_h2,
        E_ttw=rng(1 / (ETA_FC[0] * ETA_MOT[0]), 1 / (ETA_FC[1] * ETA_MOT[1])),
        G_ttw=(0.0, 0.0), comb=0.0)
    out["LH$_2$ gas turbine" + tag] = dict(
        E_wtt=e_h2, G_wtt=g_h2,
        E_ttw=rng(1 / ETA_GT[0], 1 / ETA_GT[1]), G_ttw=(0.0, 0.0), comb=0.0)
    # e-SAF (PtL with DAC): uptake of 73 g/MJ booked upstream
    e_ptl = rng(1 / ETA_PTL[0], 1 / ETA_PTL[1])
    out["e-SAF gas turbine" + tag] = dict(
        E_wtt=e_ptl,
        G_wtt=(ci_el[0] * e_ptl[0] - G_COMB, ci_el[1] * e_ptl[1] - G_COMB),
        E_ttw=rng(1 / ETA_GT[0], 1 / ETA_GT[1]),
        G_ttw=(G_COMB / ETA_GT[1], G_COMB / ETA_GT[0]), comb=G_COMB)
    return out


def wtw(r):
    """Well-to-wake bounds per MJ at the shaft (monotone in every input)."""
    e = (r["E_wtt"][0] * r["E_ttw"][0], r["E_wtt"][1] * r["E_ttw"][1])
    g_carrier = (r["G_wtt"][0] + r["comb"], r["G_wtt"][1] + r["comb"])
    g = (g_carrier[0] * r["E_ttw"][0], g_carrier[1] * r["E_ttw"][1])
    return e, g


COLORS = {  # fixed order, one hue per route
    "Fossil kerosene": "#4d4d4d",
    "HEFA": "#008a17",
    "e-SAF": "#6a4ce2",
    "LH$_2$ gas turbine": "#f47230",
    "LH$_2$ fuel cell": "#257de0",
    "Battery-electric": "#00a888",
}


def all_routes():
    """List of (route, variant, segment bounds). variant: '', 'wind', 'grid'."""
    gt = rng(1 / ETA_GT[0], 1 / ETA_GT[1])
    out = [("Fossil kerosene", "", dict(E_wtt=E_WTT_FOSSIL, G_wtt=G_WTT_FOSSIL,
                                        E_ttw=gt, comb=G_COMB)),
           ("HEFA", "", dict(E_wtt=E_WTT_HEFA,
                             G_wtt=(G_WTW_HEFA[0] - G_COMB, G_WTW_HEFA[1] - G_COMB),
                             E_ttw=gt, comb=G_COMB))]
    for variant, ci in (("wind", CI_WIND), ("grid", CI_GRID)):
        for name, r in routes(ci, "").items():
            out.append((name.replace("e-SAF gas turbine", "e-SAF"), variant, r))
    return out


def ttw_emissions(r):
    return (r["comb"] * r["E_ttw"][0], r["comb"] * r["E_ttw"][1])


def box(ax, x, y, color, variant, min_h=0.0, alpha=0.35, z=1):
    h = max(y[1] - y[0], min_h)
    y0 = y[0] if y[1] - y[0] >= min_h else 0.5 * (y[0] + y[1]) - 0.5 * min_h
    if variant == "grid":
        ax.add_patch(Rectangle((x[0], y0), x[1] - x[0], h, fill=False,
                               edgecolor=color, hatch="////", lw=1.0, ls="--",
                               zorder=z))
    else:
        ax.add_patch(Rectangle((x[0], y0), x[1] - x[0], h, facecolor=color,
                               alpha=alpha, edgecolor="none", zorder=z))
        ax.add_patch(Rectangle((x[0], y0), x[1] - x[0], h, fill=False,
                               edgecolor=color, lw=1.0, zorder=z))


def main(outfile="wtw_routes.pdf"):
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig = plt.figure(figsize=(6.5, 6.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.25], hspace=0.38, wspace=0.3)
    ax_a, ax_b, ax_c = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), \
        fig.add_subplot(gs[1, :])
    data = all_routes()

    rows = []
    for name, variant, r in data:
        e, g = wtw(r)
        rows.append((name, variant, r["E_wtt"], r["G_wtt"], r["E_ttw"],
                     ttw_emissions(r), e, g))
    # draw the widest boxes first, so that small boxes stay visible on top
    order = sorted(range(len(data)), key=lambda i: -np.log(rows[i][6][1] / rows[i][6][0])
                   * np.log(max(rows[i][7][1], 1) / max(rows[i][7][0], 1)))
    for z, i in enumerate(order):
        name, variant, r = data[i]
        c = COLORS[name]
        alpha = 0.15 if name == "HEFA" else 0.35
        # (a) well-to-tank, per MJ of carrier (same box for both LH2 routes)
        if name != "LH$_2$ gas turbine":
            box(ax_a, r["E_wtt"], r["G_wtt"], c, variant, min_h=2.0,
                alpha=alpha, z=z + 1)
        # (c) well-to-wake, per MJ at the shaft
        box(ax_c, rows[i][6], rows[i][7], c, variant, alpha=alpha, z=z + 1)

    # (b) tank-to-wake does not depend on how the carrier was produced
    seen = set()
    for name, variant, r in data:
        key = (round(r["E_ttw"][0], 3), r["comb"])
        if key in seen:
            continue
        seen.add(key)
        box(ax_b, r["E_ttw"], ttw_emissions(r), COLORS[name], "", min_h=6.0)

    # direct labels ---------------------------------------------------------
    lab = dict(fontsize=7, va="center")
    ax_b.text(2.92, 250, "any hydrocarbon fuel\n(kerosene, HEFA, e-SAF)\nin a gas turbine",
              ha="center", va="bottom", fontsize=7)
    ax_b.text(2.92, 14, "LH$_2$ gas turbine", ha="center", **lab)
    ax_b.text(1.80, 14, "LH$_2$ fuel cell", ha="center", **lab)
    ax_b.text(1.16, 30, "battery", ha="center", **lab)

    ax_a.set(xlabel="energy in / energy in the tank [MJ/MJ]",
             ylabel="gCO$_2$e per MJ in the tank",
             title="(a) Well-to-tank", xlim=(0.9, 3.7), ylim=(-80, 145))
    ax_a.axhline(0, color="0.6", lw=0.6)
    ax_b.set(xlabel="energy in the tank / shaft work [MJ/MJ]",
             ylabel="gCO$_2$ emitted in flight per MJ at the shaft",
             title="(b) Tank-to-wake", xlim=(0.9, 3.6), ylim=(-10, 330))
    ax_c.set(xscale="log", yscale="log", xlim=(1, 16), ylim=(1, 1000),
             xlabel="energy in / shaft work [MJ/MJ]",
             ylabel="gCO$_2$e per MJ at the shaft",
             title="(c) Well-to-wake")
    ax_c.set_xticks([1, 2, 3, 5, 10])
    ax_c.set_xticklabels(["1", "2", "3", "5", "10"])
    for ax in (ax_a, ax_b, ax_c):
        ax.grid(alpha=0.3, lw=0.5, which="major")
    ax_a.autoscale_view()
    ax_a.relim()

    # legend: routes (color) + variant (fill/hatch)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor=c, alpha=0.5, edgecolor=c, label=n)
               for n, c in COLORS.items()]
    handles += [Patch(facecolor="0.6", alpha=0.35, edgecolor="0.3",
                      label="wind electricity (electric routes)"),
                Patch(fill=False, hatch="////", edgecolor="0.3", ls="--",
                      label="EU grid mix 2025 (electric routes)")]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.06))
    # direct labels (positions chosen by hand for the sourced ranges)
    t = dict(fontsize=6.5, va="center", color="0.15")
    for x, y, txt, ha in [
            (1.40, 10, "battery (wind)", "left"), (1.40, 74, "battery (grid)", "left"),
            (2.68, 7, "LH$_2$ FC (wind)", "right"), (2.68, 175, "LH$_2$ FC (grid)", "right"),
            (2.68, 275, "fossil kerosene", "right"),
            (5.6, 6.4, "LH$_2$ GT (wind)", "center"), (4.3, 500, "LH$_2$ GT (grid)", "right"),
            (9.8, 12, "e-SAF (wind)", "left"), (9.8, 420, "e-SAF (grid)", "left"),
            (12.3, 60, "HEFA", "left")]:
        ax_c.text(x, y, txt, ha=ha, **t)
    for x, y, txt, ha in [
            (1.29, 30, "fossil", "center"), (1.04, 75, "battery", "right"),
            (1.96, 122, "LH$_2$", "center"), (2.47, 104, "e-SAF", "center"),
            (2.47, -76, "e-SAF", "center"), (3.45, 8, "HEFA", "right")]:
        ax_a.text(x, y, txt, ha=ha, **t)
    fig.savefig(outfile, bbox_inches="tight")
    return rows


def per_pkm():
    """Well-to-wake energy [MJ/pkm] and emissions [gCO2e/pkm] bounds:
    E = E_WtT * e_tank, G = (G_WtT + G_comb) * e_tank."""
    out = []
    for name, variant, r in all_routes():
        key = name if name in E_TANK_PKM else "drop-in"
        e_t = E_TANK_PKM[key]
        e = (r["E_wtt"][0] * e_t[0], r["E_wtt"][1] * e_t[1])
        g = ((r["G_wtt"][0] + r["comb"]) * e_t[0], (r["G_wtt"][1] + r["comb"]) * e_t[1])
        out.append((name, variant, e_t, e, g))
    return out


def main_pkm(outfile="wtw_routes_pkm.pdf"):
    """Two panels: electric routes with wind (a) and EU-grid (b) electricity;
    fossil kerosene and HEFA are repeated in both as references."""
    from matplotlib.patches import Patch
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.6), sharey=True)
    rows = per_pkm()
    for ax, panel, title in zip(axes, ("wind", "grid"),
                                ("(a) wind electricity", "(b) EU grid mix 2025")):
        sel = [r for r in rows if r[1] in ("", panel)]
        area = [np.log(e[1] / e[0] + 1e-9) * np.log(max(g[1], 1) / max(g[0], 1))
                for *_x, e, g in sel]
        for z, i in enumerate(np.argsort(area)[::-1]):
            name, _, _, e, g = sel[i]
            box(ax, e, g, COLORS[name], "", alpha=0.15 if name == "HEFA" else 0.35,
                z=z + 1)
        ax.set(xscale="log", yscale="log", xlim=(0.5, 12), ylim=(1, 1000),
               xlabel="energy in / passenger-km [MJ/pkm]", title=title)
        ax.set_xticks([0.5, 1, 2, 5, 10])
        ax.set_xticklabels(["0.5", "1", "2", "5", "10"])
        ax.grid(alpha=0.3, lw=0.5)
        for xy, xyt, txt in PKM_LABELS[panel]:
            ax.annotate(txt, xy=xy, xytext=xyt, fontsize=6.5, color="0.15",
                        ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.5, color="0.4"))
    axes[0].set_ylabel("gCO$_2$e per passenger-km")
    handles = [Patch(facecolor=c, alpha=0.5, edgecolor=c, label=n)
               for n, c in COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=7,
               frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(outfile, bbox_inches="tight")
    return rows


# Direct labels (box point, text position, text), placed by hand for the
# default ranges. If you change the inputs, move or remove them.
PKM_LABELS = {
    "wind": [((0.94, 90), (0.66, 250), "fossil\nkerosene"),
             ((4.29, 40), (7.0, 70), "HEFA"),
             ((0.74, 3), (0.62, 1.8), "battery"),
             ((1.0, 25), (0.7, 35), "LH$_2$ FC\nand GT"),
             ((3.48, 8), (6.5, 6), "e-SAF")],
    "grid": [((0.94, 66), (0.7, 15), "fossil\nkerosene"),
             ((4.29, 40), (7.0, 70), "HEFA"),
             ((0.74, 44), (0.6, 44), "battery"),
             ((1.3, 175), (0.9, 420), "LH$_2$ FC\nand GT"),
             ((3.48, 150), (6.5, 300), "e-SAF")],
}


if __name__ == "__main__":
    # Check against CE Delft point values (grid electricity per MJ at shaft):
    # battery 1.23, LH2 fuel cell 2.89, LH2 turbine 4.24, e-SAF 5.24.
    ced = {
        "battery": 1 / (0.95 * 0.95 * 0.90),
        "LH2 FC": (1 / 0.71 + 0.46 / 1.73) / 0.99 / (0.65 * 0.90),
        "LH2 GT": (1 / 0.71 + 0.46 / 1.73) / 0.99 / 0.40,
        "e-SAF": 1 / 0.48 / 0.40,
    }
    for k, v in ced.items():
        print(f"CE Delft check {k:8s}: {v:.2f} MJ_el / MJ_shaft")
    rows_pkm = main_pkm()
    print("\nper passenger-km  (e_tank [MJ/pkm], E_WtW [MJ/pkm], G_WtW [gCO2e/pkm])")
    for n, v, et, e, g in rows_pkm:
        print(f"{n:22s}{v:5s}" + "".join(f"{lo:8.2f}-{hi:<7.2f}" for lo, hi in (et, e, g)))
    rows = main()
    print(f"{'route':22s}{'var':5s}{'E_WtT':>12s}{'G_WtT':>14s}{'E_TtW':>12s}"
          f"{'G_TtW':>14s}{'E_WtW':>12s}{'G_WtW':>14s}")
    for n, v, *b in rows:
        print(f"{n:22s}{v:5s}" + "".join(f"{lo:7.2f}-{hi:<6.2f}" if abs(hi) < 10
                                          else f"{lo:7.0f}-{hi:<6.0f}" for lo, hi in b))
