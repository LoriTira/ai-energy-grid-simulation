"""
SYSTEM DYNAMICS SIMULATION v5 — CAPACITY-BASED RATE FORMULA, THREE LOOPS CLOSED
================================================================================
Rate identity (unchanged from v4):
  infra_cost_per_kwh = (grid_capacity × $695/kW) / (total_energy)
  avg_rate           = $0.08 + infra_cost_per_kwh − direct_savings_effect

All three feedback loops from the thesis CLD are now endogenous in code:

  B1  Rate brake (balancing)
      Electrification → (+) Peak → (+) Capacity → (+) Infra $/kWh
                     → (+) Avg $/kWh → (−) Electrification
      Implemented via `elec_mult` with rate elasticity −0.4.

  R1  Virtuous cycle (reinforcing)
      AI agents → (−) Peak → (−) Capacity → (−) Infra $/kWh → (−) Avg $/kWh
              → (+) Electrification → (+) AI agents (through adj_n_elec)
      Implemented via `elec_mult` feeding `adj_n_elec`, and
      `n_ai_homes = ai_pen × adj_n_elec`.

  R2  Word-of-mouth (reinforcing)
      AI agents → (+) Direct Savings → (+) AI agents
      Implemented via `wom_multiplier` lifting the base adoption trajectory
      when households observe realized savings vs. the 2025 baseline rate.
      Clipped at an 85% ceiling.

$695/kW = $800/kW ÷ 1.15 (adjusting from per-kW-of-peak to per-kW-of-capacity
since grid capacity includes 15% reserve margin above peak).
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import os

YEARS = np.arange(2025, 2041)
N = len(YEARS)

# ============================================================
# ISO-NE DEMAND TRAJECTORIES — 2025-2040
# ============================================================
# Sources:
#   (1) ISO-NE CELT 2025 Forecast Report — year-by-year net 50/50 summer peak,
#       net 50/50 winter peak, net annual energy, and winter electrification
#       (transport + heating) peak increment for 2025-2034.
#   (2) ISO-NE May 2025 20-year extended forecast endpoints for 2045:
#       summer peak 32,021 MW; winter peak 40,278 MW; net energy 168,789 GWh.
#       (ISO Newswire, "ISO-NE innovations push electricity forecast further
#       into the future," May 19, 2025.)
#
# Method: 2025-2034 uses exact CELT values. 2035-2040 is read off a linear
# interpolation from the CELT 2034 endpoint to the ISO-NE 2045 endpoint.
# This construction eliminates the prior slope discontinuity at 2034 and
# grounds every data point in ISO-NE's own published forecasts.

# CELT 2025 year-by-year (index 0 = 2025 … index 9 = 2034)
CELT_SUMMER_PEAK = np.array([
    24_679, 24_787, 24_906, 25_085, 25_348,
    25_642, 25_918, 26_223, 26_578, 26_983,
])  # MW, 50/50 net summer peak
CELT_WINTER_PEAK = np.array([
    19_933, 20_258, 20_703, 21_173, 21_755,
    22_329, 22_962, 23_883, 24_831, 25_969,
])  # MW, 50/50 net winter peak
CELT_NET_ENERGY = np.array([
    117_262, 117_829, 118_591, 119_559, 120_659,
    122_044, 123_747, 125_761, 128_034, 130_665,
])  # GWh, net annual energy
CELT_ELEC_PEAK = np.array([
    197,   525,   924, 1_393, 1_964,
    2_574, 3_258, 4_258, 5_298, 6_516,
])  # MW, incremental winter peak from transport + heating electrification

# ISO-NE May 2025 20-year extended-forecast endpoints
ISO_NE_2045_SUMMER_PEAK = 32_021   # MW
ISO_NE_2045_WINTER_PEAK = 40_278   # MW
ISO_NE_2045_NET_ENERGY  = 168_789  # GWh
# Electrification 2045 is not separately published; extrapolate at the
# 2033→2034 CELT slope (most recent ISO-NE-stated rate).
_ELEC_SLOPE = CELT_ELEC_PEAK[-1] - CELT_ELEC_PEAK[-2]
ISO_NE_2045_ELEC_PEAK = CELT_ELEC_PEAK[-1] + _ELEC_SLOPE * 11


def build_trajectory(celt_array, v2045):
    """Trajectory grounded in ISO-NE official forecasts, C1-continuous at 2034.

    2025-2034: CELT 2025 year-by-year (exact values).
    2035-2040: quadratic y(x) = a·(year-2034)² + s·(year-2034) + v2034,
               where s is the CELT 2033→2034 slope and a is chosen so y(2045)
               equals the ISO-NE 20-year-extended 2045 endpoint. This matches
               CELT's slope at 2034 (no slope discontinuity) and still honors
               ISO-NE's published 2045 value.
    """
    assert len(celt_array) == 10, "CELT array must cover 2025-2034 inclusive"
    vals = np.zeros(N)
    vals[:10] = celt_array
    v2034 = celt_array[-1]
    s_celt = celt_array[-1] - celt_array[-2]          # CELT 2033→2034 slope
    a = (v2045 - v2034 - s_celt * 11) / (11 ** 2)     # quadratic coefficient
    for i in range(10, N):
        dx = (2025 + i) - 2034
        vals[i] = a * dx * dx + s_celt * dx + v2034
    return vals


bau_summer_peak     = build_trajectory(CELT_SUMMER_PEAK, ISO_NE_2045_SUMMER_PEAK)
bau_winter_peak     = build_trajectory(CELT_WINTER_PEAK, ISO_NE_2045_WINTER_PEAK)
bau_energy          = build_trajectory(CELT_NET_ENERGY,  ISO_NE_2045_NET_ENERGY)
bau_system_peak     = np.maximum(bau_summer_peak, bau_winter_peak)
elec_peak_increment = build_trajectory(CELT_ELEC_PEAK,   ISO_NE_2045_ELEC_PEAK)

# --- Parameters ---
FIRM_CAPACITY_2025 = 30_000
ANNUAL_RETIREMENTS = 250
RESERVE_MARGIN = 0.15
PLANNING_HORIZON = 3
CONSTRUCTION_RATE = 0.50

ENERGY_COST = 0.08
COST_PER_KW_CAPACITY = 695      # $800/kW-peak ÷ 1.15 reserve margin = $695/kW-capacity
PEAKER_COST_PER_MW = 1_200_000

FLEXIBILITY_FRACTION = 0.50
PEAK_PER_HOME = 3.0
AVG_KWH_PER_HOME = 10_500
PCT_ENERGY_SHIFTED = 0.15
PEAK_OFFPEAK_DIFF = 0.10
RATE_ELASTICITY = -0.4

# R2 word-of-mouth closure: adoption lifts additively when households observe
# realized savings vs. the 2025 baseline rate. One-year lag on avg_rate[t-1]
# keeps the loop causal. The boost is a fraction of the observed saving,
# expressed in percentage points of adoption. K_R2 = 0.5 means a 10% rate
# saving adds +5 percentage points to penetration beyond the base trajectory.
# The additive form avoids the compounding blow-up of a multiplicative form
# when the base trajectory is already high (default opt-in).
BASELINE_RATE = 0.258      # 2025 reconciled Massachusetts blended rate
K_R2          = 0.5        # word-of-mouth coefficient (pp lift per unit of rate saving)
AI_PEN_CAP    = 0.85       # hard ceiling on effective penetration


def simulate(scenario, with_feedback=True):

    if scenario == 'bau':
        ai_pen_base = np.zeros(N)
    elif scenario == 'moderate':
        ai_pen_base = np.linspace(0.05, 0.25, N)
    elif scenario == 'default_optin':
        t_norm = np.linspace(0, 1, N)
        ai_pen_base = 0.75 / (1 + np.exp(-8 * (t_norm - 0.35)))
        ai_pen_base = np.clip(ai_pen_base, 0.05, 0.75)

    ai_pen     = np.zeros(N)   # effective (post-R2) penetration, realized year by year
    wom_boost  = np.zeros(N)   # fractional lift from R2 each year

    system_peak = np.zeros(N)
    total_energy = np.zeros(N)
    grid_cap = np.zeros(N)
    avg_demand = np.zeros(N)
    grid_util = np.zeros(N)
    infra_rate = np.zeros(N)
    avg_rate = np.zeros(N)
    annual_capex = np.zeros(N)
    cumulative_capex = np.zeros(N)
    peak_reduction = np.zeros(N)
    n_ai_homes = np.zeros(N)
    savings_kwh = np.zeros(N)
    elec_mult = np.ones(N)
    reserve_actual = np.zeros(N)

    grid_cap[0] = FIRM_CAPACITY_2025

    for t in range(N):

        # --- Electrification feedback (B1 rate brake, part of R1) ---
        if t > 1 and with_feedback and scenario != 'bau':
            baseline = avg_rate[0]
            if baseline > 0:
                ratio = avg_rate[t-1] / baseline
                elec_mult[t] = np.clip(1.0 + RATE_ELASTICITY * (ratio - 1.0), 0.8, 1.3)
        else:
            elec_mult[t] = 1.0

        # --- R2 word-of-mouth closure ---
        # Households observe last-year's realized rate vs. the 2025 baseline.
        # The fraction of savings observed lifts adoption additively above the
        # base trajectory. BAU is immune (ai_pen_base is zero). The total is
        # clipped to AI_PEN_CAP to prevent blow-up.
        if t > 0 and scenario != 'bau':
            visible_saving_frac = max(0.0, (BASELINE_RATE - avg_rate[t-1]) / BASELINE_RATE)
            wom_boost[t] = K_R2 * visible_saving_frac
        else:
            wom_boost[t] = 0.0
        ai_pen[t] = min(AI_PEN_CAP, ai_pen_base[t] + wom_boost[t])

        adj_elec_peak = elec_peak_increment[t] * elec_mult[t]
        adj_n_elec = adj_elec_peak * 1000 / PEAK_PER_HOME
        n_ai_homes[t] = ai_pen[t] * adj_n_elec

        # --- Peak demand ---
        n_unmanaged = adj_n_elec - n_ai_homes[t]
        unmanaged_mw = n_unmanaged * PEAK_PER_HOME / 1000
        managed_mw = n_ai_homes[t] * PEAK_PER_HOME * (1 - FLEXIBILITY_FRACTION) / 1000
        actual_elec_peak = unmanaged_mw + managed_mw
        peak_reduction[t] = adj_elec_peak - actual_elec_peak

        base_peak = bau_system_peak[t] - elec_peak_increment[t]
        system_peak[t] = base_peak + actual_elec_peak

        # --- Energy ---
        base_e = bau_energy[t] - (elec_peak_increment[t] * 1000 / PEAK_PER_HOME * AVG_KWH_PER_HOME / 1e6)
        elec_e = adj_n_elec * AVG_KWH_PER_HOME / 1e6
        total_energy[t] = base_e + elec_e

        # --- Grid capacity (forward-looking, with retirements) ---
        t_ahead = min(t + PLANNING_HORIZON, N - 1)
        if t > 0:
            projected_peak = system_peak[t] + (system_peak[t] - system_peak[max(0, t-1)]) * PLANNING_HORIZON
            projected_peak = max(projected_peak, system_peak[t])
        else:
            projected_peak = system_peak[t]

        required_now = system_peak[t] * (1 + RESERVE_MARGIN)
        required_future = projected_peak * (1 + RESERVE_MARGIN)
        target = max(required_now, required_future)

        retirement = ANNUAL_RETIREMENTS if t > 0 else 0
        available = (grid_cap[t-1] if t > 0 else FIRM_CAPACITY_2025) - retirement

        if target > available:
            gap = target - available
            addition = gap * CONSTRUCTION_RATE
            grid_cap[t] = available + addition
            annual_capex[t] = addition * PEAKER_COST_PER_MW
        else:
            grid_cap[t] = available

        cumulative_capex[t] = (cumulative_capex[t-1] if t > 0 else 0) + annual_capex[t]
        reserve_actual[t] = (grid_cap[t] - system_peak[t]) / system_peak[t]

        # --- Grid utilization = avg demand / grid capacity ---
        avg_demand[t] = total_energy[t] * 1000 / 8760
        grid_util[t] = avg_demand[t] / grid_cap[t]

        # --- CAPACITY-BASED RATE FORMULA ---
        # infra_cost = (grid_capacity × $695/kW) / total_energy
        # This is equivalent to: $695 / (grid_utilization × 8760)
        total_infra_cost = grid_cap[t] * 1000 * COST_PER_KW_CAPACITY  # MW→kW × $/kW
        infra_rate[t] = total_infra_cost / (total_energy[t] * 1e6)  # $/kWh

        # --- Direct savings ---
        total_sav = n_ai_homes[t] * PCT_ENERGY_SHIFTED * AVG_KWH_PER_HOME * PEAK_OFFPEAK_DIFF
        savings_kwh[t] = total_sav / (total_energy[t] * 1e6) if total_energy[t] > 0 else 0

        # --- Average rate ---
        avg_rate[t] = ENERGY_COST + infra_rate[t] - savings_kwh[t]

    return {
        'years': YEARS, 'scenario': scenario,
        'system_peak': system_peak, 'total_energy': total_energy,
        'grid_capacity': grid_cap, 'avg_demand': avg_demand,
        'grid_utilization': grid_util, 'infra_rate': infra_rate,
        'avg_rate': avg_rate, 'annual_capex': annual_capex,
        'cumulative_capex': cumulative_capex, 'peak_reduction': peak_reduction,
        'n_ai_homes': n_ai_homes, 'savings_kwh': savings_kwh,
        'elec_mult': elec_mult, 'reserve_margin': reserve_actual,
        'ai_pen_base': ai_pen_base, 'ai_pen': ai_pen, 'wom_boost': wom_boost,
    }


# ============================================================
# RUN
# ============================================================
results = {sc: simulate(sc) for sc in ['bau', 'moderate', 'default_optin']}

LABELS = {
    'bau': 'Scenario 1: BAU (flat rates, no AI)',
    'moderate': 'Scenario 2: Opt-in AI agents (~20%)',
    'default_optin': 'Scenario 3: Default opt-in AI (~70%)',
}

print("=" * 80)
print("SIMULATION v5 — THREE LOOPS CLOSED (B1 + R1 + R2)")
print("Rate = $0.08 + (Grid_Capacity × $695/kW) / Total_Energy - Savings")
print("=" * 80)

for sc in ['bau', 'moderate', 'default_optin']:
    r = results[sc]
    print(f"\n--- {LABELS[sc]} ---")
    print(f"  Peak 2025 / 2035 / 2040:  {r['system_peak'][0]:>7,.0f} / {r['system_peak'][10]:>7,.0f} / {r['system_peak'][-1]:>7,.0f} MW")
    print(f"  Grid cap 2025 / 2035 / 40: {r['grid_capacity'][0]:>7,.0f} / {r['grid_capacity'][10]:>7,.0f} / {r['grid_capacity'][-1]:>7,.0f} MW")
    print(f"  Grid util 2025/35/40:     {r['grid_utilization'][0]*100:.1f}% / {r['grid_utilization'][10]*100:.1f}% / {r['grid_utilization'][-1]*100:.1f}%")
    print(f"  Cumulative CapEx:         ${r['cumulative_capex'][-1]/1e9:>7.2f}B")
    print(f"  Rate 2025 / 2035 / 2040:  ${r['avg_rate'][0]:.3f} / ${r['avg_rate'][10]:.3f} / ${r['avg_rate'][-1]:.3f} /kWh")
    print(f"  Rate change 2025->2040:   {(r['avg_rate'][-1]/r['avg_rate'][0]-1)*100:>+7.1f}%")
    print(f"  Peak reduction 2040:      {r['peak_reduction'][-1]:>7,.0f} MW")
    print(f"  AI homes 2040:            {r['n_ai_homes'][-1]:>7,.0f}")
    print(f"  AI penetration 2040:      base {r['ai_pen_base'][-1]*100:.1f}% → effective {r['ai_pen'][-1]*100:.1f}% (R2 boost +{r['wom_boost'][-1]*100:.1f} pp)")

bau = results['bau']; mod = results['moderate']; defopt = results['default_optin']
print(f"\n{'='*80}")
print("KEY COMPARISONS (by 2040)")
print(f"{'='*80}")
print(f"\n  Default opt-in vs. BAU:")
print(f"    Peak avoided:          {bau['system_peak'][-1]-defopt['system_peak'][-1]:>8,.0f} MW ({(bau['system_peak'][-1]-defopt['system_peak'][-1])/bau['system_peak'][-1]*100:.1f}%)")
print(f"    CapEx deferred:        ${(bau['cumulative_capex'][-1]-defopt['cumulative_capex'][-1])/1e9:>8.2f}B")
print(f"    Rate savings:          ${bau['avg_rate'][-1]-defopt['avg_rate'][-1]:>8.4f}/kWh ({(1-defopt['avg_rate'][-1]/bau['avg_rate'][-1])*100:.1f}%)")
print(f"    Grid util gain:        {(defopt['grid_utilization'][-1]-bau['grid_utilization'][-1])*100:>+7.1f} pp")
print(f"\n  Moderate vs. BAU:")
print(f"    Peak avoided:          {bau['system_peak'][-1]-mod['system_peak'][-1]:>8,.0f} MW")
print(f"    CapEx deferred:        ${(bau['cumulative_capex'][-1]-mod['cumulative_capex'][-1])/1e9:>8.2f}B")
print(f"    Rate savings:          {(1-mod['avg_rate'][-1]/bau['avg_rate'][-1])*100:>8.1f}%")


# ============================================================
# CHARTS
# ============================================================
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.size': 11,
    'axes.titlesize': 13, 'axes.titleweight': 'bold',
    'axes.labelsize': 11, 'legend.fontsize': 9.5,
    'figure.facecolor': 'white', 'axes.facecolor': 'white',
    'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
    'axes.spines.top': False, 'axes.spines.right': False,
    'lines.linewidth': 2.2,
})

C_BAU = '#D85A30'; C_MOD = '#378ADD'; C_DEF = '#1D9E75'; C_GRAY = '#888780'
COLORS = {'bau': C_BAU, 'moderate': C_MOD, 'default_optin': C_DEF}

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'charts_v4')
os.makedirs(out, exist_ok=True)

# --- 1: Peak Demand + Capacity ---
fig, ax = plt.subplots(figsize=(9, 5.5))
for sc in ['bau', 'moderate', 'default_optin']:
    r = results[sc]
    ls = '--' if sc == 'bau' else '-'
    ax.plot(r['years'], r['system_peak']/1000, ls, color=COLORS[sc], label=LABELS[sc],
            linewidth=2.5 if sc != 'bau' else 2)
ax.plot(YEARS, results['bau']['grid_capacity']/1000, ':', color=C_GRAY, linewidth=1.5,
        label='BAU grid capacity (with builds)')
ax.fill_between(YEARS, results['default_optin']['system_peak']/1000,
                results['bau']['system_peak']/1000, alpha=0.12, color=C_DEF)
ax.axhline(y=30, color=C_GRAY, linewidth=0.8, linestyle='-.', alpha=0.5)
ax.text(2025.2, 30.4, 'Firm capacity 2025 (30 GW)', fontsize=8.5, color=C_GRAY)
ax.set_xlabel('Year'); ax.set_ylabel('GW')
ax.set_title('System peak demand and grid capacity')
ax.legend(loc='upper left', framealpha=0.95); ax.set_xlim(2025, 2040)
plt.tight_layout()
plt.savefig(f'{out}/01_peak_demand.png', dpi=200, bbox_inches='tight'); plt.close()

# --- 2: Grid Utilization (avg demand / grid capacity) ---
fig, ax = plt.subplots(figsize=(9, 5.5))
for sc in ['bau', 'moderate', 'default_optin']:
    r = results[sc]
    ls = '--' if sc == 'bau' else '-'
    ax.plot(r['years'], r['grid_utilization']*100, ls, color=COLORS[sc], label=LABELS[sc],
            linewidth=2.5 if sc != 'bau' else 2)
ax.fill_between(YEARS, results['bau']['grid_utilization']*100,
                results['default_optin']['grid_utilization']*100, alpha=0.12, color=C_DEF,
                label='Utilization gain from AI')
ax.axhline(y=results['bau']['grid_utilization'][0]*100, color=C_GRAY, linewidth=0.8,
           linestyle=':', alpha=0.6)
ax.text(2037, results['bau']['grid_utilization'][0]*100 + 0.5, '2025 baseline',
        fontsize=8.5, color=C_GRAY, ha='center')
ax.set_xlabel('Year'); ax.set_ylabel('Grid utilization (%)')
ax.set_title('Grid utilization rate (avg demand / grid capacity)')
ax.legend(loc='best', framealpha=0.95); ax.set_xlim(2025, 2040)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:.0f}%'))
plt.tight_layout()
plt.savefig(f'{out}/02_grid_utilization.png', dpi=200, bbox_inches='tight'); plt.close()

# --- 3: Cumulative CapEx ---
fig, ax = plt.subplots(figsize=(9, 5.5))
bau_cx = results['bau']['cumulative_capex']/1e9
mod_cx = results['moderate']['cumulative_capex']/1e9
def_cx = results['default_optin']['cumulative_capex']/1e9
for sc in ['bau', 'moderate', 'default_optin']:
    r = results[sc]
    ls = '--' if sc == 'bau' else '-'
    ax.plot(r['years'], r['cumulative_capex']/1e9, ls, color=COLORS[sc], label=LABELS[sc],
            linewidth=2.5 if sc != 'bau' else 2)
ax.fill_between(YEARS, def_cx, bau_cx, alpha=0.15, color=C_DEF,
                label=f'Deferred: ${bau_cx[-1]-def_cx[-1]:.1f}B (default opt-in)')
ax.fill_between(YEARS, mod_cx, bau_cx, alpha=0.08, color=C_MOD,
                label=f'Deferred: ${bau_cx[-1]-mod_cx[-1]:.1f}B (opt-in)')
ax.set_xlabel('Year'); ax.set_ylabel('Cumulative CapEx ($B)')
ax.set_title('Cumulative infrastructure investment')
ax.legend(loc='upper left', framealpha=0.95); ax.set_xlim(2025, 2040)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'${x:.0f}B'))
plt.tight_layout()
plt.savefig(f'{out}/03_deferred_capex.png', dpi=200, bbox_inches='tight'); plt.close()

# --- 4: Average Rate ---
fig, ax = plt.subplots(figsize=(9, 5.5))
for sc in ['bau', 'moderate', 'default_optin']:
    r = results[sc]
    ls = '--' if sc == 'bau' else '-'
    ax.plot(r['years'], r['avg_rate'], ls, color=COLORS[sc], label=LABELS[sc],
            linewidth=2.5 if sc != 'bau' else 2)
ax.fill_between(YEARS, results['default_optin']['avg_rate'],
                results['bau']['avg_rate'], alpha=0.12, color=C_DEF,
                label='Rate reduction from AI')
for sc in ['bau', 'default_optin']:
    r = results[sc]
    ax.annotate(f'${r["avg_rate"][-1]:.3f}', xy=(2040, r['avg_rate'][-1]),
                xytext=(2040.3, r['avg_rate'][-1]), fontsize=10,
                color=COLORS[sc], fontweight='bold', va='center')
ax.set_xlabel('Year'); ax.set_ylabel('$/kWh')
ax.set_title('Average electricity rate')
ax.legend(loc='upper left', framealpha=0.95); ax.set_xlim(2025, 2041)
ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'${x:.3f}'))
plt.tight_layout()
plt.savefig(f'{out}/04_avg_rate.png', dpi=200, bbox_inches='tight'); plt.close()

# --- 5: Rate Decomposition ---
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5), sharey=True)
for ax, sc, title in [(ax1, 'bau', 'BAU: flat rates, no AI'),
                       (ax2, 'default_optin', 'Default opt-in AI (~70%)')]:
    r = results[sc]
    e = np.full(N, ENERGY_COST)
    ax.fill_between(YEARS, 0, e, alpha=0.5, color='#85B7EB', label='Energy ($0.08/kWh)')
    ax.fill_between(YEARS, e, e + r['infra_rate'], alpha=0.5, color='#F0997B', label='Infrastructure')
    ax.plot(YEARS, r['avg_rate'], '-', color='black', linewidth=1.8, label='Total rate')
    if sc != 'bau':
        ax.fill_between(YEARS, r['avg_rate'], r['avg_rate'] + r['savings_kwh'],
                        alpha=0.4, color=C_DEF, label='AI direct savings')
    ax.set_xlabel('Year'); ax.set_title(title, fontsize=11)
    ax.set_xlim(2025, 2040); ax.legend(fontsize=8.5, framealpha=0.95)
ax1.set_ylabel('$/kWh')
ax1.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'${x:.2f}'))
fig.suptitle('Rate decomposition: energy + infrastructure cost', fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(f'{out}/05_rate_decomposition.png', dpi=200, bbox_inches='tight'); plt.close()

# --- 6: Sensitivity ---
fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14, 4.8))
pens = np.arange(0, 0.85, 0.05)
pk, rt, cx = [], [], []
for pen in pens:
    t = N - 1
    ne = elec_peak_increment[t] * 1000 / PEAK_PER_HOME
    nai = pen * ne
    up = (ne - nai) * PEAK_PER_HOME / 1000
    mp = nai * PEAK_PER_HOME * (1 - FLEXIBILITY_FRACTION) / 1000
    bp = bau_system_peak[t] - elec_peak_increment[t]
    sp = bp + up + mp
    req = sp * (1 + RESERVE_MARGIN)
    remaining = FIRM_CAPACITY_2025 - 15 * ANNUAL_RETIREMENTS
    gc = max(remaining, req)
    te = bau_energy[t]
    infra = (gc * 1000 * COST_PER_KW_CAPACITY) / (te * 1e6)
    sv = nai * PCT_ENERGY_SHIFTED * AVG_KWH_PER_HOME * PEAK_OFFPEAK_DIFF / (te * 1e6)
    ar = ENERGY_COST + infra - sv
    new_build = max(0, req - remaining) * PEAKER_COST_PER_MW / 1e9
    pk.append(sp / 1000); rt.append(ar); cx.append(new_build)

ax1.plot(pens*100, pk, '-', color=C_DEF, linewidth=2.2)
ax1.set_xlabel('AI penetration (%)'); ax1.set_ylabel('Peak 2040 (GW)')
ax1.set_title('Peak demand', fontsize=11)
ax1.axhline(y=30, color=C_GRAY, linewidth=0.8, linestyle=':', alpha=0.6)

ax2.plot(pens*100, rt, '-', color=C_DEF, linewidth=2.2)
ax2.set_xlabel('AI penetration (%)'); ax2.set_ylabel('Rate 2040 ($/kWh)')
ax2.set_title('Electricity rate', fontsize=11)
ax2.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'${x:.3f}'))

ax3.plot(pens*100, cx, '-', color=C_DEF, linewidth=2.2)
ax3.set_xlabel('AI penetration (%)'); ax3.set_ylabel('New CapEx ($B)')
ax3.set_title('New capacity CapEx', fontsize=11)
ax3.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f'${x:.0f}B'))

fig.suptitle('Sensitivity: AI penetration vs. 2040 outcomes', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(f'{out}/06_sensitivity.png', dpi=200, bbox_inches='tight'); plt.close()

print(f"\nCharts saved to: {out}")
print("Files:", sorted(os.listdir(out)))
