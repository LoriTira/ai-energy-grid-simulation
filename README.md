# AI-Enabled Energy Management — System Dynamics Simulation

System dynamics model of **ISO New England, 2025–2040**, quantifying what happens to grid peak, utilization, capital investment, and retail rates under three adoption architectures for AI-orchestrated household demand:

1. **Business as usual** — flat rates, no AI.
2. **Opt-in (~20 %)** — dynamic pricing available, voluntary enrollment, penetration grows linearly 5 % → 25 %.
3. **Default opt-in (~70 % base, ~80 % post-feedback)** — AI enrollment is the default at new-home builds and new utility accounts, with one-click opt-out. Base trajectory follows a sigmoid 5 % → 75 %, and an endogenous word-of-mouth loop (R2) lifts realized penetration by ~5 additional percentage points at 2040.

This repository is the reproducibility artifact for the quantitative chapter of the MIT Sloan MSMS thesis:

> Tiraboschi, L. (2026). *AI-Enabled Energy Management: Using Agentic Systems to Optimize Grid Utilization, Affordability, and Electrification.* MIT Sloan School of Management.

**Headline result.** Moving from opt-in to default opt-in produces a ~3× multiplier on 2040 peak reduction (**5.2 GW vs 1.7 GW**), defers **$8.5 billion** of capacity investment through 2040, and lowers the 2040 retail rate by **14.4 %** relative to BAU — roughly **$410 per household per year** at typical New England consumption of 10,500 kWh. Devices, tariffs, and flexibility fractions are identical across the AI scenarios; the only variable is the enrollment default.

---

## Causal loop diagram

![Causal loop diagram](CLD.png)

The model is built around one accounting identity — retail rate = energy cost + infrastructure cost per kWh − AI direct savings — and three feedback loops.

**B1 — Rate brake (balancing).** Electrification raises peak demand, which triggers new capacity, which raises the infrastructure rate per kWh, which raises the retail rate, which dampens further electrification via a rate elasticity of −0.4. This is the mechanism by which unmanaged electrification gets expensive enough to slow itself down.

**R1 — Virtuous cycle (reinforcing).** AI agents cut peak demand, which avoids capacity builds, which lowers the infrastructure rate, which lowers the retail rate, which accelerates electrification (the same −0.4 elasticity operating in the opposite direction), which enlarges the flexible-load fleet that AI agents can orchestrate.

**R2 — Word-of-mouth (reinforcing).** AI agents produce visible direct savings on the bill; households observe the savings and opt in at a higher rate than the base trajectory. Implemented as an additive lift on `ai_pen_base` calibrated to 0.5 percentage points of adoption per 1 % of rate saving relative to the 2025 baseline, clipped at an 85 % ceiling.

BAU has no AI agents, so R1 and R2 are inert and only B1 operates. The three-scenario comparison isolates the marginal effect of the enrollment architecture, not of the underlying devices.

---

## Core equations (annual timestep, 2025–2040)

Electrification demand is the sum of baseload (data centers, industrial, commercial), transport (EV), and thermal (heat pumps), all drawn from ISO New England's 2025 CELT Report for 2026–2034 and extended to 2040 via C¹-continuous quadratic interpolation to ISO-NE's May-2025 twenty-year extended forecast endpoints at 2045.

```
ΔP_AI(t)    = ai_pen(t) × N_homes(t) × P_per_home × FLEXIBILITY_FRACTION
P_system(t) = max(P_summer(t), P_winter(t)) − ΔP_AI(t)

# Capacity build trigger (3-yr forward look, 15% reserve, 50% gap closure per year):
Build(t) = 0.5 × max(0, P_system(t+3) × 1.15 − Capacity(t))
Retire(t) = 250 MW/yr

R_infra(t) = Capacity(t) [MW] × 1,000 × $695  /  (Energy(t) [GWh] × 1,000,000)
Savings(t) = ai_pen(t) × N_homes(t) × 10,500 × 0.15 × $0.10  /  Energy(t)

# R2 word-of-mouth closure (this repo's key addition vs. the v4 model):
ai_pen(t) = min(0.85,
              ai_pen_base(t) + 0.5 × max(0, ($0.258 − R_avg(t−1)) / $0.258))

R_avg(t) = $0.08 + R_infra(t) − Savings(t)

# Electrification elasticity (closes R1 and B1):
elec_mult(t) = clip(1 + (−0.4) × (R_avg(t−1)/$0.258 − 1), 0.8, 1.3)
```

Why $695/kW-year for the annualized infrastructure cost coefficient? It decomposes into three independently verifiable buckets — generation ($100–140/kW-yr via FCA-18 clearing plus marginal new entry), regional transmission ($120–160/kW-yr via ISO-NE OATT Schedule 9), and distribution plus retail adders ($420–600/kW-yr via New England investor-owned-utility rate bases) — summing to $560–780/kW-yr of installed capacity after the 15 % reserve-margin conversion. $695 sits at the 62nd percentile of that range. A top-down check against Eversource's 2025 Eastern Massachusetts blended residential rate of $0.258/kWh at ISO-NE's 44.6 % 2025 load factor recovers $695/kW-year to four significant figures; see thesis §4.2.1 and Table 4.2.

---

## Parameters

| Parameter | 2025 value | Source |
|---|---|---|
| Summer peak | 24,679 MW | ISO New England CELT 2025 |
| Winter peak | 19,933 MW | ISO New England CELT 2025 |
| Annual energy | 117,262 GWh | ISO New England CELT 2025 |
| Firm winter capacity | 30,000 MW | CELT 2025 (winter-derated) |
| Annual retirements | 250 MW/yr | ISO-NE queue + forecast |
| Reserve margin | 15 % | ISO-NE Installed Capacity Requirement |
| Capacity planning horizon | 3 years | Forward Capacity Auction lead time |
| Marginal energy cost | $0.08/kWh | ISO-NE wholesale LMP + energy of capacity |
| Infrastructure cost | $695/kW-year | $800/kW-peak ÷ 1.15 reserve margin |
| Peaker plant all-in | $1.2 M/MW | EIA AEO2025; GridLab 2025 |
| Flexibility fraction | 50 % | Weighted EV 70 % / HP 35 % / WH 80 % |
| Energy shifted by AI | 15 % | Conservative vs. Octopus Agile (≥20 %) |
| Peak/off-peak price differential | $0.10/kWh | ISO-NE wholesale spread |
| Rate elasticity of electrification | −0.4 | Davis (2024), Bushnell et al. (2022) |
| **R2 coefficient `K_R2`** | **0.5 pp per 1 % rate saving** | Calibrated; consistent with Fowlie et al. (2021) |

2045 endpoints for the post-2034 trajectory: summer peak 32,021 MW, winter peak 40,278 MW, net energy 168,789 GWh — ISO-NE May-2025 20-year extended forecast.

---

## Scenarios

| Scenario | Base `ai_pen` trajectory | R2 lift at 2040 | Effective 2040 `ai_pen` |
|---|---|---:|---:|
| BAU | 0 everywhere | — | 0 % |
| Opt-in | linear 5 % → 25 % | +0.5 pp | 25.5 % |
| Default opt-in | sigmoid 5 % → 75 % (≈ 70 % by 2035) | +5.3 pp | 79.9 % |

The opt-in lift is tiny because opt-in rate savings vs BAU barely register (< 1 % by 2040); R2 rewards scenarios that are already saving. Default opt-in sees a meaningful reinforcement as observed rate savings grow past 10 % of the 2025 baseline.

---

## How to run

```bash
pip install -r requirements.txt
python3 simulation_final.py
```

Outputs a printed summary block and writes six charts to `charts_v4/`:

- `01_peak_demand.png` — system peak + grid capacity, 2025–2040
- `02_grid_utilization.png` — average demand ÷ grid capacity
- `03_deferred_capex.png` — cumulative infrastructure investment
- `04_avg_rate.png` — average retail rate
- `05_rate_decomposition.png` — energy vs infrastructure components, BAU vs default opt-in
- `06_sensitivity.png` — AI penetration sweep vs 2040 peak, rate, new-capacity capex

Runtime: ≈ 1 second on a 2022 M1 laptop. No external data is downloaded; every forecast value is hard-coded from the published ISO-NE sources.

---

## 2040 outcomes

### Chart 1 — Peak demand

![System peak demand and grid capacity](charts_v4/01_peak_demand.png)

### Chart 2 — Grid utilization

![Grid utilization](charts_v4/02_grid_utilization.png)

### Chart 3 — Cumulative capex

![Cumulative capex](charts_v4/03_deferred_capex.png)

### Chart 4 — Average retail rate

![Average retail rate](charts_v4/04_avg_rate.png)

### Chart 5 — Rate decomposition

![Rate decomposition](charts_v4/05_rate_decomposition.png)

### Chart 6 — Sensitivity to AI penetration

![Sensitivity](charts_v4/06_sensitivity.png)

### Summary

| 2040 endpoint | Business as usual | Opt-in (~20 %) | Default opt-in (~70 %) |
|---|---:|---:|---:|
| System peak | 33.3 GW | 31.6 GW | 28.2 GW |
| Peak vs BAU | — | −1.7 GW (−5.1 %) | −5.2 GW (−15.5 %) |
| Grid utilization | 41.6 % | 44.4 % | 50.9 % |
| Average retail rate | $0.271/kWh | $0.258/kWh | $0.232/kWh |
| Rate vs 2025 baseline | +5.0 % | −0.1 % | −10.1 % |
| Rate gap vs BAU | — | −4.9 % | −14.4 % |
| Cumulative capex 2025–2040 | $17.6 B | $14.6 B | $9.2 B |
| Capex deferred vs BAU | — | $3.0 B | $8.5 B |
| Household savings (10,500 kWh/yr) | — | $147/yr | $410/yr |
| AI-managed homes | — | ~1.2 M | ~3.8 M |

Sensitivity to the $695/kW-year infrastructure-cost coefficient (from thesis Appendix A, Table A.1): the BAU-vs-default-opt-in rate gap stays in a narrow 14.1–14.4 % band across the full $500–$900/kW-yr published range, because R2 lifts adoption more strongly when infrastructure-cost-driven rate pressure is greater. The sign and rough magnitude of the result are robust to the full published range of the parameter.

---

## Data sources

- **ISO New England 2025 CELT Report** — summer/winter peaks, annual energy, electrification peak increment, 2026–2034. https://www.iso-ne.com/system-planning/system-plans-studies/celt
- **ISO New England May-2025 twenty-year extended forecast** — 2045 endpoints used for the quadratic extension. https://isonewswire.com/2025/05/19/iso-new-englands-electricity-forecast-extends-20-years-out
- **ISO New England 2025 Heat Pump Forecast** — 18 % winter-peak contribution by 2034–2035.
- **FERC 2023 & 2025 Assessment of Demand Response and Advanced Metering** — AMI / dynamic-pricing penetration (119.3 M AMI meters vs 15.6 M dynamic-pricing enrollments in 2022).
- **Fowlie, Wolfram, Baylis, Spurlock, Todd-Blick, Cappers (2021)** — default enrollment in time-based electricity pricing, *Review of Economic Studies* 88 (6): 2886–2934. The source of the three-to-one default-effect multiplier and the R2 calibration prior.
- **Hledik, Faruqui, Lee, Higham (2024)** — *Real Reliability: The Value of Virtual Power Plants*, Lawrence Berkeley National Laboratory and The Brattle Group.
- **MIT Energy Initiative (2016)** — *Utility of the Future*. Source for the 70–80 % fixed-cost share of the retail bill that motivates the capacity-based rate formula.
- **Davis (2024)** NBER 31344 and **Bushnell, Muehlegger, Rapson (2022)** NBER 29842 — rate elasticity of electrification (−0.4).
- **EIA 2024, 2025** — wholesale LMP backing the $0.08/kWh marginal energy cost.
- **Ofgem 2026** — smart TOU tariff adoption in Great Britain (835,000 customers; 2.8 % of market; +68 % YoY) used to benchmark opt-in plausibility.

Full reference list in thesis §References and Appendix A.

---

## Citation

```bibtex
@mastersthesis{tiraboschi2026aienergy,
  author       = {Tiraboschi, Lorenzo},
  title        = {AI-Enabled Energy Management: Using Agentic Systems to
                  Optimize Grid Utilization, Affordability, and Electrification},
  school       = {MIT Sloan School of Management},
  year         = {2026},
  type         = {Master of Science in Management Studies thesis},
  supervisor   = {Michaels, Harvey G.}
}
```

---

## License

MIT. See [LICENSE](LICENSE). Copyright © 2026 Lorenzo Tiraboschi.
