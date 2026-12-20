# Multi-Store Inventory Transshipment Optimization (KLA–LS)

**English** | [Tiếng Việt](README.vi.md)

A hybrid metaheuristic optimization system for **multi-store lateral inventory transshipment under demand uncertainty**, combining **Kirchhoff's Law Algorithm (KLA)** with **Local Search (`KLA–LS`)**. Tested on real retail demand series from the **Kaggle M5 Forecasting – Accuracy** dataset (*10 stores across 3 states × 6 SKUs × 49 days*), the project benchmarks `KLA–LS` against `No Transfer`, `Greedy`, standalone `KLA`, and an exact **MILP** solver (`scipy.optimize.milp` / HiGHS), and ships with an interactive **Streamlit** dashboard.

---

## Problem Formulation & Scope

- **Network & Data (Real Sales):** `10` stores across `3` U.S. states (`CA_1..CA_4`, `TX_1..TX_3`, `WI_1..WI_3`) × `6` top-selling SKUs × `49` trailing days (`d_1865..d_1913`) = **`2,940` clean observations** (`0` missing, `0` negative, `117` zero-sale days retained).
- **Leakage-Free Split:** First `42` days (`d_1865..d_1906`) for EDA and 7-day demand forecasting (last-7-day mean, test `MAE = 25.98` vs. `lag 2w` seasonal naïve `MAE = 33.20`); final `7` days (`d_1907..d_1913`) strictly held out for out-of-sample evaluation.
- **Decision Space (NP-Hard Multi-SKU Coupling):** `540` integer shipment variables `x_ijk` (`10 × 9 × 6`) + `90` binary route-activation variables `y_ij` with Big-M linking constraints.
- **Objective Function:** Minimize total 7-day cost:
  $$F(X) = C_{\text{var}}(X) + \sum_{i \neq j} F_{ij}\, y_{ij} + p \cdot \text{Shortage} + h \cdot \text{Leftover}$$
- **Transparent Simulation Assumptions** *(since M5 records unit sales rather than inventory levels)*:
  - Initial inventory ratios: `CA_1/WI_1 = 50%`, `TX_1 = 55%`, `CA_4 = 80%`, `TX_3 = 115%`, `CA_2/WI_2 = 155%`, `CA_3/TX_2/WI_3 = 160%` of 7-day forecast.
  - Safety threshold: `100%` | Store capacity: `>= 200%` | Lead time: `0` (single-period pre-horizon transfer).
  - Variable transfer cost: `1.0–2.5 USD/unit` (intra-state), `3.6–5.55 USD/unit` (inter-state).
  - Fixed route opening cost `F_ij`: **`180 USD`** (intra-state), **`400 USD`** (inter-state).
  - Shortage penalty: `p = 10 USD/unit` | Leftover holding cost: `h = 0.5 USD/unit`.
  - Demand scenarios: `NORMAL` (`1.0x`), `FLASH_SALE` (`+30%`), `SURGE` (`+50%`).

---

## Experimental Results (`run_10`, 5 Seeds: `42–46`)

Evaluated strictly on the held-out 7-day test demand (`pop_size = 15`, `max_iter = 35`, `ls_every = 10`):

| Scenario | Method | Mean Total Cost (USD) | Std (USD) | Mean Routes | Mean Unmet Units | Fill Rate (%) | Mean Runtime (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **NORMAL** | No Transfer | 22,016.50 | — | 0.0 | 1,924.0 | 86.05% | 0.0000 |
| **NORMAL** | Greedy | 11,703.30 | — | 7.0 | 577.0 | 95.82% | 0.0002 |
| **NORMAL** | KLA | 11,950.67 | 1,294.88 | 6.6 | 451.6 | 96.73% | 0.2124 |
| **NORMAL** | **KLA–LS** | **11,129.70** | **0.00** | **5.0** | 557.0 | 95.96% | 0.2910 |
| **FLASH_SALE (+30%)** | No Transfer | 26,936.50 | — | 0.0 | 2,416.0 | 83.09% | 0.0000 |
| **FLASH_SALE (+30%)** | Greedy | 12,564.40 | — | 7.0 | 606.0 | 95.76% | 0.0002 |
| **FLASH_SALE (+30%)** | KLA | 12,422.67 | 602.09 | 6.6 | 466.5 | 96.73% | 0.2100 |
| **FLASH_SALE (+30%)** | **KLA–LS** | **12,302.00** | **0.00** | **6.0** | 598.0 | 95.81% | 0.3135 |
| **SURGE (+50%)** | No Transfer | 30,216.50 | — | 0.0 | 2,744.0 | 81.22% | 0.0000 |
| **SURGE (+50%)** | Greedy | 13,448.60 | — | 8.0 | 632.0 | 95.67% | 0.0003 |
| **SURGE (+50%)** | KLA | 13,302.90 | 1,076.67 | 7.4 | 449.4 | 96.92% | 0.2493 |
| **SURGE (+50%)** | **KLA–LS** | **13,186.20** | **0.00** | **7.0** | 624.0 | 95.73% | 0.4010 |

- **`KLA–LS`** cuts total cost by **49.4%–56.4%** vs. `No Transfer`, outperforms `Greedy` across all three scenarios using **1–2 fewer open routes**, and eliminates variance across all `5/5` random seeds (`Std = 0.00 USD`).
- Exact **MILP** optimality benchmarking (`src/verify_optimality_milp.py`) and parameter sensitivity analysis (`src/sensitivity_analysis.py`) are included for independent validation.

---

## Project Structure

```text
.
├── app/
│   └── app.py                          # Interactive Streamlit dashboard
├── data/
│   ├── raw/                            # Place Kaggle sales_train_validation.csv here (gitignored)
│   ├── m5_selected.csv                 # Filtered 10 × 6 × 49 M5 sales series
│   ├── demand_forecast.csv             # Leakage-free 7-day demand forecasts
│   ├── demand_actual_test.csv          # Held-out 7-day test actuals
│   ├── inventory_scenario.csv          # Simulated initial stock, safety targets & capacity
│   ├── transfer_cost.csv               # Simulated 10 × 10 transfer cost matrix
│   ├── scenarios.csv                   # Demand scenarios (NORMAL, FLASH_SALE, SURGE)
│   └── data_dictionary.md
├── results/
│   ├── summary.csv                     # Full benchmark table (all scenarios, methods & seeds)
│   ├── baseline_summary.csv            # No Transfer & Greedy baselines
│   ├── kla_summary.csv / kla_ls_summary.csv
│   ├── kla_convergence.csv
│   ├── sensitivity_*.csv / *.png       # Objective & hyperparameter sensitivity outputs
│   ├── eda_report.md / experiment_log.md
│   ├── logs/run_01.md .. run_10.md     # Archived experiment logs
│   ├── SummaryForDemo/                 # Synchronized CSVs powering the Streamlit app
│   └── *.png                           # EDA, cost, service & convergence charts
├── src/
│   ├── prepare_data.py                 # M5 extraction, EDA, forecasting & scenario generation
│   ├── simulator.py                    # 7-day simulator, feasibility checks & F(X) objective
│   ├── greedy.py                       # Greedy baseline heuristic
│   ├── kla.py                          # Continuous KLA core, encoding/repair & standalone solver
│   ├── local_search.py                 # 3-neighborhood Local Search & hybrid KLA–LS solver
│   ├── run_experiments.py              # Full benchmark runner & chart exporter
│   ├── verify_pipeline.py              # Unit tests (edge cases, Fill Rate, KLA Sphere 5D)
│   ├── verify_optimality_milp.py       # Exact MILP optimality verifier (HiGHS)
│   └── sensitivity_analysis.py         # Penalty & hyperparameter sensitivity analyzer
├── 0_menu_chay_du_an.bat .. 5_mo_app_streamlit.bat  # Windows quick-run scripts
├── requirements.txt
├── README.md                           # English README
└── README.vi.md                        # Vietnamese README
```

---

## Installation & Usage

Requires Python >= 3.10.

### 1. Install dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Download raw M5 data (only needed to regenerate `data/*.csv`)
1. Open https://www.kaggle.com/competitions/m5-forecasting-accuracy/data and accept the rules.
2. Download `sales_train_validation.csv` and place it at `data/raw/sales_train_validation.csv`.

*(Processed datasets are already included in `data/`, so steps 3–6 can run immediately without re-downloading.)*

### 3. Run unit tests
```powershell
python src/verify_pipeline.py
```

### 4. (Optional) Regenerate data, EDA & scenarios
```powershell
python src/prepare_data.py
```

### 5. Run full benchmarks, MILP check & sensitivity analysis
```powershell
python src/run_experiments.py
python src/verify_optimality_milp.py
python src/sensitivity_analysis.py
```

### 6. Launch the Streamlit web app
```powershell
python -m streamlit run app/app.py
```

On Windows, you can also double-click `0_menu_chay_du_an.bat` for an interactive command menu.

---

## References

1. Kaggle, *M5 Forecasting – Accuracy*, https://www.kaggle.com/competitions/m5-forecasting-accuracy/data
2. Ghasemi, M., Khodadadi, N., Trojovský, P., Li, L., Mansor, Z., Abualigah, L., Alharbi, A. H., & El-Kenawy, E.-S. M. (2025). *Kirchhoff’s law algorithm (KLA): a novel physics-inspired non-parametric metaheuristic algorithm for optimization problems*. Artificial Intelligence Review, 58, 325. https://doi.org/10.1007/s10462-025-11289-5
3. KLA MATLAB Reference (MathWorks File Exchange): https://www.mathworks.com/matlabcentral/fileexchange/181589-kirchhoff-s-law-algorithm-kla
