# THE FIRELINE — Validation & Test Results

- **Full Regression Suite:** `python -m pytest -q --tb=short` — **`616 passed, 1 warning`** in `145.13s` (recorded in [reports/REGRESSION_TEST_RESULTS.json](file:///c:/Users/D%20E%20L%20L/OneDrive/Desktop/ootyhacks/reports/REGRESSION_TEST_RESULTS.json)).
- **5-Seed Adaptive Strategy Robustness (`road_tortuosity_factor = 1.35`):**
  - `CONSTRAINED_MULTI_FRONT_WIND_SHIFT`: `BASELINE = 25.600 ± 6.919 ha (50.0 min)`, `OPTIMIZED = 13.800 ± 2.659 ha (26.8 min)`, **`ADAPTIVE = 11.000 ± 2.772 ha (20.8 min, paired delta -2.800 ha)`**.
  - `TRANSIT_HELI_FAILURE_SECONDARY`: `BASELINE = 33.600 ± 9.929 ha (50.0 min)`, `OPTIMIZED = 12.200 ± 5.761 ha (35.2 min)`, **`ADAPTIVE = 10.000 ± 3.099 ha (26.8 min, paired delta -2.200 ha)`**.
- **CAL01 BLACKOUT (`threshold = 0.25`):** Active F1 = `0.5915` (`IoU = 0.4200`), Cumulative F1 = `0.6818` (`IoU = 0.5172`), 30m New Spread F1 = `0.1951–0.4819`, 60m New Spread F1 = `0.3218–0.5439`.
- **Core AI (`core/ai_training.py`, 3-way split):** `random_forest_balanced` (`thr = 0.25`) `F1 = 0.3529`, `Recall = 0.6061`, `ROC-AUC = 0.8237`, `Brier = 0.08197`.
- **Real-World NASA FIRMS Clusters (`5` clusters, `257,800`-row archive):** `mean_abs_error_ha = 310.6`, `median_abs_error_ha = 88.0`, `mean_iou = 0.2878`.
