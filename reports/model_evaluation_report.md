# MarineGuard Model Evaluation & Provenance Report

> **Scope & Decision-Support Disclaimer:** MarineGuard is an analytical research and Maritime Rescue Coordination Centre (MRCC) decision-support prototype. All risk scores, anomaly flags, forecasts, and visual detections are advisory inputs for human operators and do **not** autonomously authorize enforcement, navigation changes, military action, or emergency dispatch.

---

## 1. Data Provenance & Audit Summary

Every dataset ingested by `MarineGuard_Complete_Project.ipynb` (154 cells: 76 code, 78 markdown) was audited for spatial domain, temporal validity, and label integrity before modeling:

| Dataset | Scope / Provenance | Verified Metrics & Audit Decision |
|---|---|---|
| `pirate_attacks.csv` | Historical piracy incidents (`1993-01-02` to `2020-12-29`) | **7,511** rows across **103** nearest coastal states; **1,148 / 7,511 (15.3%)** contain valid recorded UTC timestamps (`6,363` untimed rows excluded from hourly diurnal curve); **59.2%** of timed attacks occur during `21:00-06:00 UTC`; **78.5%** occur within `50 km` of shore; DBSCAN yields **41** spatial clusters and **1,353 (18.0%)** noise points. |
| `country_indicators.csv` & `country_codes.csv` | Annual national governance & socio-economic indicators | **97** coastal nations matched; causal prior-year `(t-1)` lookup achieves **94.63%** coverage across the **7,511** piracy records. |
| `processed_AIS_dataset.csv` | Real AIS kinematics (North American coastal waters) | `LAT [2.54, 49.58]`, `LON [-160.60, -64.04]`; **50,000** sampled rows across **8,493** MMSIs (`50,000 / 50,000` valid `dayfirst=True` timestamps, median step interval **60.0s**); **351 (4.42%)** moving observations show `>25 deg` heading/COG mismatch; **0.0%** overlap with Indian EEZ boundaries. |
| `ais_50000.csv` | **Synthetic** Indian Maritime Region (IMR) vessel traffic | `Lat [-10.00, 24.48]`, `Lon [68.27, 94.00]`; **57.2%** fall inside Indian EEZ polygons (`Lakshadweep EEZ`, `Andaman & Nicobar EEZ`, `India EEZ` sorted smallest-first); nearest historical attack min **0.4 km** (median **186.5 km**); nearest port min **1.1 km** (median **506.5 km**). |
| `fishing-hours-global-2026-07-24.csv` & `gfw_daily/` / `gfw_monthly/` | Global Fishing Watch registry & gridded activity | **109,643** vessel profiles (**196** flags, **28,258,078** total fishing hours); **1,000** Indian Ocean 2024 monthly grid cells extracted; out-of-core DuckDB audit of `gfw_daily` 2024 slice verified **63,690** rows, **2,551** MMSIs, and **93,544.0** fishing hours. |
| `weather_50000.csv` & `ocean_50000.csv` | **Synthetic** meteorological and oceanographic grids | 10k-sample BallTree audit (`<=25 km`): Weather achieves **99.45%** spatial coverage (median **4.35 km**) vs **1.63%** strict spatio-temporal overlap (`<=7d`); Ocean achieves **99.46%** spatial coverage vs **1.73%** spatio-temporal overlap (`<=7d`). |
| `ml_dataset_50000.csv` | Legacy synthetic ML benchmark (**REJECTED for training**) | Audited and excluded: max feature-target correlation `|r| = 0.0079`, mean `Risk_Score` invariant across labels (`High Risk: 50.96`, `Normal: 50.93`, `Suspicious: 50.86`), and physically invalid negative distance (`min(Distance_To_Crime_Zone_km) = -7.47`). |
| `satellite_images/` & `satellite_labels/` | **Synthetic** `256x256` maritime RGB tiles | **500** synthetic tiles split `350 Train / 75 Val / 75 Test` (`209` held-out ground-truth vessels in Test). |

---

## 2. Tabular Machine Learning & Anomaly Detection

### 2.1 Causal Spatio-Temporal Risk Panel (`XGBoost` Regressor)
Instead of `ml_dataset_50000.csv`, a causal 1-degree grid panel (`spatiotemporal_crime_panel`: **8,200** rows = **1,025** strictly pre-2013 active cells x **8** years `2013-2020`) was constructed with **16** strictly causal predictors (`panel_regression_features`: lagged GFW effort, spatial coordinates, shore/port distances, causal incident lags `lag_1y`/`lag_2y`/`roll_3y`/`roll_5y`, and prior-year governance).

- **Split:** Train `5,125` (`2013-2017`) | Validation `1,025` (`2018`) | Held-Out Test `2,050` (`2019-2020`)
- **Hyperparameters & CV:** `max_depth=3, reg_lambda=1.0`, `TimeSeriesSplit(4)` CV RMSE **1.1238 +/- 0.4204**, Val RMSE **0.9851**

| Model | Test RMSE | Test MAE | Test R^2 |
|---|---:|---:|---:|
| Dummy Mean Baseline | 0.9795 | — | -0.0033 |
| Prior-Year Persistence | 0.8349 | — | 0.2711 |
| **XGBoost Regressor (16 features)** | **0.6415** | **0.1497** | **0.5697** |

### 2.2 Piracy Incident Severity (`LightGBM` Classifier + Platt Calibration)
Target `is_severe_boarding` (`Boarded`/`Hijacked` vs `Attempted`/`Fired`) across **7,371** chronologically split incidents (`17` features in `piracy_classification_features`, including missingness-aware cyclic UTC time encodings `hour_missing`, `hour_sin`, `hour_cos`, `is_night_known`, historical crime density, vessel state, and `t-1` governance):

- **Split:** Train `<=2013` (`n=5,972`, positive rate `0.695`) | Val `2014-2016` (`n=675`, positive rate `0.850`) | Test `2017-2020` (`n=724`, positive rate `0.796`)
- **Non-Parametric Driver Check:** Kruskal-Wallis shore-distance test across `Attempted` / `Boarded` / `Hijacked`: `H = 1380.81, p = 1.45e-300`

| Model | ROC-AUC | PR-AUC | Accuracy | Macro-F1 | Minor Class Recall (`Attempted/Fired`) | Major Class Recall (`Boarded/Hijacked`) |
|---|---:|---:|---:|---:|---:|---:|
| Dummy Majority Baseline | 0.5000 | — | 0.7956 | 0.4431 | 0.0000 | 1.0000 |
| **LightGBM Balanced** | **0.6635** *(Val: 0.7422)* | **0.8628** | **0.7914** | **0.5093** | **0.0811** | **0.9740** *(Precision: 0.8049)* |

- **Probability Calibration (Out-of-Sample Platt Scaling, Val `2014-2016` -> Test `2017-2020`):** Uncalibrated Balanced Test Brier Score **0.1547** -> Platt-Calibrated Test Brier Score **0.1534** (Mean predicted probability `0.857` vs observed positive rate `0.796`).
- **Heuristic `calculate_context_risk` Sensitivity:** Weight variation across `[Default=63.57 (Suspicious), Crime-Heavy=68.46 (High Risk), Kinematic-Heavy=62.09 (Suspicious)]` remains bounded within ~6.4 points.

### 2.3 Kinematic AIS Anomaly Detection (`Isolation Forest`)
Trained strictly on moving real AIS observations (`SOG > 2.0`) with **MMSI-disjoint** splitting (`Train = 5,567`, `Test = 2,379`):

- Flagged **114 / 2,379 (4.79%)** anomalous moving track points (for example, `MMSI 212259000` reporting `SOG = 102.3` knots alongside a `139 deg` heading/COG mismatch).

---

## 3. Deep Learning & Computer Vision

### 3.1 MMSI-Disjoint Trajectory Autoencoder (`LSTM`)
Constructed from `300,000` real AIS rows grouped per `MMSI`, enforced `<= 15 min` consecutive gap, segmented across **34** corrupted GPS jumps (`|dlat| > 0.25` or `|dlon| > 0.25`), standardized strictly on Train statistics (`5` features: `d_lat, d_lon, SOG, sin_cog, cos_cog`), sequence length `20`:

- **MMSI-Disjoint Split:** `2,403` Train / `515` Validation / `516` Test sequences
- **Reconstruction Performance:** Final Train MSE **0.2433** | Final Val Mean MSE **0.5130** *(Median Val MSE **0.0914**)*
- **Threshold Calibration (`95th` Val percentile):** `tau_95 = 0.9304`
- **Held-Out Test Detection Rate:** Flagged **20 / 516 (3.9%)** anomalous sequences across test vessels including MMSIs `255805987, 316005623, 316042119, 338754000, 351954000`.

### 3.2 Synthetic Satellite Vessel Detector (`LeanYOLO32` PyTorch)
Actual `32x32` spatial grid object detector trained end-to-end with Focal + SmoothL1 losses and NMS on the **500** synthetic tiles (`350 Train / 75 Val / 75 Test`, `209` held-out ground-truth targets, Val-tuned confidence threshold **0.45**, Mean Matched IoU **0.509**):

| Evaluation Threshold | TP | FP | FN | Precision | Recall | F1 Score | AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| `IoU >= 0.30` | 162 | 51 | 47 | **0.7606** | **0.7751** | **0.7678** | **0.7200** |
| `IoU >= 0.50` | 74 | 139 | 135 | **0.3474** | **0.3541** | **0.3507** | **0.1788** |

---

## 4. Forecasting & 5-Tier Panel Ablation

### 4.1 Real Temporal & Spatial Threat Forecasting
- **Monthly Autoregressive Ridge Forecast (Held-Out `2017-2020`, `48` months):**
  - **Ridge AR:** `MAE = 3.76`, `RMSE = 5.03`
  - **Persistence (`lag_1`):** `MAE = 4.23`, `RMSE = 5.89`
  - **Seasonal Naive (`lag_12`):** `MAE = 5.29`, `RMSE = 6.90`
- **Indian Ocean Held-Out Spatial Hotspot Forecast (`2019-2020`, `174` cells):** `RMSE = 0.3929`, **Top-10 Forecasted Cell Hit Rate = 50.0%**.

### 4.2 Feature-Group Ablation on Causal Panel (Held-Out `2019-2020`, `n = 2,050`)

| Model Tier | Feature Count | Test RMSE | Test MAE | Test R^2 | Top-20 Hotspot Hit Rate |
|---|---:|---:|---:|---:|---:|
| `Model A` (`GFW Effort Only`) | 4 | 0.9817 | 0.3350 | -0.0077 | 20.0% |
| `Model B` (`+ Spatial Coords`) | 6 | 0.8970 | 0.3276 | 0.1586 | 30.0% |
| `Model C` (`+ Ports & Shore`) | 8 | 0.9300 | 0.3230 | 0.0956 | 35.0% |
| `Model D` (`+ Causal Crime Lags`) | 12 | **0.6324** | 0.1512 | **0.5817** | **80.0%** |
| `Model E` (`Full Multimodal + Gov`) | 16 | 0.6415 | **0.1497** | 0.5697 | **80.0%** |

> **Empirical Finding:** Historical local recurrence (`Model D`: causal `lag_1y`, `lag_2y`, `roll_3y`, `roll_5y`) drives the primary jump in predictive accuracy (`R^2: 0.0956 -> 0.5817`, `Top-20 Hit Rate: 35.0% -> 80.0%`). Adding annual prior-year country governance (`Model E`) slightly improves `MAE` (`0.1512 -> 0.1497`) and preserves `80.0%` Top-20 Hit Rate while introducing mild `RMSE`/`R^2` variance (`0.5817 -> 0.5697`).
