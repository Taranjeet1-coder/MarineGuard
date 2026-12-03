<div align="center">

# 🛡️ MarineGuard Intelligence
### AI-Powered Multimodal Maritime Situational Awareness, Anomaly Detection & Crime Risk Assessment System

![MarineGuard Hero Ocean](assets/hero_ocean.jpg)

[![Python](https://img.shields.io/badge/Python-3.10%2B-0284c7?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Command%20Center-ff4b4b?style=for-the-badge&logo=streamlit&logoColor=white)](app.py)
[![DuckDB](https://img.shields.io/badge/DuckDB-Lakehouse-fff000?style=for-the-badge&logo=duckdb&logoColor=black)](database/marineguard.duckdb)
[![PyTorch](https://img.shields.io/badge/PyTorch-LSTM%20%26%20YOLO-ee4c2c?style=for-the-badge&logo=pytorch&logoColor=white)](models/)
[![XGBoost](https://img.shields.io/badge/XGBoost%20%7C%20LightGBM-Risk%20AI-10b981?style=for-the-badge)](models/)

</div>

> **Research & Decision-Support Scope:** MarineGuard is an analytical research and Maritime Rescue Coordination Centre (MRCC) decision-support prototype covering the **Indian Maritime Region** (Arabian Sea, Bay of Bengal, Indian Ocean, Lakshadweep, Andaman & Nicobar Islands, and connected shipping corridors) alongside global piracy archives (`1993–2020`) and North American real AIS telemetry streams. Outputs are strictly advisory and do **not** autonomously authorize enforcement, navigation changes, military action, or emergency dispatch.

---

## 🌐 Unified Web Command Center (`app.py`)

MarineGuard ships as a standalone, single-file Streamlit web platform (`app.py`) with a **Live Theme Switcher** (`Cyber Ocean Dark`, `Arctic Light SaaS`, `Tactical Emerald Radar`), **zero-API-key World & Satellite Maps**, and **5 consolidated operational modules**:

| Module | Capabilities & Interactive Tools |
|---|---|
| **🌊 1. Command Center & Map** | Executive KPIs, 28-year Piracy Trends (Malacca `2003` & Somalia `2010` surges), **Real World & Satellite Tactical Map** (Indian EEZ polygons, 16 Major Ports, Crime Heatmap, Top High-Crime Hotspot Rings with Crime-Type Breakdown, AIS Vessels), and Triaged Alert Center. |
| **🚢 2. Vessel & AIS Kinematics** | Search vessels by Name or MMSI, live **Isolation Forest + Physical Drift** anomaly diagnostics, **LSTM Autoencoder** ($\tau_{95} = 0.9304$) tracking, Vessel Track Map with nearby crime hotspots, SOG/Heading-COG angular discrepancy charts, and US vs. IMR spatial domain audit. |
| **🏴‍☠️ 3. Crime, Piracy & GFW** | Diurnal UTC Attack Cycle (`59.2%` night attacks `21:00–06:00 UTC`), Shoreline Proximity (`78.5%` within `50 km`), Attack Outcome distributions, Global Fishing Watch (`109,643` vessels), Governance vs. Incidents, 16 Indian Ports cargo comparison, and **LightGBM Threat Severity Sandbox**. |
| **🎯 4. AI Risk, CV & MetOcean** | **XGBoost 1° Grid Risk Simulator**, Feature Importance Gain, 5-Tier Ablation Study, Held-Out `2019–2020` Indian Ocean Hotspot Forecast, Multimodal Correlation Heatmap, Causal Audit (`ml_dataset_50000.csv` rejection), **Satellite Optical Tile Inspector** (500 tiles + bounding boxes), and **MetOcean Weather Severity** telemetry. |
| **🤖 5. Copilot, SQL & Exports** | Grounded **AI Maritime Copilot**, Read-Only **DuckDB SQL Console**, **13-CSV Dataset Previewer**, Model Audit Report download, and CSV exports. |

<div align="center">

| Fleet & AIS Surveillance | MetOcean & Sea-State Telemetry |
| :---: | :---: |
| ![Fleet Surveillance](assets/vessel_ocean.jpg) | ![MetOcean Waves](assets/metocean_waves.jpg) |

</div>

---

## 🏗️ System Architecture

```text
+------------------------------------------------------------------------------+
|                       RAW & STREAMING DATA SOURCES                           |
|  * Real AIS Telemetry (US coastal LAT/LON) & Synthetic IMR AIS (50K)        |
|  * Global Piracy Incidents (7,511 events, 1993-2020) & Country Indicators    |
|  * Global Fishing Watch (109,643 vessels + 4,380 daily / 156 monthly CSVs)   |
|  * Synthetic Weather (50K), Ocean (50K), Ports (16), EEZ GeoJSON (3)        |
|  * Synthetic Overhead Satellite Tiles (500 RGB images + YOLO boxes)          |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                  CAUSAL FEATURE ENGINE, PARQUET & LAKEHOUSE                  |
|  * Provenance audit & rejection of corrupted ml_dataset_50000.csv targets    |
|  * Strictly causal t-1 joins (BallTree past crime, governance, GFW effort)   |
|  * Lock-free Apache Parquet analytical tables (data/parquet/*.parquet)       |
|  * Embedded DuckDB lakehouse (database/marineguard.duckdb, 7 tables)         |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|                  AUDITED ML, DEEP LEARNING & CV SUITE                        |
|  * XGBoost Regressor on Causal 1-deg Grid Panel (R2=0.5697, RMSE=0.6415)     |
|  * LightGBM Severity Classifier + Out-of-Sample Platt Calibration            |
|  * Isolation Forest on Moving Real AIS (SOG > 2.0, MMSI-disjoint)            |
|  * MMSI-Disjoint PyTorch LSTM Trajectory Autoencoder (tau_95 = 0.9304)       |
|  * PyTorch LeanYOLO32 Grid Detector (IoU>=0.30 AP=0.7200; IoU>=0.50 AP=0.1788)|
|  * Autoregressive Ridge Temporal & Spatial Forecasting + 5-Tier Ablation     |
+--------------------------------------+---------------------------------------+
                                       |
                                       v
+------------------------------------------------------------------------------+
|               UNIFIED STREAMLIT COMMAND CENTER (app.py)                      |
|  * 5 Consolidated Navigation Views  |  Real World & Satellite Maps           |
|  * High-Crime Hotspot Breakdown     |  Interactive ML Simulators & Copilot   |
+------------------------------------------------------------------------------+
```

---

## 📁 Repository Structure

```text
MarineGuard/
├── app.py                               # Single-file Streamlit Command Center (5 modules, live themes)
├── MarineGuard_Complete_Project.ipynb   # Master research notebook (26 sections, 154 cells, 0 errors)
├── marineguard_pipeline.py              # Core causal feature & lakehouse pipeline
├── present_project.py                   # Interactive CLI & end-to-end verification demo
├── generate_all_data.py                 # Synthetic benchmark generator script
├── requirements.txt                     # Python dependencies
├── README.md                            # Project documentation
│
├── .streamlit/
│   └── config.toml                      # Streamlit dark theme & server configuration
│
├── assets/                              # Local ocean & vessel visuals for web UI & docs
│   ├── hero_ocean.jpg
│   ├── vessel_ocean.jpg
│   └── metocean_waves.jpg
│
├── database/
│   └── marineguard.duckdb               # Embedded DuckDB lakehouse (7 analytical tables)
│
├── data/
│   ├── raw/                             # Piracy, AIS (real + IMR), GFW, Weather, Ocean, Ports, EEZ, Satellite
│   └── parquet/                         # Lock-free Parquet tables:
│       ├── piracy_incidents.parquet
│       ├── country_indicators.parquet
│       ├── fishing_registry.parquet
│       ├── ports.parquet
│       ├── spatiotemporal_crime_panel.parquet
│       └── ais_imr_spatial_joined.parquet
│
├── models/
│   ├── xgboost_risk_regressor.json      # Causal 1° grid incident regressor (16 features)
│   ├── lightgbm_threat_classifier.txt   # Piracy severity classifier (17 features)
│   ├── isolation_forest_ais.pkl         # Kinematic anomaly detector (SOG > 2.0, MMSI-disjoint)
│   ├── trajectory_lstm_autoencoder.pth  # PyTorch LSTM autoencoder (seq_len=20, 5 features)
│   ├── satellite_yolo_grid_detector.pth # Trained LeanYOLO32 32x32 vessel detector
│   └── feature_registry.json            # Canonical feature lists and inference config
│
└── reports/
    ├── model_evaluation_report.md       # Audited dataset & model metrics report
    ├── marineguard_geospatial_map.html  # Standalone Folium geospatial map
    ├── MarineGuard_Complete_Project.html# Pre-executed HTML export of master notebook
    ├── dataset_inventory_report.csv     # Census of workspace CSV assets
    ├── data_quality_report.csv          # Schema, coordinate, and null audit summary
    ├── notebook_validation_tests.csv    # Automated assertion summary
    └── run_metadata.json                # Pipeline execution metadata
```

---

## 📊 Key Verified Modeling & Analytics Results

Full provenance notes, confusion/calibration checks, and baselines are documented in [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md).

| Component | Audit / Dataset Scope | Verified Result |
|---|---|---|
| **Piracy Time & Clustering** | `7,511` attacks (`1993–2020`) | `1,148 / 7,511 (15.3%)` valid UTC times (`6,363` untimed excluded from diurnal curve); `59.2%` of timed events occur `21:00–06:00 UTC`; `78.5%` within `50 km` of shore; DBSCAN `41` clusters; `94.63%` causal `t-1` governance join coverage. |
| **Top Crime Hotspots** | 1° Spatial Grid (`piracy_incidents`) | Top hotspots: **BGD (`22°N, 92°E` — 395 attacks)**, **IDN/Malacca (`1°N, 104°E` — 361)**, **NGA (`6°N, 3°E` — 256)**, **IND/Kutch (`23°N, 70°E` — 77)**. Dominant crime across hotspots: **Boarded (`63.7%`)**, followed by **Attempted (`26.6%`)** & **Hijacked (`6.8%`)**. |
| **AIS & EEZ Spatial Audit** | `processed_AIS_dataset.csv` vs `ais_50000.csv` | Real US AIS (`LAT [2.54, 49.58], LON [-160.60, -64.04]`) has `0.0%` India EEZ overlap; synthetic IMR AIS has `57.2%` EEZ overlap across `Lakshadweep EEZ`, `Andaman & Nicobar EEZ`, and `India EEZ`. |
| **XGBoost Panel Risk** | `spatiotemporal_crime_panel` (`8,200` rows, `2013–2020`) | Held-out `2019–2020` Test: `RMSE = 0.6415`, `MAE = 0.1497`, `R² = 0.5697` vs Persistence (`RMSE = 0.8349`, `R² = 0.2711`) and Dummy Mean (`RMSE = 0.9795`, `R² = -0.0033`). |
| **LightGBM + Calibration** | `is_severe_boarding` (`7,371` attacks, chrono split) | Held-out `2017–2020` Test: `ROC-AUC = 0.6635` (Val `0.7422`), `PR-AUC = 0.8628`, `Accuracy = 0.7914`, `Macro-F1 = 0.5093`; Platt scaling reduces Test Brier `0.1547 -> 0.1534`. |
| **Isolation Forest (AIS)** | Moving real AIS (`SOG > 2.0`), MMSI-disjoint | Flags `114 / 2,379 (4.79%)` test observations (e.g. `SOG = 102.3` kn with `139°` COG/Heading mismatch). |
| **PyTorch LSTM Autoencoder** | MMSI-disjoint trajectories (`seq_len = 20`, gap `<= 15m`) | Final Train MSE `0.2433`, Final Val Mean MSE `0.5130` (Median `0.0914`), `tau_95 = 0.9304`; flags `20 / 516 (3.9%)` test sequences. |
| **PyTorch LeanYOLO32 (CV)** | Synthetic `256x256` tiles (`350 / 75 / 75`, `209` test ships) | Val conf `0.45`, Mean Matched IoU `0.509`: at `IoU >= 0.30` (`P=0.7606, R=0.7751, F1=0.7678, AP=0.7200`); at `IoU >= 0.50` (`P=0.3474, R=0.3541, F1=0.3507, AP=0.1788`). |
| **Temporal & Spatial Forecast** | Monthly Ridge AR (`2017–2020`) & Indian Ocean (`2019–2020`) | Monthly Ridge AR `MAE = 3.76, RMSE = 5.03` (beating `lag_1` `5.89` & `lag_12` `6.90`); Indian Ocean spatial hotspot Top-10 Hit Rate `50.0%` (`RMSE = 0.3929`). |
| **5-Tier Ablation (`2019–2020`)** | Panel features `A -> E` | GFW Effort Only (`R² = -0.0077`, Top-20 `20.0%`) -> Causal Crime Lags (`Model D`: `R² = 0.5817`, Top-20 `80.0%`) -> + Governance (`Model E`: `MAE = 0.1497`, `R² = 0.5697`, Top-20 `80.0%`). |

---

## 🚀 Quickstart & Run Commands

### 1. Launch the Web Command Center
```powershell
cd d:\semester5\MarineGuard
D:\Python310\python.exe -m streamlit run app.py --server.port 8501
```
Then open **`http://localhost:8501`** in your browser.

### 2. Open the Master Research Notebook
```bash
jupyter notebook MarineGuard_Complete_Project.ipynb
```
All **76** executable code cells (across **154** total cells and **26** narrative sections) are pre-executed with **0** errors.

### 3. Run the CLI Verification Demo
```bash
python present_project.py --all
```
Runs live DuckDB lakehouse queries, evaluates the 16-feature XGBoost spatial risk regressor and PyTorch LSTM threshold (`tau_95 = 0.9304`), and opens [`reports/marineguard_geospatial_map.html`](reports/marineguard_geospatial_map.html).

### 4. Query DuckDB Directly
```python
import duckdb

con = duckdb.connect("database/marineguard.duckdb", read_only=True)
print(con.execute("""
    SELECT nearest_country, COUNT(*) AS incidents, ROUND(AVG(shore_distance), 1) AS avg_shore_km
    FROM piracy_incidents
    GROUP BY nearest_country
    ORDER BY incidents DESC
    LIMIT 5
""").df())
con.close()
```
