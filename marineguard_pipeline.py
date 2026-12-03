"""
MarineGuard Unified Data Pipeline
=================================
Central access interface for all MarineGuard datasets:
- Real-world Datasets:
    1. Real Historical Piracy Attacks & Country Governance Indicators
    2. Real Global AIS Vessel Kinematics & Waypoints (1,000,000+ records)
    3. Global Fishing Watch Vessel Effort & Gear Types (109,000+ vessels)
    4. GFW High-Resolution Spatio-Temporal Gridded Effort (4,300+ daily & 150+ monthly files)
- Synthetic Datasets:
    5. 50,000 ML-Ready Records (Risk Score Regression + Threat Classification)
    6. 50,000 AIS Trajectory Streams & Navigational Statuses
    7. 50,000 Weather & Oceanographic Records
    8. 500 Satellite Images & YOLO Bounding Box Annotations (Computer Vision)
    9. 1,000 Time-Series Sequences for Trajectory Prediction (LSTM/GRU)
    10. Indian & International Major Ports + EEZ Boundaries

Usage:
    from marineguard_pipeline import MarineGuardPipeline
    pipeline = MarineGuardPipeline()
    piracy_df = pipeline.load_piracy_data()
    ais_df = pipeline.load_ais_trajectories(sample_size=10000)
    ml_train, ml_test = pipeline.get_ml_risk_dataset()
"""

import os
import json
import glob
import pandas as pd
import numpy as np
from datetime import datetime

class MarineGuardPipeline:
    def __init__(self, data_dir="data/raw"):
        self.data_dir = os.path.abspath(data_dir)
        self.ais_dir = os.path.join(self.data_dir, "ais")
        self.piracy_dir = os.path.join(self.data_dir, "piracy")
        self.fishing_dir = os.path.join(self.data_dir, "fishing")
        self.gfw_daily_dir = os.path.join(self.data_dir, "gfw_daily")
        self.gfw_monthly_dir = os.path.join(self.data_dir, "gfw_monthly")
        self.weather_dir = os.path.join(self.data_dir, "weather")
        self.ocean_dir = os.path.join(self.data_dir, "ocean")
        self.ml_ready_dir = os.path.join(self.data_dir, "ml_ready")
        self.satellite_img_dir = os.path.join(self.data_dir, "satellite_images")
        self.satellite_lbl_dir = os.path.join(self.data_dir, "satellite_labels")
        self.ports_dir = os.path.join(self.data_dir, "ports")
        self.eez_dir = os.path.join(self.data_dir, "eez")

    # ==========================================
    # 1. PIRACY & MARITIME CRIME DATA
    # ==========================================
    def load_piracy_data(self, merge_country_indicators=True):
        """
        Loads real historical pirate attacks (7,511 records) and optionally
        enriches with coastal country socio-economic indicators.
        """
        piracy_path = os.path.join(self.piracy_dir, "pirate_attacks.csv")
        if not os.path.exists(piracy_path):
            raise FileNotFoundError(f"Piracy dataset not found at {piracy_path}")
        
        df_piracy = pd.read_csv(piracy_path)
        
        if merge_country_indicators:
            indicators_path = os.path.join(self.piracy_dir, "country_indicators.csv")
            codes_path = os.path.join(self.piracy_dir, "country_codes.csv")
            
            if os.path.exists(indicators_path) and os.path.exists(codes_path):
                df_ind = pd.read_csv(indicators_path)
                df_codes = pd.read_csv(codes_path)
                
                # Merge region info
                df_piracy = df_piracy.merge(
                    df_codes[['country', 'country_name', 'region']],
                    left_on='nearest_country',
                    right_on='country',
                    how='left'
                ).drop(columns=['country'], errors='ignore')
                
        return df_piracy

    # ==========================================
    # 2. AIS VESSEL TRAJECTORY DATA
    # ==========================================
    def load_ais_trajectories(self, use_real=True, sample_size=None):
        """
        Loads AIS trajectory dataset.
        - use_real=True: Loads from the 1,048,575 real AIS records (processed_AIS_dataset.csv)
        - use_real=False: Loads from the 50,000 synthetic AIS stream (ais_50000.csv)
        """
        if use_real:
            file_path = os.path.join(self.ais_dir, "processed_AIS_dataset.csv")
        else:
            file_path = os.path.join(self.ais_dir, "ais_50000.csv")
            
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"AIS file not found at {file_path}")
            
        if sample_size:
            return pd.read_csv(file_path, nrows=sample_size)
        return pd.read_csv(file_path)

    # ==========================================
    # 3. GLOBAL FISHING WATCH (GFW) VESSEL DATA
    # ==========================================
    def load_fishing_vessels(self):
        """
        Loads Global Fishing Watch vessel profiles (109,643 vessels)
        with MMSI, flag, gear types, and total recorded fishing hours.
        """
        file_path = os.path.join(self.fishing_dir, "fishing-hours-global-2026-07-24.csv")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Fishing vessel file not found at {file_path}")
        return pd.read_csv(file_path)

    def load_gfw_daily_sample(self, num_days=5):
        """
        Loads a sample of high-resolution gridded daily fishing activity
        across multiple dates from the 4,380 daily files.
        """
        all_daily = glob.glob(os.path.join(self.gfw_daily_dir, "mmsi-daily-csvs-*.csv"))
        if not all_daily:
            return pd.DataFrame()
        
        selected = all_daily[:num_days]
        dfs = [pd.read_csv(f) for f in selected]
        return pd.concat(dfs, ignore_index=True)

    def load_gfw_monthly_fleet(self, year=None):
        """
        Loads monthly fleet activity (156 monthly files).
        Optionally filter by year (e.g. year=2024).
        """
        pattern = f"fleet-monthly-csvs-10-v3-{year}*.csv" if year else "fleet-monthly-csvs-10-v3-*.csv"
        matching_files = glob.glob(os.path.join(self.gfw_monthly_dir, pattern))
        if not matching_files:
            return pd.DataFrame()
        
        dfs = [pd.read_csv(f) for f in matching_files]
        return pd.concat(dfs, ignore_index=True)

    # ==========================================
    # 4. WEATHER & OCEANOGRAPHIC DATA
    # ==========================================
    def load_weather_data(self, sample_size=None):
        """Loads 50,000 synthetic maritime weather records."""
        path = os.path.join(self.weather_dir, "weather_50000.csv")
        return pd.read_csv(path, nrows=sample_size) if os.path.exists(path) else pd.DataFrame()

    def load_ocean_data(self, sample_size=None):
        """Loads 50,000 synthetic oceanographic wave, current & SST records."""
        path = os.path.join(self.ocean_dir, "ocean_50000.csv")
        return pd.read_csv(path, nrows=sample_size) if os.path.exists(path) else pd.DataFrame()

    # ==========================================
    # 5. ML-READY DATASET (Regression + Classification)
    # ==========================================
    def get_ml_dataset(self):
        """
        Returns ML-ready dataset with features, Risk_Score (regression target),
        and Risk_Level (classification target).
        """
        path = os.path.join(self.ml_ready_dir, "ml_dataset_50000.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"ML dataset not found at {path}")
        return pd.read_csv(path)

    # ==========================================
    # 6. COMPUTER VISION (Satellite Images + Labels)
    # ==========================================
    def get_satellite_dataset_manifest(self):
        """
        Returns a list of image paths and parsed bounding-box annotations
        for training Object Detection models (YOLO / Faster R-CNN).
        """
        label_files = glob.glob(os.path.join(self.satellite_lbl_dir, "satellite_*.json"))
        manifest = []
        for lf in label_files:
            with open(lf, "r") as f:
                data = json.load(f)
                img_name = os.path.basename(data.get("image_path", ""))
                full_img_path = os.path.join(self.satellite_img_dir, img_name)
                manifest.append({
                    "image_id": data.get("image_id"),
                    "image_path": full_img_path,
                    "num_vessels": data.get("num_vessels", 0),
                    "vessels": data.get("vessels", [])
                })
        return manifest

    # ==========================================
    # 7. TIME-SERIES TRAJECTORY DATA (LSTM/GRU)
    # ==========================================
    def load_time_series_sequences(self):
        """
        Loads 1,000 vessel trajectory sequences (length=50 steps each)
        ready for LSTM/GRU model training.
        """
        path = os.path.join(self.ais_dir, "time_series_50000.csv")
        return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

    # ==========================================
    # 8. PORTS & EEZ BOUNDARIES
    # ==========================================
    def load_ports(self):
        """Loads Indian and International major ports coordinates."""
        path = os.path.join(self.ports_dir, "ports.csv")
        return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()

    def load_eez_boundaries(self):
        """Loads EEZ polygon GeoJSON for maritime boundary checks."""
        path = os.path.join(self.eez_dir, "eez.geojson")
        if os.path.exists(path):
            with open(path, "r") as f:
                return json.load(f)
        return {}

    # ==========================================
    # 9. REAL-TIME VESSEL THREAT ASSESSOR HELPER
    # ==========================================
    def assess_vessel_threat(self, lat, lon, speed_knots, vessel_type="Cargo"):
        """
        Calculates dynamic threat metrics for a live vessel:
        1. Distance to nearest historical pirate attack hotspot.
        2. Speed deviation risk.
        3. Dynamic Risk Score (0-100).
        """
        df_piracy = self.load_piracy_data(merge_country_indicators=False)
        valid_attacks = df_piracy.dropna(subset=['latitude', 'longitude'])
        
        # Calculate Haversine distance to nearest attack
        lat_rad = np.radians(lat)
        lon_rad = np.radians(lon)
        att_lats = np.radians(valid_attacks['latitude'].values)
        att_lons = np.radians(valid_attacks['longitude'].values)
        
        dlat = att_lats - lat_rad
        dlon = att_lons - lon_rad
        
        a = np.sin(dlat / 2.0)**2 + np.cos(lat_rad) * np.cos(att_lats) * np.sin(dlon / 2.0)**2
        c = 2 * np.arcsin(np.sqrt(a))
        distances_km = 6371.0 * c
        
        nearest_idx = np.argmin(distances_km)
        min_distance = distances_km[nearest_idx]
        nearest_attack = valid_attacks.iloc[nearest_idx]
        
        # Proximity score (closer to attack = higher threat)
        proximity_threat = max(0, 100 - (min_distance / 5.0)) # >500km gives 0
        
        # Speed risk (very slow or stopped in open sea is high risk)
        speed_threat = 40.0 if speed_knots < 3.0 else (20.0 if speed_knots < 8.0 else 5.0)
        
        # Combined dynamic score
        overall_score = np.clip(0.7 * proximity_threat + 0.3 * speed_threat, 0, 100)
        
        if overall_score >= 65:
            risk_level = "High Risk"
        elif overall_score >= 35:
            risk_level = "Suspicious"
        else:
            risk_level = "Normal"
            
        return {
            "query_coordinates": (lat, lon),
            "vessel_type": vessel_type,
            "speed_knots": speed_knots,
            "nearest_attack_distance_km": round(float(min_distance), 2),
            "nearest_attack_type": str(nearest_attack.get("attack_type", "Unknown")),
            "nearest_country": str(nearest_attack.get("nearest_country", "Unknown")),
            "dynamic_risk_score": round(float(overall_score), 2),
            "risk_level": risk_level
        }

if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    
    print("Testing MarineGuard Unified Pipeline...")
    pipeline = MarineGuardPipeline()
    print("Pipeline initialized successfully!")
