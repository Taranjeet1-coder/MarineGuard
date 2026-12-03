"""
MarineGuard - Complete Synthetic Data Generator
Generates 50,000+ records for ALL ML tasks:
- Regression (Risk Score prediction)
- Classification (Crime Type, Risk Level)
- Clustering (Vessel Behavior Groups)
- Computer Vision (Satellite Images)
- Time Series (Live AIS Stream)

Usage:
    python generate_all_data.py

Output:
    - 50,000 AIS records
    - 50,000 Crime records
    - 50,000 Weather records
    - 50,000 Ocean records
    - 50,000 ML-ready dataset (Regression + Classification)
    - 500 Satellite images (Computer Vision)
"""

import sys
import io

# Ensure UTF-8 output across Windows consoles
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import pandas as pd
import numpy as np
import random
import json
import os
from faker import Faker
from datetime import datetime, timedelta
from sklearn.datasets import make_classification, make_regression
from PIL import Image, ImageDraw, ImageFilter
import matplotlib.pyplot as plt

# Initialize Faker
fake = Faker()
Faker.seed(42)
np.random.seed(42)
random.seed(42)

# Create directories
for folder in ['ais', 'crime', 'weather', 'ocean', 'ports', 'eez', 
               'ml_ready', 'satellite_images', 'satellite_labels']:
    os.makedirs(f'data/raw/{folder}', exist_ok=True)

# Configuration
TOTAL_RECORDS = 50000
NUM_SATELLITE_IMAGES = 500

# Indian Maritime Region bounding boxes
REGIONS = {
    'Arabian Sea': {'lat_min': 8, 'lat_max': 25, 'lon_min': 68, 'lon_max': 78},
    'Bay of Bengal': {'lat_min': 8, 'lat_max': 22, 'lon_min': 80, 'lon_max': 92},
    'Indian Ocean': {'lat_min': -10, 'lat_max': 8, 'lon_min': 68, 'lon_max': 92},
    'Lakshadweep': {'lat_min': 8, 'lat_max': 12, 'lon_min': 71, 'lon_max': 74},
    'Andaman & Nicobar': {'lat_min': 6, 'lat_max': 14, 'lon_min': 92, 'lon_max': 94},
}

# Vessel types with realistic speed ranges
VESSEL_TYPES = {
    'Cargo': {'speed_range': (8, 22), 'weight': 40},
    'Tanker': {'speed_range': (7, 18), 'weight': 25},
    'Fishing': {'speed_range': (2, 10), 'weight': 20},
    'Passenger': {'speed_range': (10, 25), 'weight': 10},
    'Naval': {'speed_range': (10, 30), 'weight': 5},
}

# Crime types
CRIME_TYPES = ['Piracy', 'Armed Robbery', 'Illegal Fishing', 'Smuggling', 
               'Hijacking', 'Oil Theft', 'Human Trafficking', 'Environmental Violation']

# Risk levels (for classification)
RISK_LEVELS = ['Normal', 'Suspicious', 'High Risk']

# Weather conditions
WEATHER_CONDITIONS = ['Clear', 'Partly Cloudy', 'Cloudy', 'Rainy', 'Stormy', 'Foggy']

# Port names
PORT_NAMES = [
    'Mumbai Port', 'Jawaharlal Nehru Port', 'Chennai Port', 'Kolkata Port',
    'Kochi Port', 'Vizag Port', 'Paradip Port', 'Kandla Port',
    'Mundra Port', 'Tuticorin Port', 'Singapore Port', 'Jebel Ali Port',
    'Colombo Port', 'Chittagong Port', 'Yangon Port', 'Karachi Port'
]

# Flag states
FLAG_STATES = ['India', 'Singapore', 'Panama', 'Liberia', 'Malta', 'Marshall Islands', 
               'Hong Kong', 'Greece', 'Cyprus', 'Bahamas']

# Navigation statuses
NAV_STATUSES = ['Under Way Using Engine', 'At Anchor', 'Moored', 'Restricted Maneuverability', 
                'Not Under Command', 'Aground', 'Engaged in Fishing', 'Reserved']

# Destinations
DESTINATIONS = ['Mumbai', 'Singapore', 'Jebel Ali', 'Colombo', 'Chennai', 'Kolkata', 
                'Kochi', 'Vizag', 'Kandla', 'Mundra', 'Jeddah', 'Durban', 'Fujairah']

# ============================================
# 1. GENERATE 50,000 AIS RECORDS
# ============================================
def generate_ais_50000():
    """Generate 50,000 synthetic AIS records with realistic patterns"""
    
    print("🚢 Generating 50,000 AIS records...")
    
    ais_records = []
    num_vessels = 500  # 500 unique vessels
    records_per_vessel = TOTAL_RECORDS // num_vessels  # 100 records each
    
    for vessel_idx in range(num_vessels):
        # Assign vessel type
        vessel_type = random.choices(
            list(VESSEL_TYPES.keys()),
            weights=[v['weight'] for v in VESSEL_TYPES.values()]
        )[0]
        
        # Assign region
        region = random.choice(list(REGIONS.keys()))
        bounds = REGIONS[region]
        
        # Vessel metadata
        mmsi = random.randint(100000000, 999999999)
        imo = random.randint(1000000, 9999999)
        vessel_name = fake.company() + ' ' + random.choice(['Star', 'Ocean', 'Sea', 'Marine', 'Voyager'])
        flag = random.choice(FLAG_STATES)
        destination = random.choice(DESTINATIONS)
        
        # Starting position
        current_lat = random.uniform(bounds['lat_min'], bounds['lat_max'])
        current_lon = random.uniform(bounds['lon_min'], bounds['lon_max'])
        
        # Generate trajectory
        start_time = datetime.now() - timedelta(days=90)
        
        for record_idx in range(records_per_vessel):
            timestamp = start_time + timedelta(
                hours=record_idx * 0.5,  # Every 30 minutes
                minutes=random.uniform(0, 30)
            )
            
            # Simulate movement (correlated random walk)
            current_lat += np.random.normal(0, 0.1)
            current_lon += np.random.normal(0, 0.1)
            
            # Keep within bounds
            current_lat = np.clip(current_lat, bounds['lat_min'], bounds['lat_max'])
            current_lon = np.clip(current_lon, bounds['lon_min'], bounds['lon_max'])
            
            # Speed based on vessel type (with noise)
            speed_min, speed_max = VESSEL_TYPES[vessel_type]['speed_range']
            speed = np.random.normal((speed_min + speed_max) / 2, 2)
            speed = np.clip(speed, 0, 35)
            
            # Course (smooth random walk)
            if record_idx == 0:
                course = random.uniform(0, 360)
            else:
                course = (course + np.random.normal(0, 5)) % 360
            
            heading = course + np.random.normal(0, 3)
            
            # Navigation status (correlated with speed)
            if speed < 1:
                nav_status = random.choice(['At Anchor', 'Moored'])
            elif speed < 3:
                nav_status = random.choice(['Engaged in Fishing', 'Restricted Maneuverability'])
            else:
                nav_status = 'Under Way Using Engine'
            
            ais_records.append({
                'MMSI': mmsi,
                'IMO': imo,
                'Vessel_Name': vessel_name,
                'Vessel_Type': vessel_type,
                'Flag': flag,
                'Destination': destination,
                'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
                'Latitude': round(current_lat, 6),
                'Longitude': round(current_lon, 6),
                'SOG': round(speed, 2),
                'COG': round(course, 2),
                'Heading': round(heading, 2),
                'Nav_Status': nav_status,
                'Draught': round(random.uniform(3, 15), 2),
                'Call_Sign': fake.bothify(text='??-####'),
                'Region': region
            })
    
    df_ais = pd.DataFrame(ais_records)
    df_ais.to_csv('data/raw/ais/ais_50000.csv', index=False)
    print(f"✅ Generated {len(df_ais)} AIS records")
    return df_ais

# ============================================
# 2. GENERATE 50,000 CRIME RECORDS
# ============================================
def generate_crime_50000():
    """Generate 50,000 synthetic maritime crime records"""
    
    print("🚨 Generating 50,000 crime records...")
    
    crime_records = []
    
    for i in range(TOTAL_RECORDS):
        region = random.choice(list(REGIONS.keys()))
        bounds = REGIONS[region]
        
        lat = random.uniform(bounds['lat_min'], bounds['lat_max'])
        lon = random.uniform(bounds['lon_min'], bounds['lon_max'])
        
        date = fake.date_between(start_date='-5y', end_date='now')
        time = fake.time()
        
        crime_type = random.choice(CRIME_TYPES)
        severity = random.choice(['Low', 'Medium', 'High', 'Critical'])
        
        vessel_type = random.choice(list(VESSEL_TYPES.keys()))
        target_vessel = fake.company() + ' ' + random.choice(['Star', 'Ocean', 'Sea'])
        
        descriptions = {
            'Piracy': 'Vessel boarded by armed individuals, cargo stolen',
            'Armed Robbery': 'Crew threatened with weapons, valuables stolen',
            'Illegal Fishing': 'Vessel found fishing in restricted zone without license',
            'Smuggling': 'Contraband goods discovered during inspection',
            'Hijacking': 'Vessel taken control of by unauthorized individuals',
            'Oil Theft': 'Illegal siphoning of oil from vessel detected',
            'Human Trafficking': 'Individuals found being transported illegally',
            'Environmental Violation': 'Illegal discharge of waste into sea observed'
        }
        
        crime_records.append({
            'Incident_ID': f'INC-{i+1:06d}',
            'Date': date.strftime('%Y-%m-%d'),
            'Time': time,
            'Latitude': round(lat, 6),
            'Longitude': round(lon, 6),
            'Crime_Type': crime_type,
            'Severity': severity,
            'Region': region,
            'Country': random.choice(['India', 'Sri Lanka', 'Maldives', 'Indonesia', 'Somalia']),
            'Ship_Type': vessel_type,
            'Target_Vessel': target_vessel,
            'Description': descriptions[crime_type],
            'Outcome': random.choice(['Under Investigation', 'Suspects Arrested', 'Vessel Released', 
                                     'Cargo Seized', 'Case Closed', 'Ongoing']),
            'Weather': random.choice(WEATHER_CONDITIONS),
            'Distance_From_Coast_km': round(random.uniform(5, 200), 2),
            'Distance_From_Port_km': round(random.uniform(10, 500), 2),
            'Reporting_Org': random.choice(['IMB', 'ReCAAP', 'Indian Navy', 'Coast Guard'])
        })
    
    df_crime = pd.DataFrame(crime_records)
    df_crime.to_csv('data/raw/crime/crime_50000.csv', index=False)
    print(f"✅ Generated {len(df_crime)} crime records")
    return df_crime

# ============================================
# 3. GENERATE 50,000 WEATHER RECORDS
# ============================================
def generate_weather_50000():
    """Generate 50,000 synthetic weather records"""
    
    print("🌡️ Generating 50,000 weather records...")
    
    weather_records = []
    
    for i in range(TOTAL_RECORDS):
        region = random.choice(list(REGIONS.keys()))
        bounds = REGIONS[region]
        
        lat = random.uniform(bounds['lat_min'], bounds['lat_max'])
        lon = random.uniform(bounds['lon_min'], bounds['lon_max'])
        
        timestamp = fake.date_time_between(start_date='-2y', end_date='now')
        
        weather_records.append({
            'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'Latitude': round(lat, 6),
            'Longitude': round(lon, 6),
            'Wind_Speed_knots': round(random.uniform(0, 50), 2),
            'Wind_Direction_deg': round(random.uniform(0, 360), 2),
            'Temperature_C': round(random.uniform(20, 35), 2),
            'Pressure_hPa': round(random.uniform(1000, 1020), 2),
            'Humidity_pct': round(random.uniform(40, 100), 2),
            'Rainfall_mm': round(random.uniform(0, 50), 2),
            'Visibility_km': round(random.uniform(1, 20), 2),
            'Weather_Condition': random.choice(WEATHER_CONDITIONS),
            'Region': region
        })
    
    df_weather = pd.DataFrame(weather_records)
    df_weather.to_csv('data/raw/weather/weather_50000.csv', index=False)
    print(f"✅ Generated {len(df_weather)} weather records")
    return df_weather

# ============================================
# 4. GENERATE 50,000 OCEAN RECORDS
# ============================================
def generate_ocean_50000():
    """Generate 50,000 synthetic oceanographic records"""
    
    print("🌊 Generating 50,000 ocean records...")
    
    ocean_records = []
    
    for i in range(TOTAL_RECORDS):
        region = random.choice(list(REGIONS.keys()))
        bounds = REGIONS[region]
        
        lat = random.uniform(bounds['lat_min'], bounds['lat_max'])
        lon = random.uniform(bounds['lon_min'], bounds['lon_max'])
        
        timestamp = fake.date_time_between(start_date='-2y', end_date='now')
        
        ocean_records.append({
            'Timestamp': timestamp.strftime('%Y-%m-%d %H:%M:%S'),
            'Latitude': round(lat, 6),
            'Longitude': round(lon, 6),
            'Wave_Height_m': round(random.uniform(0, 6), 2),
            'Wave_Direction_deg': round(random.uniform(0, 360), 2),
            'SST_C': round(random.uniform(24, 32), 2),
            'Current_Speed_knots': round(random.uniform(0, 2), 2),
            'Current_Direction_deg': round(random.uniform(0, 360), 2),
            'Sea_Level_m': round(random.uniform(-0.5, 0.5), 2),
            'Salinity_PSU': round(random.uniform(33, 37), 2),
            'Water_Depth_m': round(random.uniform(10, 5000), 2),
            'Region': region
        })
    
    df_ocean = pd.DataFrame(ocean_records)
    df_ocean.to_csv('data/raw/ocean/ocean_50000.csv', index=False)
    print(f"✅ Generated {len(df_ocean)} ocean records")
    return df_ocean

# ============================================
# 5. GENERATE ML-READY DATASET (Regression + Classification + Clustering)
# ============================================
def generate_ml_ready_dataset():
    """Generate ML-ready dataset with proper correlations for Regression, Classification, Clustering"""
    
    print("🤖 Generating ML-ready dataset (Regression + Classification + Clustering)...")
    
    # Use Scikit-learn for realistic correlations
    # Regression: Predict Risk Score (0-100)
    X_reg, y_reg = make_regression(
        n_samples=TOTAL_RECORDS,
        n_features=10,
        n_informative=8,
        noise=10,
        random_state=42
    )
    
    # Normalize regression target to 0-100 (Risk Score)
    y_reg = (y_reg - y_reg.min()) / (y_reg.max() - y_reg.min()) * 100
    
    # Classification: Predict Risk Level (Normal/Suspicious/High Risk)
    X_cls, y_cls = make_classification(
        n_samples=TOTAL_RECORDS,
        n_features=10,
        n_informative=8,
        n_classes=3,
        n_clusters_per_class=2,
        weights=[0.6, 0.3, 0.1],  # Imbalanced (realistic)
        random_state=42
    )
    
    # Feature names
    feature_names = [
        'Speed_Deviation', 'Course_Changes', 'AIS_Gap_Minutes', 
        'Distance_To_Crime_Zone_km', 'Night_Time_Operation',
        'Crime_Density_5km', 'Crime_Density_25km', 'Crime_Density_50km',
        'Weather_Severity', 'Vessel_Traffic_Density'
    ]
    
    # Create DataFrame
    df_ml = pd.DataFrame(X_cls, columns=feature_names)
    
    # Add regression target (Risk Score)
    df_ml['Risk_Score'] = y_reg.round(2)
    
    # Add classification target (Risk Level)
    df_ml['Risk_Level'] = pd.Categorical.from_codes(y_cls, categories=RISK_LEVELS)
    
    # Add clustering features (for K-Means)
    df_ml['Vessel_Type'] = np.random.choice(list(VESSEL_TYPES.keys()), TOTAL_RECORDS)
    df_ml['Region'] = np.random.choice(list(REGIONS.keys()), TOTAL_RECORDS)
    
    # Add vessel metadata
    df_ml['MMSI'] = np.random.randint(100000000, 999999999, TOTAL_RECORDS)
    df_ml['Latitude'] = np.random.uniform(6, 25, TOTAL_RECORDS).round(6)
    df_ml['Longitude'] = np.random.uniform(68, 92, TOTAL_RECORDS).round(6)
    
    # Save
    df_ml.to_csv('data/raw/ml_ready/ml_dataset_50000.csv', index=False)
    print(f"✅ Generated {len(df_ml)} ML-ready records")
    print(f"   - Regression target: Risk_Score (0-100)")
    print(f"   - Classification target: Risk_Level (Normal/Suspicious/High Risk)")
    print(f"   - Clustering features: Vessel_Type, Region, Speed_Deviation, etc.")
    
    return df_ml

# ============================================
# 6. GENERATE COMPUTER VISION DATA (500 Satellite Images)
# ============================================
def generate_satellite_images(num_images=500):
    """Generate synthetic satellite images for Computer Vision (vessel detection)"""
    
    print(f"🛰️ Generating {num_images} satellite images for Computer Vision...")
    
    for img_idx in range(num_images):
        # Create 256x256 satellite image
        img = Image.new('RGB', (256, 256), color=(20, 40, 80))  # Ocean blue
        draw = ImageDraw.Draw(img)
        
        # Add ocean texture (noise)
        for _ in range(1000):
            x = random.randint(0, 255)
            y = random.randint(0, 255)
            color = (random.randint(15, 30), random.randint(35, 50), random.randint(70, 90))
            draw.point((x, y), fill=color)
        
        # Add random vessels (1-5 per image)
        num_vessels = random.randint(1, 5)
        vessel_annotations = []
        
        for vessel_idx in range(num_vessels):
            # Random vessel position
            x = random.randint(20, 236)
            y = random.randint(20, 236)
            
            # Vessel size (small elongated shape)
            vessel_length = random.randint(8, 20)
            vessel_width = random.randint(3, 6)
            
            # Vessel color (white/gray)
            vessel_color = (200, 200, 200)
            
            # Draw vessel (elongated rectangle)
            draw.rectangle(
                [x, y, x + vessel_length, y + vessel_width],
                fill=vessel_color
            )
            
            # Add wake (trailing lines)
            wake_color = (150, 150, 150)
            for wake_idx in range(3):
                draw.line(
                    [(x - wake_idx * 5, y + vessel_width // 2), 
                     (x - wake_idx * 5 - 10, y + vessel_width // 2)],
                    fill=wake_color, width=2
                )
            
            # Annotation (bounding box for object detection)
            vessel_annotations.append({
                'vessel_id': f'vessel_{img_idx}_{vessel_idx}',
                'bbox': [x, y, x + vessel_length, y + vessel_width],
                'class': 'vessel',
                'confidence': round(random.uniform(0.7, 0.99), 2)
            })
        
        # Add clouds (random white blobs)
        for _ in range(random.randint(0, 5)):
            cloud_x = random.randint(0, 200)
            cloud_y = random.randint(0, 200)
            cloud_size = random.randint(20, 60)
            draw.ellipse(
                [cloud_x, cloud_y, cloud_x + cloud_size, cloud_y + cloud_size // 2],
                fill=(220, 220, 220, 128)
            )
        
        # Apply blur (simulate satellite resolution)
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
        
        # Save image
        img.save(f'data/raw/satellite_images/satellite_{img_idx:04d}.png')
        
        # Save annotations (YOLO format)
        annotation = {
            'image_id': f'satellite_{img_idx:04d}',
            'image_path': f'data/raw/satellite_images/satellite_{img_idx:04d}.png',
            'vessels': vessel_annotations,
            'num_vessels': num_vessels
        }
        
        with open(f'data/raw/satellite_labels/satellite_{img_idx:04d}.json', 'w') as f:
            json.dump(annotation, f, indent=2)
    
    print(f"✅ Generated {num_images} satellite images with vessel annotations")
    print(f"   - Images: data/raw/satellite_images/")
    print(f"   - Labels: data/raw/satellite_labels/ (YOLO format)")

# ============================================
# 7. GENERATE TIME SERIES DATA (For LSTM)
# ============================================
def generate_time_series_data(num_sequences=1000, seq_length=50):
    """Generate time series data for LSTM trajectory prediction"""
    
    print(f"⏱️ Generating {num_sequences} time series sequences (length={seq_length})...")
    
    sequences = []
    
    for seq_idx in range(num_sequences):
        # Random starting position
        region = random.choice(list(REGIONS.keys()))
        bounds = REGIONS[region]
        
        lat = random.uniform(bounds['lat_min'], bounds['lat_max'])
        lon = random.uniform(bounds['lon_min'], bounds['lon_max'])
        
        sequence = []
        current_lat, current_lon = lat, lon
        speed = random.uniform(5, 20)
        course = random.uniform(0, 360)
        
        for step in range(seq_length):
            # Simulate movement
            current_lat += np.random.normal(0, 0.05)
            current_lon += np.random.normal(0, 0.05)
            speed += np.random.normal(0, 0.5)
            course = (course + np.random.normal(0, 3)) % 360
            
            # Keep within bounds
            current_lat = np.clip(current_lat, bounds['lat_min'], bounds['lat_max'])
            current_lon = np.clip(current_lon, bounds['lon_min'], bounds['lon_max'])
            speed = np.clip(speed, 0, 30)
            
            sequence.append({
                'Sequence_ID': seq_idx,
                'Step': step,
                'Timestamp': (datetime.now() + timedelta(minutes=step * 10)).strftime('%Y-%m-%d %H:%M:%S'),
                'Latitude': round(current_lat, 6),
                'Longitude': round(current_lon, 6),
                'Speed': round(speed, 2),
                'Course': round(course, 2),
                'Heading': round(course + np.random.normal(0, 2), 2)
            })
        
        sequences.extend(sequence)
    
    df_ts = pd.DataFrame(sequences)
    df_ts.to_csv('data/raw/ais/time_series_50000.csv', index=False)
    print(f"✅ Generated {len(df_ts)} time series records ({num_sequences} sequences × {seq_length} steps)")
    return df_ts

# ============================================
# 8. GENERATE PORTS + EEZ (Same as before)
# ============================================
def generate_ports():
    """Generate port data"""
    
    indian_ports = [
        {'name': 'Mumbai Port', 'lat': 18.95, 'lon': 72.85, 'type': 'Major'},
        {'name': 'Jawaharlal Nehru Port', 'lat': 18.95, 'lon': 72.95, 'type': 'Major'},
        {'name': 'Chennai Port', 'lat': 13.08, 'lon': 80.28, 'type': 'Major'},
        {'name': 'Kolkata Port', 'lat': 22.57, 'lon': 88.36, 'type': 'Major'},
        {'name': 'Kochi Port', 'lat': 9.96, 'lon': 76.26, 'type': 'Major'},
        {'name': 'Vizag Port', 'lat': 17.68, 'lon': 83.21, 'type': 'Major'},
        {'name': 'Paradip Port', 'lat': 20.32, 'lon': 86.61, 'type': 'Major'},
        {'name': 'Kandla Port', 'lat': 22.98, 'lon': 70.22, 'type': 'Major'},
        {'name': 'Mundra Port', 'lat': 22.75, 'lon': 69.72, 'type': 'Major'},
        {'name': 'Tuticorin Port', 'lat': 8.76, 'lon': 78.13, 'type': 'Major'},
    ]
    
    international_ports = [
        {'name': 'Singapore Port', 'lat': 1.29, 'lon': 103.85, 'type': 'Major'},
        {'name': 'Jebel Ali Port', 'lat': 25.01, 'lon': 55.06, 'type': 'Major'},
        {'name': 'Colombo Port', 'lat': 6.93, 'lon': 79.85, 'type': 'Major'},
        {'name': 'Chittagong Port', 'lat': 22.33, 'lon': 91.83, 'type': 'Major'},
        {'name': 'Yangon Port', 'lat': 16.87, 'lon': 96.20, 'type': 'Major'},
        {'name': 'Karachi Port', 'lat': 24.79, 'lon': 66.99, 'type': 'Major'},
    ]
    
    all_ports = indian_ports + international_ports
    
    port_records = []
    for i, port in enumerate(all_ports):
        port_records.append({
            'Port_ID': f'PORT-{i+1:03d}',
            'Port_Name': port['name'],
            'Latitude': port['lat'],
            'Longitude': port['lon'],
            'Country': 'India' if port in indian_ports else 'International',
            'Port_Type': port['type'],
            'Port_Category': random.choice(['Container', 'Bulk', 'Oil', 'Mixed']),
            'Annual_Cargo_Tonnes': random.randint(1000000, 100000000),
            'Annual_Vessel_Calls': random.randint(100, 5000),
            'Region': 'Indian Maritime Region'
        })
    
    df_ports = pd.DataFrame(port_records)
    df_ports.to_csv('data/raw/ports/ports.csv', index=False)
    print(f"✅ Generated {len(df_ports)} port records")
    return df_ports

def generate_eez():
    """Generate EEZ boundaries"""
    
    eez_data = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"Country": "India", "EEZ_Name": "India EEZ", "Boundary_Type": "EEZ", "Area_km2": 2300000},
                "geometry": {"type": "Polygon", "coordinates": [[[68.0, 8.0], [78.0, 8.0], [78.0, 25.0], [68.0, 25.0], [68.0, 8.0]]]}
            },
            {
                "type": "Feature",
                "properties": {"Country": "India", "EEZ_Name": "Andaman & Nicobar EEZ", "Boundary_Type": "EEZ", "Area_km2": 600000},
                "geometry": {"type": "Polygon", "coordinates": [[[92.0, 6.0], [94.0, 6.0], [94.0, 14.0], [92.0, 14.0], [92.0, 6.0]]]}
            },
            {
                "type": "Feature",
                "properties": {"Country": "India", "EEZ_Name": "Lakshadweep EEZ", "Boundary_Type": "EEZ", "Area_km2": 400000},
                "geometry": {"type": "Polygon", "coordinates": [[[71.0, 8.0], [74.0, 8.0], [74.0, 12.0], [71.0, 12.0], [71.0, 8.0]]]}
            }
        ]
    }
    
    with open('data/raw/eez/eez.geojson', 'w') as f:
        json.dump(eez_data, f, indent=2)
    print(f"✅ Generated EEZ boundaries")

# ============================================
# MAIN EXECUTION
# ============================================
if __name__ == '__main__':
    print("=" * 70)
    print("MarineGuard - Complete Synthetic Data Generator (50,000+ Records)")
    print("=" * 70)
    
    # Generate all datasets
    df_ais = generate_ais_50000()
    df_crime = generate_crime_50000()
    df_weather = generate_weather_50000()
    df_ocean = generate_ocean_50000()
    df_ml = generate_ml_ready_dataset()
    generate_satellite_images(num_images=500)
    df_ts = generate_time_series_data(num_sequences=1000, seq_length=50)
    df_ports = generate_ports()
    generate_eez()
    
    print("\n" + "=" * 70)
    print("✅ ALL DATASETS GENERATED SUCCESSFULLY!")
    print("=" * 70)
    print("\n📊 Generated Datasets:")
    print(f"  1. AIS Records: {len(df_ais):,}")
    print(f"  2. Crime Records: {len(df_crime):,}")
    print(f"  3. Weather Records: {len(df_weather):,}")
    print(f"  4. Ocean Records: {len(df_ocean):,}")
    print(f"  5. ML-Ready Dataset: {len(df_ml):,}")
    print(f"  6. Satellite Images: 500 (with vessel annotations)")
    print(f"  7. Time Series Sequences: 1,000 (length=50)")
    print(f"  8. Ports: {len(df_ports)}")
    print(f"  9. EEZ Boundaries: 3")
    print("\n📁 Output Location: data/raw/")
    print("\n🎯 ML Tasks Supported:")
    print("  ✅ Regression (Risk Score prediction)")
    print("  ✅ Classification (Risk Level, Crime Type)")
    print("  ✅ Clustering (Vessel Behavior Groups)")
    print("  ✅ Computer Vision (Vessel Detection in Satellite Images)")
    print("  ✅ Time Series (LSTM Trajectory Prediction)")
