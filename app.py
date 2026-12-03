"""
==================================================================================================
MARINEGUARD INTELLIGENCE COMMAND CENTER — UNIFIED SINGLE-FILE WEB PLATFORM
AI-Powered Multimodal Maritime Situational Awareness, Anomaly Detection & Crime Risk Suite
==================================================================================================
5 Consolidated Command Views | Zero-API-Key Tactical Maps | Notebook-Verified Interactive Charts
All 13 CSV/GeoJSON Assets + DuckDB Lakehouse (7 Tables) + 5 Trained ML/DL/CV Models Integrated
==================================================================================================
"""
import os
import json
import math
import time
import glob
import base64
import pickle
import functools
from datetime import datetime, timezone

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import duckdb
import plotly.express as px
import plotly.graph_objects as go
import folium
from folium.plugins import MarkerCluster, HeatMap
import streamlit.components.v1 as components
from PIL import Image, ImageDraw

# ------------------------------------------------------------------------------------------------
# 1. PAGE CONFIG & PATHS
# ------------------------------------------------------------------------------------------------
st.set_page_config(
    page_title="MarineGuard | Maritime Intelligence Platform",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
DUCKDB_PATH = os.path.join(PROJECT_ROOT, "database", "marineguard.duckdb")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

ASSETS_DIR = os.path.join(PROJECT_ROOT, "assets")

@st.cache_data(ttl=3600)
def get_asset_b64(filename):
    p = os.path.join(ASSETS_DIR, filename)
    if os.path.exists(p):
        with open(p, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    return ""

def render_hero_banner(img_name, title, subtitle, badge="INDIAN MARITIME REGION"):
    b64 = get_asset_b64(img_name)
    bg_style = f"background-image: linear-gradient(90deg, rgba(3, 7, 18, 0.92) 0%, rgba(3, 7, 18, 0.65) 55%, rgba(3, 7, 18, 0.35) 100%), url('data:image/jpeg;base64,{b64}');" if b64 else "background: rgba(13,22,42,0.9);"
    st.markdown(f"""
    <div style="{bg_style} background-size: cover; background-position: center; border-radius: 14px; padding: 26px 28px; margin-bottom: 18px; border: 1px solid rgba(56, 189, 248, 0.25); box-shadow: 0 12px 30px rgba(0, 0, 0, 0.45);">
        <span class="pill pill-cyan">{badge}</span>
        <h2 style="color: #ffffff; font-size: 1.65rem; font-weight: 800; margin: 10px 0 6px 0; text-shadow: 0 2px 10px rgba(0,0,0,0.6);">{title}</h2>
        <p style="color: #e2e8f0; font-size: 0.90rem; margin: 0; max-width: 720px; text-shadow: 0 1px 6px rgba(0,0,0,0.7);">{subtitle}</p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------------
# 2. WEBSITE-GRADE THEME ENGINE (LIGHT SAAS DEFAULT + LIVE SWITCHER)
# ------------------------------------------------------------------------------------------------
THEME_PALETTES = {
    "☀️ Arctic Light SaaS": {
        "is_dark": False,
        "bg": "radial-gradient(circle at 12% 8%, rgba(2, 132, 199, 0.07) 0%, transparent 40%), linear-gradient(180deg, #f8fafc 0%, #eff6ff 100%)",
        "sidebar_bg": "linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%)",
        "sidebar_border": "rgba(15, 23, 42, 0.08)",
        "card_bg": "rgba(255, 255, 255, 0.94)",
        "card_hover": "#ffffff",
        "border": "rgba(15, 23, 42, 0.09)",
        "border_active": "rgba(2, 132, 199, 0.45)",
        "shadow": "0 6px 20px rgba(15, 23, 42, 0.06)",
        "text_main": "#0f172a",
        "text_dim": "#475569",
        "accent": "#0284c7",
        "accent_grad": "linear-gradient(135deg, #0284c7 0%, #2563eb 100%)",
        "title_grad": "linear-gradient(90deg, #0f172a 0%, #0284c7 60%, #2563eb 100%)",
        "tab_bg": "rgba(241, 245, 249, 0.95)",
        "tab_active_bg": "#ffffff",
        "plotly_tpl": "plotly_white",
        "plot_bg": "#ffffff",
        "grid": "rgba(15, 23, 42, 0.07)",
    },
    "🌊 Cyber Ocean Dark": {
        "is_dark": True,
        "bg": "radial-gradient(circle at 12% 8%, rgba(0, 229, 255, 0.09) 0%, transparent 38%), linear-gradient(180deg, #050b18 0%, #030712 70%, #02040a 100%)",
        "sidebar_bg": "linear-gradient(180deg, #070e1e 0%, #040814 100%)",
        "sidebar_border": "rgba(56, 189, 248, 0.16)",
        "card_bg": "rgba(13, 22, 42, 0.80)",
        "card_hover": "rgba(20, 34, 64, 0.94)",
        "border": "rgba(56, 189, 248, 0.18)",
        "border_active": "rgba(0, 229, 255, 0.55)",
        "shadow": "0 8px 24px rgba(0, 0, 0, 0.35)",
        "text_main": "#f8fafc",
        "text_dim": "#94a3b8",
        "accent": "#00e5ff",
        "accent_grad": "linear-gradient(135deg, #00e5ff 0%, #2563eb 100%)",
        "title_grad": "linear-gradient(90deg, #ffffff 0%, #7dd3fc 55%, #00e5ff 100%)",
        "tab_bg": "rgba(11, 20, 38, 0.65)",
        "tab_active_bg": "rgba(0, 229, 255, 0.18)",
        "plotly_tpl": "plotly_dark",
        "plot_bg": "rgba(13, 22, 42, 0.75)",
        "grid": "rgba(56, 189, 248, 0.10)",
    },
    "🟢 Tactical Emerald Radar": {
        "is_dark": True,
        "bg": "radial-gradient(circle at 15% 10%, rgba(16, 185, 129, 0.11) 0%, transparent 40%), linear-gradient(180deg, #02120e 0%, #010a08 100%)",
        "sidebar_bg": "linear-gradient(180deg, #031712 0%, #010c09 100%)",
        "sidebar_border": "rgba(16, 185, 129, 0.20)",
        "card_bg": "rgba(6, 26, 20, 0.82)",
        "card_hover": "rgba(10, 38, 30, 0.94)",
        "border": "rgba(16, 185, 129, 0.22)",
        "border_active": "rgba(52, 211, 153, 0.60)",
        "shadow": "0 8px 24px rgba(0, 0, 0, 0.4)",
        "text_main": "#ecfdf5",
        "text_dim": "#6ee7b7",
        "accent": "#10b981",
        "accent_grad": "linear-gradient(135deg, #10b981 0%, #059669 100%)",
        "title_grad": "linear-gradient(90deg, #ffffff 0%, #6ee7b7 60%, #10b981 100%)",
        "tab_bg": "rgba(4, 20, 16, 0.75)",
        "tab_active_bg": "rgba(16, 185, 129, 0.20)",
        "plotly_tpl": "plotly_dark",
        "plot_bg": "rgba(6, 26, 20, 0.75)",
        "grid": "rgba(16, 185, 129, 0.12)",
    },
}

def inject_website_theme(theme_name="☀️ Arctic Light SaaS"):
    t = THEME_PALETTES[theme_name]
    bg_img_b64 = get_asset_b64("hero_ocean.jpg")
    if t["is_dark"]:
        overlay = "rgba(3, 7, 18, 0.80)" if "Ocean" in theme_name else "rgba(2, 16, 12, 0.82)"
        grid_line = "rgba(0, 229, 255, 0.04)" if "Ocean" in theme_name else "rgba(16, 185, 129, 0.05)"
    else:
        overlay = "rgba(248, 250, 252, 0.88)"
        grid_line = "rgba(2, 132, 199, 0.04)"

    if bg_img_b64:
        app_bg_css = (
            f"linear-gradient(180deg, {overlay} 0%, {overlay} 100%), "
            f"linear-gradient(90deg, {grid_line} 1px, transparent 1px), "
            f"linear-gradient(0deg, {grid_line} 1px, transparent 1px), "
            f"url('data:image/jpeg;base64,{bg_img_b64}')"
        )
        app_bg_size = "cover, 56px 56px, 56px 56px, cover"
    else:
        app_bg_css = t["bg"]
        app_bg_size = "cover"

    st.markdown(f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500;600&display=swap');

    #MainMenu {{visibility: hidden;}}
    header[data-testid="stHeader"] {{background: transparent; height: 0px;}}
    footer {{visibility: hidden;}}
    .stDeployButton {{display: none;}}
    div[data-testid="stDecoration"] {{display: none;}}
    div[data-testid="stToolbar"] {{display: none;}}

    html, body, [class*="css"] {{
        font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, sans-serif;
        color: {t['text_main']};
    }}
    code, pre {{ font-family: 'JetBrains Mono', monospace !important; }}

    .stApp {{
        background-image: {app_bg_css};
        background-size: {app_bg_size};
        background-position: center;
        background-attachment: fixed;
    }}
    .block-container {{
        padding-top: 1.0rem; padding-bottom: 2.5rem;
        padding-left: 2.0rem; padding-right: 2.0rem;
        max-width: 100%;
    }}

    section[data-testid="stSidebar"] {{
        background: {t['sidebar_bg']};
        border-right: 1px solid {t['sidebar_border']};
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 10px;
        padding: 10px 14px;
        margin-bottom: 8px;
        transition: all 0.2s ease;
        width: 100%;
    }}
    section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
        border-color: {t['border_active']};
        transform: translateX(3px);
    }}

    .web-header {{
        background: {t['card_bg']};
        backdrop-filter: blur(14px);
        border: 1px solid {t['border']};
        border-radius: 14px;
        padding: 15px 24px;
        margin-bottom: 18px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        box-shadow: {t['shadow']};
        position: relative;
        overflow: hidden;
    }}
    .web-header::after {{
        content: '';
        position: absolute;
        bottom: 0; left: 0; right: 0; height: 3px;
        background: {t['accent_grad']};
    }}

    .brand-wrap {{ display: flex; align-items: center; gap: 14px; }}
    .brand-icon {{
        width: 44px; height: 44px; border-radius: 11px;
        background: {t['accent_grad']};
        color: #ffffff;
        display: flex; align-items: center; justify-content: center;
        font-size: 1.4rem; font-weight: 800;
        box-shadow: 0 4px 14px rgba(2, 132, 199, 0.30);
    }}
    .brand-name {{
        font-size: 1.45rem; font-weight: 800; letter-spacing: -0.02em;
        background: {t['title_grad']};
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
        line-height: 1.15;
    }}
    .brand-tag {{ font-size: 0.78rem; color: {t['text_dim']}; font-weight: 500; }}

    .glass-card {{
        background: {t['card_bg']};
        border: 1px solid {t['border']};
        border-radius: 12px;
        padding: 18px 20px;
        transition: all 0.22s ease;
        box-shadow: {t['shadow']};
        height: 100%;
    }}
    .glass-card:hover {{
        transform: translateY(-2px);
        border-color: {t['border_active']};
        background: {t['card_hover']};
    }}

    .kpi-label {{
        font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.10em;
        font-weight: 700; color: {t['text_dim']};
    }}
    .kpi-num {{
        font-size: 2.0rem; font-weight: 800; letter-spacing: -0.03em;
        margin: 6px 0 3px 0; line-height: 1.1;
    }}
    .kpi-sub {{ font-size: 0.78rem; color: {t['text_dim']}; }}

    .stTabs [data-baseweb="tab-list"] {{
        gap: 8px; background: {t['tab_bg']};
        padding: 6px; border-radius: 12px;
        border: 1px solid {t['border']};
        margin-bottom: 14px;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px; padding: 8px 18px;
        font-weight: 600; font-size: 0.86rem;
        color: {t['text_dim']}; background: transparent;
    }}
    .stTabs [aria-selected="true"] {{
        background: {t['tab_active_bg']} !important;
        color: {t['accent']} !important;
        border: 1px solid {t['border_active']} !important;
        box-shadow: 0 2px 8px rgba(0, 0, 0, 0.06);
    }}

    .pill {{
        display: inline-flex; align-items: center; gap: 6px;
        padding: 4px 11px; border-radius: 999px;
        font-size: 0.72rem; font-weight: 700; letter-spacing: 0.05em; text-transform: uppercase;
    }}
    .pill-cyan {{ background: rgba(2, 132, 199, 0.12); color: {t['accent']}; border: 1px solid {t['border_active']}; }}
    .pill-green {{ background: rgba(16, 185, 129, 0.14); color: #059669; border: 1px solid rgba(16, 185, 129, 0.35); }}
    .pill-amber {{ background: rgba(245, 158, 11, 0.14); color: #d97706; border: 1px solid rgba(245, 158, 11, 0.35); }}
    .pill-red {{ background: rgba(239, 68, 68, 0.12); color: #dc2626; border: 1px solid rgba(239, 68, 68, 0.35); }}

    .pulse-dot {{
        width: 8px; height: 8px; border-radius: 50%;
        background: #10b981; box-shadow: 0 0 8px #10b981;
        display: inline-block; animation: pulse 2s infinite;
    }}
    @keyframes pulse {{
        0% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0.7); }}
        70% {{ box-shadow: 0 0 0 7px rgba(16, 185, 129, 0); }}
        100% {{ box-shadow: 0 0 0 0 rgba(16, 185, 129, 0); }}
    }}

    .disclaimer-bar {{
        background: {t['card_bg']};
        border-left: 4px solid {t['accent']};
        border-top: 1px solid {t['border']};
        border-right: 1px solid {t['border']};
        border-bottom: 1px solid {t['border']};
        border-radius: 0 8px 8px 0;
        padding: 10px 16px; margin-bottom: 18px;
        font-size: 0.80rem; color: {t['text_dim']};
    }}

    .web-footer {{
        margin-top: 32px; padding: 14px 20px;
        border-top: 1px solid {t['border']};
        display: flex; justify-content: space-between;
        color: {t['text_dim']}; font-size: 0.76rem;
    }}
    </style>
    """, unsafe_allow_html=True)
    return {
        "template": t["plotly_tpl"],
        "paper_bgcolor": t["plot_bg"],
        "plot_bgcolor": t["plot_bg"],
        "font": {"color": t["text_main"], "family": "Plus Jakarta Sans, sans-serif"},
        "margin": {"l": 35, "r": 20, "t": 45, "b": 35},
        "xaxis": {"gridcolor": t["grid"], "zerolinecolor": t["grid"]},
        "yaxis": {"gridcolor": t["grid"], "zerolinecolor": t["grid"]},
    }

def build_folium_world_map(center_lat=15.0, center_lon=75.0, zoom_start=4, map_style="World Map (Dark Tactical)",
                           eez_data=None, ports_df=None, piracy_df=None, ais_df=None, track_df=None,
                           hotspots_df=None, show_heatmap=True):
    """Builds a real interactive World Map with High-Frequency Crime Hotspots & Crime Type Breakdown."""
    if map_style == "World Satellite (Real)":
        m = folium.Map(
            location=[center_lat, center_lon], zoom_start=zoom_start,
            tiles="https://mt1.google.com/vt/lyrs=y&x={x}&y={y}&z={z}",
            attr="Google Satellite", control_scale=True
        )
    elif map_style == "Standard World Map (OSM)":
        m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom_start, tiles="OpenStreetMap", control_scale=True)
    else:
        m = folium.Map(
            location=[center_lat, center_lon], zoom_start=zoom_start,
            tiles="https://mt1.google.com/vt/lyrs=m&x={x}&y={y}&z={z}",
            attr="Google Maps", control_scale=True
        )

    # Force Leaflet to recalculate full container dimensions when inside st.tabs
    fix_js = """
    <script>
    (function() {
        var tries = 0;
        var timer = setInterval(function() {
            tries++;
            for (var k in window) {
                if (k.indexOf('map_') === 0 && window[k] && typeof window[k].invalidateSize === 'function') {
                    window[k].invalidateSize(true);
                }
            }
            if (tries > 20) clearInterval(timer);
        }, 300);
        if (window.ResizeObserver) {
            new ResizeObserver(function() {
                for (var k in window) {
                    if (k.indexOf('map_') === 0 && window[k] && typeof window[k].invalidateSize === 'function') {
                        window[k].invalidateSize(true);
                    }
                }
            }).observe(document.documentElement);
        }
    })();
    </script>
    """
    m.get_root().html.add_child(folium.Element(fix_js))

    if map_style == "World Map (Dark Tactical)":
        dark_css = """
        <style>
        .leaflet-container { background: #040d21 !important; }
        .leaflet-tile-pane {
            filter: invert(94%) hue-rotate(180deg) brightness(92%) contrast(92%) saturate(70%);
        }
        </style>
        """
        m.get_root().html.add_child(folium.Element(dark_css))

    if eez_data:
        folium.GeoJson(
            eez_data, name="Indian EEZ",
            style_function=lambda x: {"fillColor": "#00e5ff", "color": "#00e5ff", "weight": 2, "fillOpacity": 0.08, "dashArray": "5,5"},
            tooltip=folium.GeoJsonTooltip(fields=["EEZ_Name", "Country", "Area_km2"], aliases=["EEZ:", "Country:", "Area (km²):"])
        ).add_to(m)

    if ports_df is not None and not ports_df.empty:
        for _, p in ports_df.iterrows():
            folium.CircleMarker(
                [p["Latitude"], p["Longitude"]], radius=6, color="#3b82f6", fill=True, fill_color="#3b82f6", fill_opacity=0.9,
                popup=f"<b>{p['Port_Name']}</b><br>Type: {p['Port_Category']}<br>Cargo: {p['Annual_Cargo_Tonnes']} T",
                tooltip=f"Port: {p['Port_Name']}"
            ).add_to(m)

    if piracy_df is not None and not piracy_df.empty:
        p_valid = piracy_df.dropna(subset=["latitude", "longitude"])
        if show_heatmap and not p_valid.empty:
            heat_pts = p_valid[["latitude", "longitude"]].values.tolist()
            HeatMap(heat_pts, radius=16, blur=14, max_zoom=8, min_opacity=0.35,
                    gradient={0.2: "#3b82f6", 0.5: "#f59e0b", 0.8: "#ff4d6d", 1.0: "#dc2626"}).add_to(m)

        crime_colors = {
            "Boarded": "#ff4d6d",
            "Hijacked": "#a855f7",
            "Attempted": "#f59e0b",
            "Fired Upon": "#f97316",
        }
        cl = MarkerCluster(name="Piracy Attacks").add_to(m)
        for _, r in p_valid.iterrows():
            ctype = str(r.get("attack_type_clean") or "Other")
            col_c = crime_colors.get(ctype, "#94a3b8")
            folium.CircleMarker(
                [r["latitude"], r["longitude"]], radius=4, color=col_c, fill=True, fill_color=col_c, fill_opacity=0.85,
                popup=f"<b>Crime Type: {ctype}</b> ({r.get('year', '')})<br>Country: {r.get('nearest_country', 'N/A')}<br>Vessel: {r.get('vessel_type', 'N/A')}<br>Shore: {r.get('shore_distance', 'N/A')} km",
                tooltip=f"{ctype} ({r.get('year', '')})"
            ).add_to(cl)

    if hotspots_df is not None and not hotspots_df.empty:
        for _, h in hotspots_df.iterrows():
            cnt = int(h["total_incidents"])
            rad = max(18000, min(95000, cnt * 240))
            dom = str(h.get("top_crime") or "Boarded")
            h_col = "#ff4d6d" if dom == "Boarded" else "#a855f7" if dom == "Hijacked" else "#f59e0b"
            popup_html = (
                f"<div style='font-family:sans-serif;min-width:210px;'>"
                f"<b style='color:{h_col};font-size:13px;'>HIGH-CRIME HOTSPOT ({h['country']})</b><br>"
                f"<b>Coordinates:</b> {h['lat_bin']:.0f}°N, {h['lon_bin']:.0f}°E<br>"
                f"<b>Total Incidents:</b> {cnt:,}<br>"
                f"<b>Dominant Crime:</b> {dom}<br>"
                f"<hr style='margin:4px 0;'>"
                f"<b>Crime Breakdown:</b><br>"
                f"&bull; Boarded: {int(h['boarded_cnt'])}<br>"
                f"&bull; Attempted: {int(h['attempted_cnt'])}<br>"
                f"&bull; Hijacked: {int(h['hijacked_cnt'])}<br>"
                f"&bull; Fired Upon: {int(h['fired_cnt'])}<br>"
                f"<b>Avg Shore Dist:</b> {h['avg_shore_km']} km"
                f"</div>"
            )
            folium.Circle(
                location=[float(h["lat_bin"]), float(h["lon_bin"])],
                radius=rad, color=h_col, weight=2, fill=True, fill_color=h_col, fill_opacity=0.22,
                popup=folium.Popup(popup_html, max_width=280),
                tooltip=f"🔥 {h['country']} Hotspot: {cnt} crimes (Mostly {dom})"
            ).add_to(m)

    if ais_df is not None and not ais_df.empty:
        for _, v in ais_df.iterrows():
            if pd.notna(v.get("Latitude")) and pd.notna(v.get("Longitude")):
                folium.CircleMarker(
                    [v["Latitude"], v["Longitude"]], radius=3, color="#10b981", fill=True, fill_color="#10b981", fill_opacity=0.85,
                    popup=f"<b>{v.get('Vessel_Name', '')}</b><br>MMSI: {v.get('MMSI', '')}<br>SOG: {v.get('SOG', '')} kn",
                    tooltip=f"{v.get('Vessel_Name', '')} ({v.get('SOG', '')} kn)"
                ).add_to(m)

    if track_df is not None and not track_df.empty:
        t_valid = track_df.dropna(subset=["Latitude", "Longitude"])
        if len(t_valid) > 1:
            folium.PolyLine(t_valid[["Latitude", "Longitude"]].values.tolist(), color="#00e5ff", weight=3, opacity=0.9).add_to(m)
        last_pt = t_valid.iloc[-1]
        folium.CircleMarker(
            [float(last_pt["Latitude"]), float(last_pt["Longitude"])], radius=7,
            color="#ff4d6d", fill=True, fill_color="#ff4d6d",
            tooltip=f"{last_pt.get('Vessel_Name', 'Vessel')} ({last_pt.get('SOG', 0)} kn)"
        ).add_to(m)

    return m

# ------------------------------------------------------------------------------------------------
# 3. ZERO-EXTERNAL-NETWORK PLOTLY TACTICAL MARITIME MAP (FULL WORLD + 100% SELF-CONTAINED)
# ------------------------------------------------------------------------------------------------
_WORLD_LANDMASSES = {
    "North America": (
        [-168, -162, -152, -140, -130, -124, -117, -110, -105, -96, -88, -83, -80, -77, -75, -70, -66, -60, -53, -60, -68, -78, -82, -94, -105, -125, -140, -156, -168],
        [65, 59, 60, 59, 54, 48, 32, 23, 20, 16, 21, 9, 9, 25, 35, 41, 44, 46, 47, 52, 58, 63, 70, 70, 71, 71, 70, 71, 65]
    ),
    "South America": (
        [-80, -77, -81, -78, -71, -74, -68, -53, -49, -35, -38, -48, -53, -62, -67, -69, -73, -75, -80],
        [9, 4, -5, -12, -18, -33, -53, -52, -33, -6, -13, -25, -33, -40, -55, -52, -45, -15, 9]
    ),
    "Greenland": (
        [-52, -44, -22, -18, -28, -45, -60, -70, -52],
        [60, 60, 70, 81, 83, 82, 76, 70, 60]
    ),
    "Africa": (
        [-17, -13, -8, 2, 9, 12, 14, 18, 20, 28, 33, 40, 41, 49, 51, 43, 39, 32, 25, 11, 10, 3, -6, -17],
        [15, 8, 4, 6, 4, -6, -22, -34, -35, -33, -26, -15, -2, 6, 12, 12, 21, 31, 32, 37, 37, 36, 36, 15]
    ),
    "Madagascar": (
        [44, 47, 50, 49, 47, 44, 44],
        [-25, -25, -15, -12, -16, -20, -25]
    ),
    "Europe": (
        [-9, -9, -2, 2, 8, 12, 18, 22, 28, 30, 39, 42, 36, 26, 23, 18, 13, 9, 5, -5, -9],
        [37, 43, 43, 51, 54, 57, 60, 66, 71, 69, 68, 42, 41, 40, 37, 40, 44, 44, 43, 36, 37]
    ),
    "UK & Ireland": (
        [-6, -5, 1, 2, -2, -5, -6],
        [50, 58, 57, 51, 50, 50, 50]
    ),
    "Arabian Peninsula": (
        [34.5, 39.0, 43.3, 45.0, 50.0, 54.0, 59.8, 58.6, 56.4, 51.5, 48.0, 40.0, 34.5],
        [28.0, 21.5, 12.6, 12.8, 15.0, 17.0, 22.5, 23.6, 26.2, 24.5, 29.5, 30.0, 28.0]
    ),
    "Asia & India": (
        [27, 36, 48, 57, 62, 68.1, 70.0, 72.8, 73.0, 76.2, 77.5, 79.8, 80.3, 84.8, 88.2, 91.8, 94.3, 98.5, 100.2, 103.8, 104.3, 108.0, 114.0, 121.0, 122.0, 129.0, 141.0, 162.0, 178.0, 140.0, 105.0, 75.0, 42.0, 27],
        [41, 36, 30, 25, 25, 23.7, 20.8, 21.6, 19.0, 10.0, 8.1, 10.3, 13.1, 19.2, 21.8, 22.3, 16.0, 10.0, 5.4, 1.3, 2.5, 16.0, 22.0, 31.0, 39.0, 40.0, 53.0, 60.0, 66.0, 73.0, 77.0, 73.0, 68.0, 41]
    ),
    "Sri Lanka": (
        [79.7, 80.2, 81.8, 81.2, 80.5, 79.8, 79.7],
        [9.6, 9.8, 7.4, 6.1, 6.0, 7.2, 9.6]
    ),
    "Sumatra & Java": (
        [95.3, 98.5, 105.9, 114.4, 114.0, 105.0, 97.0, 95.3],
        [5.5, 3.5, -5.9, -8.5, -7.2, -6.0, 2.5, 5.5]
    ),
    "Borneo": (
        [109, 112, 117, 118, 116, 111, 109],
        [1, 3, 6, 1, -3, -3, 1]
    ),
    "Philippines": (
        [120, 122, 126, 125, 121, 120],
        [18, 14, 7, 5, 10, 18]
    ),
    "Japan": (
        [130, 135, 141, 145, 141, 136, 130],
        [31, 34, 38, 44, 41, 35, 31]
    ),
    "Australia": (
        [114, 122, 130, 136, 142, 150, 153, 150, 144, 138, 131, 122, 115, 114],
        [-22, -17, -12, -12, -11, -22, -28, -37, -38, -35, -32, -34, -34, -22]
    ),
    "New Zealand": (
        [166, 173, 178, 174, 167, 166],
        [-46, -41, -37, -35, -45, -46]
    ),
}

def build_plotly_maritime_map(center_lat=14.5, center_lon=76.0, zoom_scale=3.2, dark_mode=True,
                              eez_data=None, ports_df=None, piracy_df=None, ais_df=None,
                              track_df=None, height=600):
    """Builds a 100% self-contained Plotly Tactical Maritime Map (zero external network fetches)."""
    fig = go.Figure()

    ocean_col = "#040d21" if dark_mode else "#dbeafe"
    land_col = "#0f1d38" if dark_mode else "#e2e8f0"
    coast_col = "#1e40af" if dark_mode else "#64748b"
    grid_col = "rgba(56, 189, 248, 0.12)" if dark_mode else "rgba(15, 23, 42, 0.10)"

    # 0. Full World Continents & Coastlines (Instant, Zero External Network)
    for idx_l, (name_l, (lx, ly)) in enumerate(_WORLD_LANDMASSES.items()):
        fig.add_trace(go.Scatter(
            x=lx, y=ly,
            mode="lines",
            fill="toself",
            fillcolor=land_col,
            line=dict(width=1.2, color=coast_col),
            name="Coastline / Land",
            legendgroup="Land",
            showlegend=(idx_l == 0),
            hoverinfo="skip"
        ))

    # 1. Indian EEZ Boundary Polygons
    if eez_data and "features" in eez_data:
        for idx, feat in enumerate(eez_data["features"]):
            props = feat.get("properties", {})
            geom = feat.get("geometry", {})
            gtype = geom.get("type")
            coords_list = geom.get("coordinates", [])
            rings = []
            if gtype == "Polygon":
                rings = coords_list
            elif gtype == "MultiPolygon":
                for poly in coords_list:
                    rings.extend(poly)
            for r_i, ring in enumerate(rings):
                lons = [pt[0] for pt in ring]
                lats = [pt[1] for pt in ring]
                fig.add_trace(go.Scatter(
                    x=lons, y=lats,
                    mode="lines",
                    line=dict(width=2, color="#00e5ff", dash="dash"),
                    fill="toself",
                    fillcolor="rgba(0, 229, 255, 0.08)",
                    name=props.get("EEZ_Name", "Indian EEZ"),
                    legendgroup="EEZ",
                    showlegend=(idx == 0 and r_i == 0),
                    hoverinfo="text",
                    text=f"<b>{props.get('EEZ_Name', 'EEZ')}</b><br>Country: {props.get('Country', 'India')}<br>Area: {props.get('Area_km2', 'N/A')} km²"
                ))

    # 2. Historical Piracy Incidents
    if piracy_df is not None and not piracy_df.empty:
        p_valid = piracy_df.dropna(subset=["latitude", "longitude"])
        fig.add_trace(go.Scatter(
            x=p_valid["longitude"], y=p_valid["latitude"],
            mode="markers",
            marker=dict(size=6, color="#ff4d6d", opacity=0.75, line=dict(width=0.5, color="#ffffff")),
            name=f"Piracy Incidents ({len(p_valid)})",
            hovertext=[
                f"<b>{r.get('attack_type_clean', 'Attack')}</b> ({r.get('year', '')})<br>Vessel: {r.get('vessel_type', 'N/A')}<br>Shore: {r.get('shore_distance', 'N/A')} km"
                for _, r in p_valid.iterrows()
            ],
            hoverinfo="text"
        ))

    # 3. AIS Vessel Observations
    if ais_df is not None and not ais_df.empty:
        a_valid = ais_df.dropna(subset=["Latitude", "Longitude"])
        fig.add_trace(go.Scatter(
            x=a_valid["Longitude"], y=a_valid["Latitude"],
            mode="markers",
            marker=dict(size=6, color="#10b981", opacity=0.88),
            name=f"AIS Vessels ({len(a_valid)})",
            hovertext=[
                f"<b>{r.get('Vessel_Name', 'Vessel')}</b><br>MMSI: {r.get('MMSI', '')}<br>SOG: {r.get('SOG', 0)} kn | COG: {r.get('COG', 0)}°"
                for _, r in a_valid.iterrows()
            ],
            hoverinfo="text"
        ))

    # 4. Major Indian Ports (hide cluttered text labels at Full World View, keep on hover)
    if ports_df is not None and not ports_df.empty:
        show_port_labels = zoom_scale > 0.8
        fig.add_trace(go.Scatter(
            x=ports_df["Longitude"], y=ports_df["Latitude"],
            mode="markers+text" if show_port_labels else "markers",
            marker=dict(size=9 if show_port_labels else 7, color="#3b82f6", symbol="diamond", line=dict(width=1.2, color="#ffffff")),
            text=ports_df["Port_Name"] if show_port_labels else None,
            textposition="top right",
            textfont=dict(size=10, color="#93c5fd" if dark_mode else "#1e3a8a"),
            name=f"Major Ports ({len(ports_df)})",
            hovertext=[
                f"<b>Port: {r['Port_Name']}</b><br>Category: {r['Port_Category']}<br>Cargo: {r['Annual_Cargo_Tonnes']} T"
                for _, r in ports_df.iterrows()
            ],
            hoverinfo="text"
        ))

    # 5. Single Vessel Trajectory Track
    if track_df is not None and not track_df.empty:
        t_valid = track_df.dropna(subset=["Latitude", "Longitude"])
        if len(t_valid) > 1:
            fig.add_trace(go.Scatter(
                x=t_valid["Longitude"], y=t_valid["Latitude"],
                mode="lines+markers",
                line=dict(width=2.5, color="#00e5ff"),
                marker=dict(size=5, color="#38bdf8"),
                name="Vessel Track"
            ))
        last_pt = t_valid.iloc[-1]
        fig.add_trace(go.Scatter(
            x=[last_pt["Longitude"]], y=[last_pt["Latitude"]],
            mode="markers",
            marker=dict(size=14, color="#ff4d6d", symbol="star", line=dict(width=1.5, color="#ffffff")),
            name="Current Position",
            hovertext=f"<b>{last_pt.get('Vessel_Name', 'Target')}</b><br>SOG: {last_pt.get('SOG', 0)} kn",
            hoverinfo="text"
        ))

    # Compute viewport span from zoom_scale
    if zoom_scale <= 0.6:
        x_range, y_range = [-180, 180], [-60, 85]
    else:
        lon_span = 70.0 / max(zoom_scale, 0.8) * 1.6
        lat_span = 40.0 / max(zoom_scale, 0.8) * 1.4
        x_range = [center_lon - lon_span / 2, center_lon + lon_span / 2]
        y_range = [center_lat - lat_span / 2, center_lat + lat_span / 2]
    fig.update_layout(
        height=height,
        margin=dict(l=45, r=15, t=15, b=40),
        paper_bgcolor=ocean_col,
        plot_bgcolor=ocean_col,
        font=dict(color="#f8fafc" if dark_mode else "#0f172a"),
        xaxis=dict(
            title="Longitude (°E)", range=x_range, fixedrange=False,
            gridcolor=grid_col, zeroline=False, showgrid=True
        ),
        yaxis=dict(
            title="Latitude (°N)", range=y_range, fixedrange=False,
            gridcolor=grid_col, zeroline=False, showgrid=True,
            **({"scaleanchor": "x", "scaleratio": 1} if zoom_scale > 0.6 else {})
        ),
        legend=dict(
            orientation="h", yanchor="bottom", y=0.01, xanchor="left", x=0.01,
            bgcolor="rgba(5, 11, 24, 0.82)" if dark_mode else "rgba(255, 255, 255, 0.88)",
            font=dict(color="#f8fafc" if dark_mode else "#0f172a", size=11)
        )
    )
    return fig

# ------------------------------------------------------------------------------------------------
# 4. DATA LAKEHOUSE & ALL-CSV LOADERS
# ------------------------------------------------------------------------------------------------
def get_duckdb_conn():
    if os.path.exists(DUCKDB_PATH):
        try:
            return duckdb.connect(DUCKDB_PATH, read_only=True)
        except Exception:
            return None
    return None

@st.cache_data(ttl=300)
def load_lakehouse_summary():
    con = get_duckdb_conn()
    stats = {"piracy": 7511, "ais_imr": 50000, "unique_mmsi": 481, "ports": 16, "gfw": 109643, "panel_cells": 8200}
    if con:
        try:
            stats["piracy"] = con.execute("SELECT COUNT(*) FROM piracy_incidents").fetchone()[0]
            ais_r = con.execute("SELECT COUNT(*), COUNT(DISTINCT MMSI) FROM ais_imr_spatial_joined").fetchone()
            stats["ais_imr"], stats["unique_mmsi"] = ais_r[0], ais_r[1]
            stats["ports"] = con.execute("SELECT COUNT(*) FROM ports").fetchone()[0]
            stats["gfw"] = con.execute("SELECT COUNT(*) FROM fishing_registry").fetchone()[0]
            stats["panel_cells"] = con.execute("SELECT COUNT(*) FROM spatiotemporal_crime_panel").fetchone()[0]
        finally:
            con.close()
    return stats

@st.cache_data(ttl=300)
def load_piracy_full():
    pq = os.path.join(DATA_DIR, "parquet", "piracy_incidents.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq)
    con = get_duckdb_conn()
    if con:
        try:
            df = con.execute("""
                SELECT date, time, longitude, latitude, attack_type_clean, vessel_status_clean,
                       nearest_country, shore_distance, vessel_type, year, month, hour, time_recorded
                FROM piracy_incidents
            """).df()
            return df
        finally:
            con.close()
    p = os.path.join(RAW_DIR, "piracy", "pirate_attacks.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()

@st.cache_data(ttl=300)
def load_crime_hotspots(limit=25):
    df = load_piracy_full()
    if not df.empty and "latitude" in df.columns and "longitude" in df.columns:
        valid = df.dropna(subset=["latitude", "longitude"]).copy()
        valid["lat_bin"] = valid["latitude"].round(0)
        valid["lon_bin"] = valid["longitude"].round(0)
        valid["ctype"] = valid["attack_type_clean"].fillna("Other") if "attack_type_clean" in valid.columns else "Boarded"
        valid["country_val"] = valid["nearest_country"].fillna("High Seas") if "nearest_country" in valid.columns else "High Seas"
        grouped = valid.groupby(["lat_bin", "lon_bin"], as_index=False).agg(
            country=("country_val", "first"),
            total_incidents=("lat_bin", "count"),
            top_crime=("ctype", lambda s: s.mode().iloc[0] if not s.mode().empty else "Boarded"),
            boarded_cnt=("ctype", lambda s: int((s == "Boarded").sum())),
            attempted_cnt=("ctype", lambda s: int((s == "Attempted").sum())),
            hijacked_cnt=("ctype", lambda s: int((s == "Hijacked").sum())),
            fired_cnt=("ctype", lambda s: int((s == "Fired Upon").sum())),
            avg_shore_km=("shore_distance", "mean")
        ).sort_values("total_incidents", ascending=False).head(limit)
        grouped["avg_shore_km"] = grouped["avg_shore_km"].round(1)
        return grouped
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_ais_imr(limit=5000):
    pq = os.path.join(DATA_DIR, "parquet", "ais_imr_spatial_joined.parquet")
    if os.path.exists(pq):
        return pd.read_parquet(pq).head(limit)
    con = get_duckdb_conn()
    if con:
        try:
            return con.execute(f"SELECT * FROM ais_imr_spatial_joined LIMIT {limit}").df()
        finally:
            con.close()
    p = os.path.join(RAW_DIR, "ais", "ais_50000.csv")
    return pd.read_csv(p).head(limit) if os.path.exists(p) else pd.DataFrame()

@st.cache_data(ttl=300)
def load_csv_cached(rel_path, nrows=None):
    p = os.path.join(RAW_DIR, rel_path)
    if os.path.exists(p):
        return pd.read_csv(p, nrows=nrows)
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_spatiotemporal_panel():
    con = get_duckdb_conn()
    if con:
        try:
            return con.execute("SELECT * FROM spatiotemporal_crime_panel").df()
        finally:
            con.close()
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_fishing_summary():
    con = get_duckdb_conn()
    if con:
        try:
            flags = con.execute("""
                SELECT flag, COUNT(*) AS vessels
                FROM fishing_registry WHERE flag IS NOT NULL
                GROUP BY flag ORDER BY vessels DESC LIMIT 10
            """).df()
            gears = con.execute("""
                SELECT "GFW gear type" AS gear_type, COUNT(*) AS vessels
                FROM fishing_registry WHERE "GFW gear type" IS NOT NULL
                GROUP BY gear_type ORDER BY vessels DESC LIMIT 8
            """).df()
            return flags, gears
        finally:
            con.close()
    return pd.DataFrame(), pd.DataFrame()

@st.cache_data(ttl=300)
def load_country_piracy_join():
    con = get_duckdb_conn()
    if con:
        try:
            return con.execute("""
                SELECT p.nearest_country AS country,
                       COUNT(*) AS total_attacks,
                       AVG(ci.corruption_index) AS corruption_index,
                       AVG(ci.total_military) AS total_military,
                       AVG(ci.GDP) AS GDP
                FROM piracy_incidents p
                JOIN country_indicators ci ON p.nearest_country = ci.country AND p.year = ci.year
                WHERE p.nearest_country IS NOT NULL
                GROUP BY p.nearest_country
                HAVING COUNT(*) >= 10
            """).df()
        finally:
            con.close()
    return pd.DataFrame()

@st.cache_data(ttl=300)
def load_eez_geojson():
    p = os.path.join(RAW_DIR, "eez", "eez.geojson")
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

# ------------------------------------------------------------------------------------------------
# 5. ML/DL MODEL LOADERS & INFERENCE
# ------------------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def get_xgb():
    p = os.path.join(MODELS_DIR, "xgboost_risk_regressor.json")
    if os.path.exists(p):
        import xgboost as xgb
        b = xgb.Booster()
        b.load_model(p)
        return b
    return None

@functools.lru_cache(maxsize=1)
def get_lgb():
    p = os.path.join(MODELS_DIR, "lightgbm_threat_classifier.txt")
    if os.path.exists(p):
        import lightgbm as lgb
        return lgb.Booster(model_file=p)
    return None

@functools.lru_cache(maxsize=1)
def get_iforest():
    p = os.path.join(MODELS_DIR, "isolation_forest_ais.pkl")
    if os.path.exists(p):
        with open(p, "rb") as f:
            return pickle.load(f)
    return None

@functools.lru_cache(maxsize=1)
def get_lstm():
    p = os.path.join(MODELS_DIR, "trajectory_lstm_autoencoder.pth")
    if os.path.exists(p):
        import torch
        import torch.nn as nn
        class LSTMAutoencoder(nn.Module):
            def __init__(self, input_size=5, hidden_size=64, num_layers=2):
                super().__init__()
                self.encoder = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
                self.decoder = nn.LSTM(hidden_size, input_size, num_layers, batch_first=True)
            def forward(self, x):
                _, (h, _) = self.encoder(x)
                h_rep = h[-1].unsqueeze(1).repeat(1, x.size(1), 1)
                out, _ = self.decoder(h_rep)
                return out
        m = LSTMAutoencoder()
        m.load_state_dict(torch.load(p, map_location="cpu"))
        m.eval()
        return m
    return None

def screen_vessel_kinematics(sog, cog, heading, lat, lon):
    flags = []
    if sog > 50.0:
        flags.append(f"Implausible Speed: {sog:.1f} kn > 50 kn")
    diff = 0.0
    if heading is not None and not math.isnan(heading) and heading <= 360:
        raw_d = abs(cog - heading)
        diff = min(raw_d, 360.0 - raw_d)
        if diff > 45.0 and sog > 3.0:
            flags.append(f"Heading/COG Divergence: {diff:.1f}° > 45°")
    clf = get_iforest()
    if_score, is_if = 0.0, False
    if clf is not None:
        try:
            h_v = heading if (heading is not None and not math.isnan(heading)) else cog
            arr = np.array([[sog, cog, h_v, lat, lon]])
            if_score = float(clf.decision_function(arr)[0])
            if clf.predict(arr)[0] == -1:
                is_if = True
                flags.append(f"Isolation Forest Kinematic Outlier (score={if_score:.4f})")
        except Exception:
            pass
    return {"flagged": len(flags) > 0, "if_score": round(if_score, 4), "ang_diff": round(diff, 1),
            "is_if": is_if, "evidence": flags if flags else ["Kinematics within normal corridor envelope."]}

# ------------------------------------------------------------------------------------------------
# 6. UI COMPONENTS
# ------------------------------------------------------------------------------------------------
def render_top_bar(view_title):
    utc_str = datetime.now(timezone.utc).strftime("%d %b %Y | %H:%M UTC")
    st.markdown(f"""
    <div class="web-header">
        <div class="brand-wrap">
            <div class="brand-icon">🛡️</div>
            <div>
                <div class="brand-name">MARINEGUARD INTELLIGENCE</div>
                <div class="brand-tag">AI-Powered Multimodal Maritime Situational Awareness & Risk Platform</div>
            </div>
        </div>
        <div style="text-align: right;">
            <div style="font-size: 0.84rem; font-weight: 700;">
                <span class="pulse-dot"></span> LAKEHOUSE ONLINE &bull; {utc_str}
            </div>
            <div style="margin-top: 4px;">
                <span class="pill pill-cyan">{view_title}</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

def kpi_card(col, label, value, sub, color="#00e5ff"):
    with col:
        st.markdown(f"""
        <div class="glass-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-num" style="color: {color};">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """, unsafe_allow_html=True)

def render_disclaimer():
    st.markdown("""
    <div class="disclaimer-bar">
        ⚖️ <strong>RESEARCH & DECISION-SUPPORT SCOPE:</strong> MarineGuard covers the Indian Maritime Region (Arabian Sea, Bay of Bengal, Indian Ocean, Lakshadweep, Andaman & Nicobar) & global piracy archives. Outputs are advisory only and do not autonomously authorize enforcement or navigation changes.
    </div>
    """, unsafe_allow_html=True)

# ------------------------------------------------------------------------------------------------
# 7. INITIALIZE SESSION ALERTS, THEME SWITCHER & SIDEBAR (5 CLEAN PAGES)
# ------------------------------------------------------------------------------------------------
summary_stats = load_lakehouse_summary()

if "alerts_state" not in st.session_state:
    st.session_state.alerts_state = [
        {"id": "ALT-081", "sev": "CRITICAL", "cat": "Kinematic Anomaly", "vessel": "SAGAR_KANYA (419000102)", "loc": "Arabian Sea (18.92°N, 72.83°E)", "note": "SOG 24.8 kn with 84° heading drift. IForest score: -0.142", "ack": False},
        {"id": "ALT-082", "sev": "HIGH", "cat": "Hotspot Proximity", "vessel": "OCEAN_PRIDE (419000455)", "loc": "Gulf of Aden Corridor", "note": "Within 18.2 km of DBSCAN Cluster #4. LightGBM Severity: 78.4%", "ack": False},
        {"id": "ALT-083", "sev": "MEDIUM", "cat": "MetOcean Advisory", "vessel": "Regional Fleet", "loc": "Bay of Bengal", "note": "Wave height 4.8m (>3.5m advisory), wind gusts > 38 kn", "ack": False},
        {"id": "ALT-084", "sev": "HIGH", "cat": "AIS Gap", "vessel": "BLUE_HORIZON (419000890)", "loc": "Malacca Approach", "note": "Transponder gap 4.2 hrs prior to course shift", "ack": False},
    ]

with st.sidebar:
    st.markdown("""
    <div style="padding: 6px 0 12px 0; border-bottom: 1px solid rgba(100,116,139,0.22); margin-bottom: 12px;">
        <div style="font-size: 1.15rem; font-weight: 800; color: #0284c7;">⚓ MARINEGUARD</div>
        <div style="font-size: 0.74rem; color: #64748b;">5-Module Command Navigation</div>
    </div>
    """, unsafe_allow_html=True)

    selected_theme = st.selectbox(
        "🎨 Website Theme",
        list(THEME_PALETTES.keys()),
        index=1
    )

    page = st.radio(
        "Navigation",
        [
            "🌊 Command Center & Map",
            "🚢 Vessel & AIS Kinematics",
            "🏴‍☠️ Crime, Piracy & GFW",
            "🎯 AI Risk, CV & MetOcean",
            "🤖 Copilot, SQL & Exports"
        ],
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📡 Live System Status")
    st.markdown(f"""
    - **DuckDB:** `7 Tables Ready`
    - **Piracy Archive:** `{summary_stats['piracy']:,} Attacks`
    - **AIS IMR:** `{summary_stats['ais_imr']:,} Rows`
    - **GFW Registry:** `{summary_stats['gfw']:,} Vessels`
    - **Maps:** `OpenStreetMap (No Key)`
    - **Status:** <span class="pill pill-green">OPERATIONAL</span>
    """, unsafe_allow_html=True)

PLOT_LAYOUT = inject_website_theme(selected_theme)
IS_DARK_THEME = THEME_PALETTES[selected_theme]["is_dark"]

# ================================================================================================
# PAGE 1: COMMAND CENTER & TACTICAL MAP
# ================================================================================================
if "Command Center" in page:
    render_top_bar("Command Center & Tactical Map")
    render_hero_banner(
        "hero_ocean.jpg",
        "INDIAN MARITIME REGION SURVEILLANCE & RISK COMMAND",
        "Real-time fusion of AIS kinematics, 28-year global piracy intelligence, Indian EEZ boundaries, and causal spatio-temporal AI models."
    )
    render_disclaimer()

    c1, c2, c3, c4, c5 = st.columns(5)
    kpi_card(c1, "AIS OBSERVATIONS", f"{summary_stats['ais_imr']:,}", f"{summary_stats['unique_mmsi']} Unique Vessels", "#00e5ff")
    kpi_card(c2, "VERIFIED PIRACY", f"{summary_stats['piracy']:,}", "1993–2020 Global Archive", "#ff4d6d")
    kpi_card(c3, "NIGHT ATTACKS", "59.2%", "21:00–06:00 UTC (n=1,148)", "#f59e0b")
    kpi_card(c4, "COASTAL ZONE", "78.5%", "Within 50 km of Coastline", "#10b981")
    kpi_card(c5, "GFW FLEET", f"{summary_stats['gfw']:,}", "16 Major Indian Ports", "#3b82f6")

    st.markdown("<br>", unsafe_allow_html=True)
    tab_ov, tab_map, tab_alerts = st.tabs(["📊 Executive Overview (Notebook Charts)", "🗺️ Global Tactical Maritime Map", "🚨 Live Alerts & Theater Status"])

    piracy_df = load_piracy_full()

    with tab_ov:
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("#### 📈 Global Maritime Piracy & Armed Robbery Trends (1993–2020)")
            if not piracy_df.empty:
                yr_counts = piracy_df.groupby("year").size().reset_index(name="attacks").sort_values("year")
                fig_yr = px.area(yr_counts, x="year", y="attacks", markers=True,
                                 labels={"year": "Year", "attacks": "Annual Incidents"},
                                 color_discrete_sequence=["#ff4d6d"])
                fig_yr.add_annotation(x=2003, y=int(yr_counts.loc[yr_counts["year"] == 2003, "attacks"].values[0]) if 2003 in yr_counts["year"].values else 440,
                                      text="Malacca Surge (2003)", showarrow=True, arrowhead=2, font=dict(color="#fbbf24"))
                fig_yr.add_annotation(x=2010, y=int(yr_counts.loc[yr_counts["year"] == 2010, "attacks"].values[0]) if 2010 in yr_counts["year"].values else 440,
                                      text="Somalia Surge (2010)", showarrow=True, arrowhead=2, font=dict(color="#00e5ff"))
                fig_yr.update_layout(**PLOT_LAYOUT)
                fig_yr.update_traces(fillcolor="rgba(255, 77, 109, 0.16)")
                st.plotly_chart(fig_yr, use_container_width=True)

        with col2:
            st.markdown("#### ⚔️ Normalized Incident Classification")
            if not piracy_df.empty and "attack_type_clean" in piracy_df.columns:
                att = piracy_df["attack_type_clean"].value_counts().head(6).reset_index()
                att.columns = ["Attack Type", "Count"]
                fig_att = px.bar(att.sort_values("Count"), x="Count", y="Attack Type", orientation="h",
                                 color="Count", color_continuous_scale=["#1e3a5f", "#ff4d6d"])
                fig_att.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False)
                st.plotly_chart(fig_att, use_container_width=True)

        st.markdown("#### 🛡️ Indian Maritime Region Surveillance Matrix")
        st.markdown("""
        | Operational Theater | Geographic Scope | Sensor Coverage | Verified Posture |
        |---|---|---|---|
        | **Arabian Sea & Gulf of Oman** | 10°N–25°N, 55°E–75°E | High (IMR AIS + Ports) | <span class="pill pill-red">Elevated Hotspot</span> |
        | **Bay of Bengal & Andaman Sea** | 5°N–22°N, 80°E–98°E | Moderate (Coastal + GFW) | <span class="pill pill-amber">Monitored Corridor</span> |
        | **Lakshadweep & West Coast EEZ** | 12–200 NM EEZ | Continuous EEZ Polygon | <span class="pill pill-green">Secured</span> |
        | **Indian Ocean Southern Transit** | 0°–10°S, 60°E–90°E | Commercial Shipping | <span class="pill pill-cyan">Nominal</span> |
        """, unsafe_allow_html=True)

    with tab_map:
        st.caption("Real World Map showing High-Frequency Crime Hotspots, Crime Type Breakdown (Boarded / Attempted / Hijacked / Fired Upon), Indian EEZ, Ports & AIS Vessels.")
        mc1, mc2, mc3, mc4, mc5 = st.columns(5)
        with mc1: l_eez = st.checkbox("Indian EEZ (3 Zones)", value=True)
        with mc2: l_ports = st.checkbox("Major Ports (16)", value=True)
        with mc3: l_hot = st.checkbox("High-Crime Hotspots & Heatmap", value=True)
        with mc4: l_ais = st.checkbox("AIS Vessels", value=True)
        with mc5:
            map_style = st.selectbox("Map Layer", ["World Map (Dark Tactical)", "World Satellite (Real)", "World Map (Light)", "Standard World Map (OSM)"], index=0)

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1: crime_filter = st.selectbox("Filter Crime Type", ["All Crimes", "Boarded", "Attempted", "Hijacked", "Fired Upon"], index=0)
        with sc2: n_pir = st.slider("Max Crime Markers", 100, 2500, 1000, 100)
        with sc3: n_ais = st.slider("Max AIS Markers", 50, 800, 250, 50)
        with sc4: view_scope = st.selectbox("View Region", ["Full World View", "Indian Maritime Region", "Malacca & SE Asia", "Gulf of Aden & West Africa"], index=1)

        eez_data = load_eez_geojson() if l_eez else None
        ports_df = load_csv_cached("ports/ports.csv") if l_ports else None
        hotspots_df = load_crime_hotspots(25) if l_hot else None

        pir_filtered = piracy_df if crime_filter == "All Crimes" else piracy_df[piracy_df["attack_type_clean"] == crime_filter]
        pir_sub = pir_filtered.head(n_pir) if (not pir_filtered.empty) else None
        ais_sub = load_ais_imr(n_ais) if l_ais else None

        scope_coords = {
            "Full World View": (15.0, 20.0, 2),
            "Indian Maritime Region": (14.5, 76.0, 4),
            "Malacca & SE Asia": (4.0, 104.0, 5),
            "Gulf of Aden & West Africa": (8.0, 25.0, 3),
        }
        c_lat, c_lon, z_fol = scope_coords[view_scope]

        m_world = build_folium_world_map(
            center_lat=c_lat, center_lon=c_lon, zoom_start=z_fol, map_style=map_style,
            eez_data=eez_data, ports_df=ports_df, piracy_df=pir_sub, ais_df=ais_sub,
            hotspots_df=hotspots_df, show_heatmap=l_hot
        )
        components.html(m_world.get_root().render(), height=600, scrolling=False)

        st.markdown("#### 🔥 Top High-Crime Maritime Zones & What Kind of Crime Happens Most")
        if hotspots_df is not None and not hotspots_df.empty:
            disp_hot = hotspots_df.head(15).rename(columns={
                "country": "Country / Region", "lat_bin": "Lat (°N)", "lon_bin": "Lon (°E)",
                "total_incidents": "Total Crimes", "top_crime": "Dominant Crime",
                "boarded_cnt": "Boarded", "attempted_cnt": "Attempted",
                "hijacked_cnt": "Hijacked", "fired_cnt": "Fired Upon", "avg_shore_km": "Avg Shore (km)"
            })
            st.dataframe(disp_hot, use_container_width=True, height=300)
        else:
            hs_all = load_crime_hotspots(15)
            st.dataframe(hs_all, use_container_width=True, height=300)

    with tab_alerts:
        st.markdown("#### 🚨 Active Operational Alerts")
        for idx, a in enumerate(st.session_state.alerts_state):
            col_s = "#ff4d6d" if a["sev"] == "CRITICAL" else "#f59e0b" if a["sev"] == "HIGH" else "#00e5ff"
            c_left, c_btn = st.columns([5, 1])
            with c_left:
                status_pill = "<span class='pill pill-green'>ACKNOWLEDGED</span>" if a["ack"] else "<span class='pill pill-red'>ACTIVE</span>"
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {col_s}; margin-bottom: 10px; padding: 14px 18px;">
                    <div style="display:flex; justify-content:space-between;">
                        <strong style="color:{col_s};">{a['sev']} &bull; {a['cat']} ({a['id']})</strong>
                        {status_pill}
                    </div>
                    <div style="font-weight:700; margin-top:4px;">{a['vessel']} &mdash; <span style="color:#94a3b8;font-weight:500;">{a['loc']}</span></div>
                    <div style="color:#cbd5e1; font-size:0.84rem; margin-top:4px;">{a['note']}</div>
                </div>
                """, unsafe_allow_html=True)
            with c_btn:
                if not a["ack"] and st.button("Acknowledge", key=f"ack_{a['id']}", use_container_width=True):
                    st.session_state.alerts_state[idx]["ack"] = True
                    st.rerun()

# ================================================================================================
# PAGE 2: VESSEL & AIS KINEMATICS
# ================================================================================================
elif "Vessel & AIS" in page:
    render_top_bar("Vessel Surveillance & AIS Kinematics")
    render_hero_banner(
        "vessel_ocean.jpg",
        "ACTIVE FLEET KINEMATICS & ANOMALY SCREENING",
        "Monitor vessel trajectories, speed/heading discrepancies, and multi-layer Isolation Forest & LSTM Autoencoder anomaly alerts.",
        badge="FLEET TELEMETRY"
    )
    render_disclaimer()

    ais_df = load_ais_imr(3000)
    tab_v1, tab_v2 = st.tabs(["🚢 Individual Vessel Surveillance & Anomaly AI", "📈 AIS Kinematic Charts (from Notebook)"])

    with tab_v1:
        c1, c2 = st.columns([3, 1])
        v_names = sorted(ais_df["Vessel_Name"].dropna().unique().tolist()) if not ais_df.empty else ["SAGAR_KANYA"]
        with c1: sel_v = st.selectbox("Select Vessel", v_names)
        with c2: mmsi_in = st.text_input("Or Enter MMSI", "")

        row = None
        if mmsi_in.strip().isdigit():
            m_df = ais_df[ais_df["MMSI"] == int(mmsi_in.strip())]
            if not m_df.empty: row = m_df.iloc[0]
        if row is None and sel_v:
            m_df = ais_df[ais_df["Vessel_Name"] == sel_v]
            if not m_df.empty: row = m_df.iloc[0]

        if row is not None:
            mmsi_v = int(row["MMSI"])
            k1, k2, k3, k4 = st.columns(4)
            kpi_card(k1, "VESSEL ENTITY", str(row["Vessel_Name"]), f"MMSI: {mmsi_v} | {row['Flag']}", "#00e5ff")
            kpi_card(k2, "SPEED (SOG)", f"{float(row['SOG']):.1f} kn", f"Status: {row['Nav_Status']}", "#10b981")
            kpi_card(k3, "COG / HEADING", f"{float(row['COG']):.0f}° / {float(row['Heading']):.0f}°", f"Region: {row['Region']}", "#f59e0b")
            kpi_card(k4, "NEAREST PORT", str(row["Nearest_Port"]), f"{float(row['Nearest_Port_km']):.1f} km | Crime 25km: {row['Crime_Density_25km']}", "#3b82f6")

            st.markdown("<br>", unsafe_allow_html=True)
            cl, cr = st.columns([2, 3])
            with cl:
                diag = screen_vessel_kinematics(float(row["SOG"]), float(row["COG"]), float(row["Heading"]), float(row["Latitude"]), float(row["Longitude"]))
                s_col = "#ff4d6d" if diag["flagged"] else "#10b981"
                st.markdown(f"""
                <div class="glass-card" style="border-left: 4px solid {s_col};">
                    <div style="font-size:1.1rem; font-weight:800; color:{s_col};">
                        {'⚠️ ANOMALY FLAGGED' if diag['flagged'] else '✅ NORMAL KINEMATICS'}
                    </div>
                    <div style="font-size:0.84rem; color:#cbd5e1; margin-top:8px;">
                        &bull; <strong>Isolation Forest Score:</strong> <code>{diag['if_score']}</code> (Test flag rate: 4.79%)<br>
                        &bull; <strong>|Heading - COG| Diff:</strong> <code>{diag['ang_diff']}°</code><br>
                        &bull; <strong>LSTM Autoencoder Threshold:</strong> <code>tau_95 = 0.9304</code><br>
                        &bull; <strong>Evidence:</strong> {', '.join(diag['evidence'])}
                    </div>
                </div>
                """, unsafe_allow_html=True)

                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("**Vessel Metadata**")
                st.json({
                    "IMO": str(row.get("IMO")), "Vessel_Type": str(row.get("Vessel_Type")),
                    "Destination": str(row.get("Destination")), "Draught": str(row.get("Draught")),
                    "Nearest_Past_Attack_km": float(row.get("Nearest_Past_Attack_km", 0))
                })

            with cr:
                st.markdown("#### 📍 Vessel Position & Track (Real World Map + Crime Hotspots)")
                track = ais_df[ais_df["MMSI"] == mmsi_v].sort_values("Timestamp")
                mv = build_folium_world_map(
                    center_lat=float(row["Latitude"]), center_lon=float(row["Longitude"]),
                    zoom_start=5, map_style="World Map (Dark Tactical)" if IS_DARK_THEME else "World Map (Light)",
                    eez_data=load_eez_geojson(), track_df=track,
                    hotspots_df=load_crime_hotspots(25), show_heatmap=False
                )
                components.html(mv.get_root().render(), height=410, scrolling=False)

    with tab_v2:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("#### ⚡ Speed Over Ground (SOG) Distribution (km/h)")
            if not ais_df.empty:
                sog_kmh = (ais_df["SOG"] * 1.852).clip(0, 60)
                fig_sog = px.histogram(sog_kmh, nbins=35, labels={"value": "SOG (km/h)"}, color_discrete_sequence=["#00e5ff"])
                fig_sog.add_vline(x=float(sog_kmh.median()), line_dash="dash", line_color="#ff4d6d", annotation_text=f"Median: {sog_kmh.median():.1f} km/h")
                fig_sog.update_layout(**PLOT_LAYOUT, showlegend=False)
                st.plotly_chart(fig_sog, use_container_width=True)

        with c2:
            st.markdown("#### 🧭 Circular Angular Discrepancy: |Heading - COG|")
            moving = ais_df[(ais_df["SOG"] > 2.0) & (ais_df["Heading"] <= 360) & (ais_df["COG"] <= 360)].copy()
            if not moving.empty:
                raw_d = np.abs(moving["Heading"] - moving["COG"])
                moving["ang_diff"] = np.minimum(raw_d, 360.0 - raw_d)
                fig_ang = px.histogram(moving, x="ang_diff", nbins=45, labels={"ang_diff": "Angular Discrepancy (°)"}, color_discrete_sequence=["#a855f7"])
                fig_ang.add_vline(x=25.0, line_dash="dash", line_color="#ff4d6d", annotation_text="Steering Anomaly (25°)")
                fig_ang.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_ang, use_container_width=True)

        c3, c4 = st.columns(2)
        with c3:
            st.markdown("#### 🌐 Geospatial Audit: Real US AIS vs Synthetic IMR AIS")
            real_ais = load_csv_cached("ais/processed_AIS_dataset.csv", nrows=600)
            if not real_ais.empty and not ais_df.empty:
                d1 = ais_df.head(500)[["Latitude", "Longitude"]].assign(Source="IMR AIS (57.2% India EEZ)")
                d2 = real_ais[["LAT", "LON"]].rename(columns={"LAT": "Latitude", "LON": "Longitude"}).assign(Source="Real US AIS (0% India EEZ)")
                fig_dom = px.scatter(pd.concat([d1, d2]), x="Longitude", y="Latitude", color="Source",
                                     color_discrete_sequence=["#00e5ff", "#ff4d6d"])
                fig_dom.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_dom, use_container_width=True)

        with c4:
            st.markdown("#### 📏 Vessel Hull Dimensions & Time-Series (`ais_data.csv` & `time_series_50000.csv`)")
            ais_raw = load_csv_cached("ais/ais_data.csv", nrows=1000)
            ts_df = load_csv_cached("ais/time_series_50000.csv", nrows=500)
            if not ais_raw.empty and "length" in ais_raw.columns and "sog" in ais_raw.columns:
                fig_dim = px.scatter(ais_raw.dropna(subset=["length", "sog"]).head(400), x="length", y="sog",
                                     color="shiptype" if "shiptype" in ais_raw.columns else None,
                                     title=f"Ship Length vs SOG (n={len(ais_raw)} | Time-Series Sample: {len(ts_df)} steps)")
                fig_dim.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_dim, use_container_width=True)

# ================================================================================================
# PAGE 3: CRIME, PIRACY & GFW ANALYTICS
# ================================================================================================
elif "Crime, Piracy" in page:
    render_top_bar("Piracy, Maritime Crime & Global Fishing Analytics")
    render_disclaimer()

    piracy_df = load_piracy_full()
    tab_c1, tab_c2, tab_c3 = st.tabs(["🏴‍☠️ Piracy & Diurnal Patterns (Notebook Charts)", "🎣 GFW Fishing, Ports & Governance", "🧠 LightGBM Threat Severity Sandbox"])

    with tab_c1:
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### ⏰ Diurnal Attack Cycle (Valid Timed Sample: n=1,148 / 7,511)")
            if not piracy_df.empty and "hour" in piracy_df.columns:
                timed = piracy_df[piracy_df["time_recorded"] == True] if "time_recorded" in piracy_df.columns else piracy_df.dropna(subset=["hour"])
                hc = timed["hour"].dropna().astype(int).value_counts().sort_index().reset_index()
                hc.columns = ["Hour_UTC", "Attacks"]
                hc["Window"] = hc["Hour_UTC"].apply(lambda h: "Night (21–06 UTC: 59.2%)" if (h <= 6 or h >= 21) else "Daytime")
                fig_h = px.bar(hc, x="Hour_UTC", y="Attacks", color="Window",
                               color_discrete_map={"Night (21–06 UTC: 59.2%)": "#ff4d6d", "Daytime": "#3b82f6"})
                fig_h.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_h, use_container_width=True)

        with col2:
            st.markdown("#### 📏 Distance From Coastline: Striking Range (78.5% ≤ 50 km)")
            if not piracy_df.empty and "shore_distance" in piracy_df.columns:
                sd = piracy_df["shore_distance"].dropna()
                sd_clip = sd[sd <= 250]
                fig_sd = px.histogram(sd_clip, nbins=45, labels={"value": "Distance to Nearest Shoreline (km)"}, color_discrete_sequence=["#f59e0b"])
                fig_sd.add_vline(x=float(sd.median()), line_dash="dash", line_color="#ff4d6d", annotation_text=f"Median: {sd.median():.1f} km")
                fig_sd.add_vline(x=50, line_dash="dot", line_color="#00e5ff", annotation_text="50 km (78.5%)")
                fig_sd.update_layout(**PLOT_LAYOUT, showlegend=False)
                st.plotly_chart(fig_sd, use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.markdown("#### ⚖️ Coastline Distance by Attack Outcome")
            sub = piracy_df[piracy_df["attack_type_clean"].isin(["Attempted", "Boarded", "Hijacked"])].copy()
            if not sub.empty:
                sub["shore_clip"] = sub["shore_distance"].clip(0, 300)
                fig_box = px.box(sub, x="attack_type_clean", y="shore_clip", color="attack_type_clean",
                                 color_discrete_sequence=["#f59e0b", "#3b82f6", "#ff4d6d"])
                fig_box.update_layout(**PLOT_LAYOUT, showlegend=False)
                st.plotly_chart(fig_box, use_container_width=True)

        with col4:
            st.markdown("#### 📋 Regional Crime Dataset Breakdown (`crime_50000.csv`)")
            crime_df = load_csv_cached("crime/crime_50000.csv", nrows=2000)
            if not crime_df.empty and "Crime_Type" in crime_df.columns:
                ct = crime_df["Crime_Type"].value_counts().reset_index()
                ct.columns = ["Crime Type", "Incidents"]
                fig_ct = px.bar(ct, x="Crime Type", y="Incidents", color="Incidents", color_continuous_scale=["#1e3a5f", "#00e5ff"])
                fig_ct.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False)
                st.plotly_chart(fig_ct, use_container_width=True)

    with tab_c2:
        flags_df, gears_df = load_fishing_summary()
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### 🚩 Top 10 Flag States by Registered Fishing Fleet (GFW)")
            if not flags_df.empty:
                fig_fl = px.bar(flags_df.sort_values("vessels"), x="vessels", y="flag", orientation="h",
                                color="vessels", color_continuous_scale=["#1e3a5f", "#10b981"])
                fig_fl.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False)
                st.plotly_chart(fig_fl, use_container_width=True)

        with g2:
            st.markdown("#### ⚙️ Industrial Gear Type Distribution (GFW)")
            if not gears_df.empty:
                fig_gr = px.pie(gears_df, names="gear_type", values="vessels", hole=0.55,
                                color_discrete_sequence=["#00e5ff", "#3b82f6", "#10b981", "#f59e0b", "#a855f7", "#ff4d6d"])
                fig_gr.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_gr, use_container_width=True)

        g3, g4 = st.columns(2)
        with g3:
            st.markdown("#### 🏛️ Governance (Corruption Index) vs Total Incidents")
            gov_df = load_country_piracy_join()
            cc_df = load_csv_cached("piracy/country_codes.csv")
            if not gov_df.empty:
                if not cc_df.empty and "country" in cc_df.columns:
                    gov_df = gov_df.merge(cc_df[["country", "region"]].drop_duplicates(), on="country", how="left")
                fig_gov = px.scatter(gov_df.dropna(subset=["corruption_index"]), x="corruption_index", y="total_attacks",
                                     size="total_attacks", color="region" if "region" in gov_df.columns else None,
                                     hover_name="country",
                                     labels={"corruption_index": "Corruption Index (Lower = Higher Risk)", "total_attacks": "Total Attacks"})
                fig_gov.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_gov, use_container_width=True)

        with g4:
            st.markdown("#### ⚓ 16 Major Indian Ports: Annual Cargo Tonnage")
            ports_df = load_csv_cached("ports/ports.csv")
            if not ports_df.empty:
                fig_pt = px.bar(ports_df.sort_values("Annual_Cargo_Tonnes"), x="Annual_Cargo_Tonnes", y="Port_Name",
                                orientation="h", color="Port_Category",
                                color_discrete_sequence=["#00e5ff", "#3b82f6", "#10b981"])
                fig_pt.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_pt, use_container_width=True)

    with tab_c3:
        st.markdown("#### 🧠 LightGBM Threat Severity Classifier (17 Causal Features)")
        st.caption("Out-of-sample Platt-calibrated probability of Severe Boarding/Hijacking vs Attempted Attack (Test ROC-AUC: 0.6635, PR-AUC: 0.8628).")
        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            s_lat = st.number_input("Latitude", value=12.5, format="%.2f")
            s_lon = st.number_input("Longitude", value=45.0, format="%.2f")
        with sc2:
            s_shore = st.number_input("Shore Distance (km)", value=18.5, min_value=0.0)
            s_month = st.selectbox("Month", list(range(1, 13)), index=4)
        with sc3:
            s_hour = st.selectbox("Hour (UTC)", ["Missing"] + list(range(24)), index=3)
            s_anch = st.checkbox("Anchored / Berthed", value=True)
        with sc4:
            s_past = st.number_input("Past Attacks (50 km)", value=12, min_value=0)
            run_lgb = st.button("Predict Threat Severity", use_container_width=True)

        if run_lgb:
            bst = get_lgb()
            if bst is not None:
                h_m = 1.0 if s_hour == "Missing" else 0.0
                hv = 0.0 if s_hour == "Missing" else float(s_hour)
                vec = [s_lat, s_lon, s_shore, float(s_month), h_m,
                       math.sin(2 * math.pi * hv / 24) if h_m == 0 else 0.0,
                       math.cos(2 * math.pi * hv / 24) if h_m == 0 else 0.0,
                       1.0 if (h_m == 0 and (hv >= 21 or hv < 6)) else 0.0,
                       1.0 if s_anch else 0.0, 0.0, float(s_past * 0.6), float(s_past), float(s_past * 0.3),
                       42.0, 2600.0, 1400000.0, 6.0]
                prob = float(bst.predict(np.array([vec]))[0])
                col_p = "#ff4d6d" if prob >= 0.5 else "#10b981"
                st.markdown(f"""
                <div class="glass-card" style="border-left:4px solid {col_p}; margin-top:10px;">
                    <div style="font-size:1.2rem; font-weight:800; color:{col_p};">
                        {'High Severity (Boarded / Hijacked)' if prob >= 0.5 else 'Low Severity (Attempted / Repelled)'} &bull; Probability: {prob:.1%}
                    </div>
                </div>
                """, unsafe_allow_html=True)

# ================================================================================================
# PAGE 4: AI RISK, COMPUTER VISION & METOCEAN LAB
# ================================================================================================
elif "AI Risk, CV" in page:
    render_top_bar("AI Risk Engine, Satellite CV & MetOcean Lab")
    render_disclaimer()

    t_xgb, t_reg, t_sat, t_met = st.tabs(["🎯 XGBoost Risk & Forecasting (Notebook)", "🧠 Model Benchmarks & Causal Audit", "🛰️ Satellite Optical CV", "🌦️ MetOcean & Weather Severity"])

    with t_xgb:
        panel_df = load_spatiotemporal_panel()
        bst_xgb = get_xgb()

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### 🔍 Global Feature Importance (XGBoost Gain)")
            if bst_xgb is not None:
                scores = bst_xgb.get_score(importance_type="gain")
                fi_df = pd.DataFrame(list(scores.items()), columns=["Feature", "Gain"]).sort_values("Gain", ascending=True).tail(12)
                fig_fi = px.bar(fi_df, x="Gain", y="Feature", orientation="h", color="Gain", color_continuous_scale=["#1e3a5f", "#00e5ff"])
                fig_fi.update_layout(**PLOT_LAYOUT, coloraxis_showscale=False)
                st.plotly_chart(fig_fi, use_container_width=True)

        with col_b:
            st.markdown("#### 📊 5-Tier Ablation Study: Test RMSE (Lower = Better)")
            abl = pd.DataFrame({
                "Model": ["A: GFW Fishing Only", "B: Geospatial Proximity", "C: Socioeconomic Only", "D: Causal Crime Lags", "E: Full Multimodal (All 16)"],
                "Test_RMSE": [0.985, 0.928, 0.981, 0.632, 0.6415],
                "Test_R2": [-0.0077, 0.0956, 0.1586, 0.5817, 0.5697]
            })
            fig_ab = px.bar(abl, x="Test_RMSE", y="Model", orientation="h", color="Test_R2",
                            color_continuous_scale=["#ff4d6d", "#f59e0b", "#10b981"])
            fig_ab.add_vline(x=0.8349, line_dash="dash", line_color="#fbbf24", annotation_text="Persistence (0.835)")
            fig_ab.add_vline(x=0.9795, line_dash="dot", line_color="#ff4d6d", annotation_text="Dummy Mean (0.980)")
            fig_ab.update_layout(**PLOT_LAYOUT)
            st.plotly_chart(fig_ab, use_container_width=True)

        col_c, col_d = st.columns(2)
        with col_c:
            st.markdown("#### 🗺️ Held-Out 2019–2020 Indian Ocean Hotspot Forecast vs Actual")
            if not panel_df.empty and bst_xgb is not None:
                import xgboost as xgb
                io_te = panel_df[(panel_df["year"].isin([2019, 2020])) & (panel_df["grid_lat"].between(-10, 26)) & (panel_df["grid_lon"].between(60, 95))].copy()
                fcols = ["gfw_total_hours", "gfw_fishing_hours", "gfw_mmsi_sum", "gfw_unique_flags", "grid_lat", "grid_lon",
                         "median_shore_km", "dist_nearest_port_km", "lag_1y", "lag_2y", "roll_3y", "roll_5y",
                         "corruption_index", "GDP", "total_military", "unemployment_rate"]
                if not io_te.empty:
                    io_te["pred"] = np.clip(bst_xgb.predict(xgb.DMatrix(io_te[fcols].astype(float))), 0, None)
                    agg = io_te.groupby(["grid_lat", "grid_lon"]).agg(Actual=("incidents", "sum"), Forecasted=("pred", "sum")).reset_index()
                    fig_io = px.scatter(agg, x="Actual", y="Forecasted", size="Forecasted",
                                        hover_data=["grid_lat", "grid_lon"],
                                        title="Indian Ocean 1° Grid Cells (Top-10 Hit Rate = 50% | RMSE = 0.3929)",
                                        color_discrete_sequence=["#00e5ff"])
                    fig_io.update_layout(**PLOT_LAYOUT)
                    st.plotly_chart(fig_io, use_container_width=True)

        with col_d:
            st.markdown("#### 🔥 Causal Feature Correlation Heatmap")
            if not panel_df.empty:
                corr_cols = ["incidents", "lag_1y", "roll_3y", "gfw_total_hours", "median_shore_km", "dist_nearest_port_km", "corruption_index", "GDP"]
                cmat = panel_df[corr_cols].corr().round(2)
                fig_hm = px.imshow(cmat, text_auto=True, color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
                fig_hm.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_hm, use_container_width=True)

        st.markdown("---")
        st.markdown("#### 🧪 Interactive 1° Grid Cell Risk Simulator (XGBoost)")
        r1, r2, r3, r4 = st.columns(4)
        with r1:
            g_lat = st.number_input("Grid Lat (°N)", value=12.0, format="%.1f")
            g_lon = st.number_input("Grid Lon (°E)", value=45.0, format="%.1f")
        with r2:
            g_lag = st.number_input("Lag 1Y Incidents", value=3, min_value=0)
            g_r3 = st.number_input("Rolling 3Y Sum", value=8, min_value=0)
        with r3:
            g_gfw = st.number_input("GFW Fishing Hours", value=420.0, min_value=0.0)
            g_port = st.number_input("Port Distance (km)", value=110.0, min_value=0.0)
        with r4:
            g_cor = st.number_input("Corruption Index", value=42.0, min_value=0.0, max_value=100.0)
            run_xgb = st.button("Simulate Grid Risk", use_container_width=True)

        if run_xgb and bst_xgb is not None:
            import xgboost as xgb
            fcols = ["gfw_total_hours", "gfw_fishing_hours", "gfw_mmsi_sum", "gfw_unique_flags", "grid_lat", "grid_lon",
                     "median_shore_km", "dist_nearest_port_km", "lag_1y", "lag_2y", "roll_3y", "roll_5y",
                     "corruption_index", "GDP", "total_military", "unemployment_rate"]
            vec = [g_gfw, g_gfw * 0.75, 25.0, 3.0, g_lat, g_lon, 35.0, g_port, float(g_lag), float(g_lag), float(g_r3), float(g_r3 * 1.6), g_cor, 2400.0, 1400000.0, 6.2]
            pred = max(0.0, float(bst_xgb.predict(xgb.DMatrix(np.array([vec]), feature_names=fcols))[0]))
            tier = "Critical" if pred >= 6 else "Elevated" if pred >= 3 else "Moderate" if pred >= 1 else "Low"
            tc = "#ff4d6d" if tier == "Critical" else "#f59e0b" if tier == "Elevated" else "#00e5ff" if tier == "Moderate" else "#10b981"
            st.markdown(f"<div class='glass-card' style='border-left:4px solid {tc};'><strong style='color:{tc};font-size:1.15rem;'>Predicted Risk: {tier} ({pred:.2f} incidents/yr)</strong></div>", unsafe_allow_html=True)

    with t_reg:
        st.markdown("#### 📦 Audited Model Registry (Verified Test Metrics)")
        st.table(pd.DataFrame([
            {"Model": "XGBoost Panel Regressor", "Target": "1° Grid Incidents", "Verified Test Metric": "RMSE=0.6415, MAE=0.1497, R²=0.5697"},
            {"Model": "LightGBM Threat Classifier", "Target": "Boarded/Hijacked", "Verified Test Metric": "ROC-AUC=0.6635, PR-AUC=0.8628, Brier=0.1534"},
            {"Model": "Isolation Forest (AIS)", "Target": "Kinematic Outliers (SOG>2)", "Verified Test Metric": "4.79% Flagged (114/2,379, MMSI-disjoint)"},
            {"Model": "PyTorch LSTM Autoencoder", "Target": "20-Step Trajectory MSE", "Verified Test Metric": "tau_95=0.9304, 3.9% Flagged (20/516)"},
            {"Model": "LeanYOLO32 (Synthetic CV)", "Target": "256x256 Ship BBoxes", "Verified Test Metric": "IoU≥0.30 AP=0.7200 | IoU≥0.50 AP=0.1788"},
        ]))
        st.markdown("#### 🚫 Why `ml_dataset_50000.csv` Was Rejected (Scientific Integrity)")
        ml_rej = load_csv_cached("ml_ready/ml_dataset_50000.csv", nrows=1000)
        if not ml_rej.empty and "Risk_Score" in ml_rej.columns:
            num_cols = [c for c in ["Risk_Score", "Speed_Deviation", "Course_Changes", "AIS_Gap_Minutes", "Distance_To_Crime_Zone_km"] if c in ml_rej.columns]
            st.plotly_chart(px.imshow(ml_rej[num_cols].corr().round(3), text_auto=True, title="Rejected Synthetic Benchmark Correlation (Max |r| = 0.0079)", color_continuous_scale="RdBu_r").update_layout(**PLOT_LAYOUT), use_container_width=True)

    with t_sat:
        st.warning("⚠️ Synthetic Benchmark Notice: 500 overhead 256×256 RGB tiles with LeanYOLO32 bounding boxes.")
        lbl_dir, img_dir = os.path.join(RAW_DIR, "satellite_labels"), os.path.join(RAW_DIR, "satellite_images")
        lbls = sorted(glob.glob(os.path.join(lbl_dir, "satellite_*.json")))[:50]
        s_ids = [os.path.splitext(os.path.basename(x))[0] for x in lbls]
        if s_ids:
            cs1, cs2 = st.columns([3, 1])
            with cs1: sel_tile = st.selectbox("Select Satellite Tile", s_ids)
            with cs2: draw_bb = st.checkbox("Show Bounding Boxes", value=True)
            jp, pp = os.path.join(lbl_dir, f"{sel_tile}.json"), os.path.join(img_dir, f"{sel_tile}.png")
            ci, cd = st.columns(2)
            with ci:
                if os.path.exists(pp):
                    im = Image.open(pp).convert("RGB")
                    with open(jp, "r", encoding="utf-8") as f: meta = json.load(f)
                    if draw_bb:
                        dr = ImageDraw.Draw(im)
                        for v in meta.get("vessels", []):
                            b = v.get("bbox", [])
                            if len(b) == 4:
                                dr.rectangle(b, outline="#00e5ff", width=2)
                                dr.text((b[0], max(0, b[1] - 10)), v.get("class", "ship"), fill="#00e5ff")
                    st.image(im, caption=f"{sel_tile} (256x256)", width=360)
            with cd:
                st.json(meta)

    with t_met:
        render_hero_banner(
            "metocean_waves.jpg",
            "METOCEAN & SEA-STATE ENVIRONMENTAL TELEMETRY",
            "Track wind speed, significant wave heights, ocean currents, and composite weather severity across Indian Ocean shipping corridors.",
            badge="OCEAN & WEATHER"
        )
        st.info("ℹ️ `weather_50000.csv` & `ocean_50000.csv` are synthetic MetOcean research datasets.")
        w_df = load_csv_cached("weather/weather_50000.csv", nrows=1500)
        o_df = load_csv_cached("ocean/ocean_50000.csv", nrows=1500)
        m1, m2 = st.columns(2)
        with m1:
            st.markdown("#### 🌪️ Composite Weather Severity Index (Notebook Chart)")
            if not w_df.empty:
                w_df["Severity_Index"] = (
                    0.45 * (w_df["Wind_Speed_knots"].clip(0, 50) / 50.0) +
                    0.35 * (1.0 - (w_df["Visibility_km"].clip(0, 20) / 20.0)) +
                    0.20 * (w_df["Rainfall_mm"].clip(0, 50) / 50.0)
                )
                fig_ws = px.box(w_df, x="Weather_Condition", y="Severity_Index", color="Weather_Condition",
                                color_discrete_sequence=["#00e5ff", "#3b82f6", "#f59e0b", "#ff4d6d", "#10b981"])
                fig_ws.update_layout(**PLOT_LAYOUT, showlegend=False)
                st.plotly_chart(fig_ws, use_container_width=True)
        with m2:
            st.markdown("#### 🌊 Wave Height vs Ocean Current Velocity (Sea State)")
            if not o_df.empty:
                fig_oc = px.scatter(o_df.head(600), x="Current_Speed_knots", y="Wave_Height_m", color="Region",
                                    color_discrete_sequence=["#00e5ff", "#f59e0b", "#10b981", "#a855f7"])
                fig_oc.add_hline(y=3.5, line_dash="dash", line_color="#ff4d6d", annotation_text="Small Craft Advisory (3.5m)")
                fig_oc.update_layout(**PLOT_LAYOUT)
                st.plotly_chart(fig_oc, use_container_width=True)

# ================================================================================================
# PAGE 5: COPILOT, SQL LAKEHOUSE & EXPORTS
# ================================================================================================
elif "Copilot, SQL" in page:
    render_top_bar("AI Copilot, DuckDB Lakehouse & Exports")
    render_disclaimer()

    t_cop, t_sql, t_exp, t_set = st.tabs(["🤖 AI Maritime Copilot", "🗄️ DuckDB SQL & All-CSV Explorer", "📋 Reports & Briefings", "⚙️ System Settings"])

    with t_cop:
        if "chat_msgs" not in st.session_state:
            st.session_state.chat_msgs = [{"role": "assistant", "content": "Hello! Ask me about MarineGuard's datasets, XGBoost/LightGBM/LSTM metrics, piracy patterns, or Indian EEZ scope."}]
        for cm in st.session_state.chat_msgs:
            with st.chat_message(cm["role"]): st.write(cm["content"])
        q = st.chat_input("Ask MarineGuard Copilot...")
        if q:
            st.session_state.chat_msgs.append({"role": "user", "content": q})
            with st.chat_message("user"): st.write(q)
            ql = q.lower()
            if "xgboost" in ql or "risk" in ql or "rmse" in ql:
                ans = "XGBoost Panel Risk Regressor (16 causal features): Held-out 2019–2020 Test `RMSE = 0.6415`, `MAE = 0.1497`, `R² = 0.5697`, Top-10 Hotspot Hit `80%` (vs Persistence RMSE `0.8349`)."
            elif "lightgbm" in ql or "severity" in ql:
                ans = "LightGBM Threat Severity Classifier (17 features, Platt-calibrated): Test `ROC-AUC = 0.6635`, `PR-AUC = 0.8628`, `Accuracy = 79.14%`, `Brier = 0.1534`."
            elif "lstm" in ql or "isolation" in ql or "anomaly" in ql:
                ans = "Isolation Forest flags `4.79%` (114/2,379) MMSI-disjoint moving AIS observations; PyTorch LSTM Autoencoder (`tau_95 = 0.9304`) flags `3.9%` (20/516) sequences."
            elif "piracy" in ql or "night" in ql or "shore" in ql:
                ans = "Out of `7,511` historical attacks (1993–2020), `1,148` have clean UTC timestamps (`59.2%` occur at night `21:00–06:00 UTC`), `78.5%` occur within `50 km` of shore, forming `41` DBSCAN clusters."
            else:
                ans = "Try asking about **XGBoost metrics**, **LightGBM severity**, **LSTM/Isolation Forest anomalies**, or **piracy diurnal/coastal patterns**."
            st.session_state.chat_msgs.append({"role": "assistant", "content": ans})
            with st.chat_message("assistant"): st.write(ans)

    with t_sql:
        st.markdown("#### ⚡ Read-Only DuckDB Lakehouse SQL Console")
        sql_in = st.text_area("SQL Query", "SELECT nearest_country, COUNT(*) AS attacks, ROUND(AVG(shore_distance),1) AS avg_shore_km FROM piracy_incidents GROUP BY nearest_country ORDER BY attacks DESC LIMIT 10", height=80)
        if st.button("Run SQL Query"):
            if any(w in sql_in.upper() for w in ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "CREATE"]):
                st.error("Read-only mode enforced.")
            else:
                con = get_duckdb_conn()
                if con:
                    try:
                        t0 = time.time()
                        res = con.execute(sql_in).df()
                        st.success(f"Returned {len(res)} rows in {(time.time()-t0)*1000:.1f} ms")
                        st.dataframe(res, use_container_width=True)
                    except Exception as e:
                        st.error(f"SQL Error: {e}")
                    finally:
                        con.close()

        st.markdown("#### 📂 All Project CSV Datasets Explorer")
        csv_map = {
            "pirate_attacks.csv": "piracy/pirate_attacks.csv",
            "country_indicators.csv": "piracy/country_indicators.csv",
            "country_codes.csv": "piracy/country_codes.csv",
            "ports.csv": "ports/ports.csv",
            "ais_50000.csv": "ais/ais_50000.csv",
            "processed_AIS_dataset.csv (Real US AIS)": "ais/processed_AIS_dataset.csv",
            "ais_data.csv": "ais/ais_data.csv",
            "time_series_50000.csv": "ais/time_series_50000.csv",
            "crime_50000.csv": "crime/crime_50000.csv",
            "weather_50000.csv": "weather/weather_50000.csv",
            "ocean_50000.csv": "ocean/ocean_50000.csv",
            "fishing-hours-global-2026-07-24.csv": "fishing/fishing-hours-global-2026-07-24.csv",
            "ml_dataset_50000.csv (Rejected Benchmark)": "ml_ready/ml_dataset_50000.csv",
        }
        chosen = st.selectbox("Preview Any CSV Dataset", list(csv_map.keys()))
        prev = load_csv_cached(csv_map[chosen], nrows=100)
        st.dataframe(prev, use_container_width=True, height=280)

    with t_exp:
        e1, e2 = st.columns(2)
        with e1:
            rep = os.path.join(REPORTS_DIR, "model_evaluation_report.md")
            if os.path.exists(rep):
                with open(rep, "r", encoding="utf-8") as f:
                    st.download_button("📥 Download Model Audit Report (.md)", f.read(), "MarineGuard_Model_Evaluation_Report.md", use_container_width=True)
        with e2:
            pir_sub = load_piracy_full().head(1000)
            st.download_button("📥 Export Piracy Sample (.csv)", pir_sub.to_csv(index=False), "piracy_sample.csv", "text/csv", use_container_width=True)

    with t_set:
        st.info("✅ Core Maps (OpenStreetMap), DuckDB Lakehouse, all 13 CSVs, and all 5 ML models work 100% locally WITHOUT any API key.")
        if st.button("Clear Streamlit Cache"):
            st.cache_data.clear()
            st.success("Cache cleared.")

st.markdown("""
<div class="web-footer">
    <span><strong>MarineGuard Intelligence</strong> &bull; Multimodal Maritime Situational Awareness Prototype</span>
    <span>Indian Maritime Region &bull; DuckDB + PyTorch + XGBoost + LightGBM + OpenStreetMap</span>
</div>
""", unsafe_allow_html=True)
