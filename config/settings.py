"""Global configuration and constants for SlopeSense."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATASETS_DIR = DATA_DIR / "datasets"
MAPS_DIR = DATA_DIR / "satellite_style_maps"
DOCS_DIR = DATA_DIR / "documentation"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

DISPLACEMENT_CSV = DATASETS_DIR / "sindri_demonstration_displacement.csv"
ENVIRONMENT_CSV = DATASETS_DIR / "sindri_demonstration_environment.csv"
ML_RECORDS_CSV = DATASETS_DIR / "multimodal_ml_training_records.csv.gz"
METADATA_JSON = DOCS_DIR / "metadata.json"
PREVIEW_MONTAGE = DATA_DIR / "preview_montage.jpg"

PROVENANCE_LABEL = "SIMULATED DEMONSTRATION DATA"
PROVENANCE_BANNER_TEXT = (
    "SIMULATED DEMONSTRATION DATA — Generated displacement grids, environmental records, "
    "and ML experiments for demonstration only. Not real Sentinel-1 InSAR measurements or "
    "validated landslide predictions."
)

# Design system tokens (from THEME.md)
COLORS = {
    "midnight_navy": "#0B1220",
    "deep_navy": "#111C2E",
    "panel_navy": "#172438",
    "scientific_blue": "#2589D8",
    "electric_cyan": "#42C6D9",
    "white": "#FFFFFF",
    "off_white": "#F4F7FA",
    "slate": "#64748B",
    "border": "#DCE4EC",
    "gold": "#D6A84F",
    "risk_stable": "#28A66A",
    "risk_watch": "#E9BB43",
    "risk_elevated": "#ED8735",
    "risk_critical": "#D74747",
}

# Scientific displacement colorscale: Dark blue -> Cyan -> Green -> Yellow -> Orange/Red
DISPLACEMENT_COLORSCALE = [
    [0.0, "#0A2463"],
    [0.2, "#1E6FD9"],
    [0.4, "#42C6D9"],
    [0.6, "#28A66A"],
    [0.8, "#E9BB43"],
    [0.92, "#ED8735"],
    [1.0, "#D74747"],
]

FEATURE_COLUMNS = [
    "disp_lag1_cm",
    "disp_lag2_cm",
    "disp_lag3_cm",
    "velocity_lag1_cm_12d",
    "velocity_lag2_cm_12d",
    "acceleration_cm_12d2",
    "rainfall_12d_mm",
    "rainfall_30d_mm",
    "temperature_c",
    "soil_moisture_pct",
    "elevation_m",
    "slope_deg",
    "aspect_deg",
    "coherence",
]

TARGET_COLUMN = "target_next_interval_cm"

FEATURE_LABELS = {
    "disp_lag1_cm": "Previous Displacement (t)",
    "disp_lag2_cm": "Lagged Displacement (t-1)",
    "disp_lag3_cm": "Lagged Displacement (t-2)",
    "velocity_lag1_cm_12d": "Recent Velocity (cm/12d)",
    "velocity_lag2_cm_12d": "Prior Velocity (cm/12d)",
    "acceleration_cm_12d2": "Acceleration (cm/12d²)",
    "rainfall_12d_mm": "12-Day Rainfall (mm)",
    "rainfall_30d_mm": "30-Day Rolling Rainfall (mm)",
    "temperature_c": "Temperature (°C)",
    "soil_moisture_pct": "Soil Moisture (%)",
    "elevation_m": "Elevation (m)",
    "slope_deg": "Slope (deg)",
    "aspect_deg": "Aspect (deg)",
    "coherence": "Coherence",
}

PAGES = [
    ("Overview", "🏠"),
    ("Geospatial Map", "🗺️"),
    ("3D Terrain & Movement", "🏔️"),
    ("Displacement Analysis", "📊"),
    ("Cross-Section", "📐"),
    ("Hotspots", "🎯"),
    ("AI Forecast", "🤖"),
    ("Real Sensor Forecast", "📡"),
    ("Rain & Temp Prediction Lab", "🌩️"),
    ("What-If Scenarios", "🎛️"),
    ("Prediction & Alerts", "⚠️"),
    ("Visualization Gallery", "🖼️"),
]
