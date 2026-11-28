"""
Smart-Air Delhi — minimal AQI dashboard backend.

Run:
    pip install fastapi uvicorn pandas scikit-learn
    uvicorn app:app --reload
Then open http://127.0.0.1:8000

Reads `delhi-weather-aqi-2025.csv` (same folder), trains a simple
Linear Regression on past daily AQI to forecast the next 3 days, and
serves everything the dashboard (index.html) needs from one JSON endpoint.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from sklearn.linear_model import LinearRegression

BASE_DIR = Path(__file__).parent
CSV_PATH = BASE_DIR / "delhi-weather-aqi-2025.csv"
LAGS = 3            # model uses the previous 3 days of AQI as features
FORECAST_DAYS = 3   # how many days ahead we forecast

# ---------------------------------------------------------------------------
# 1. Load the CSV and map its columns to standard names
# ---------------------------------------------------------------------------
# Different datasets name columns differently, so we accept common aliases.
# Names are compared after lower-casing and stripping non-alphanumerics,
# e.g. "PM2.5 (µg/m³)" -> "pm25gm3" starts with "pm25".
COLUMN_ALIASES = {
    "date": ["datetime", "date", "timestamp", "time", "day"],
    "clock": ["timeist", "time", "hour"],  # optional separate time-of-day column
    "station": ["station", "stationname", "location", "site", "area", "city"],
    "lat": ["latitude", "lat"],
    "lon": ["longitude", "lon", "lng", "long"],
    "aqi": ["aqi", "airqualityindex"],
    "pm25": ["pm25", "pm2_5"],
    "pm10": ["pm10"],
    "temp": ["temperature", "temp", "tempc", "tavg"],
    "humidity": ["humidity", "relativehumidity", "rh"],
    "wind": ["windspeed", "wind", "wspd"],
}

# Fallback coordinates for well-known Delhi monitoring stations, used only
# when the CSV has station names but no latitude/longitude columns.
KNOWN_STATIONS = {
    "anand vihar": (28.6469, 77.3160), "ito": (28.6286, 77.2410),
    "rk puram": (28.5633, 77.1869), "punjabi bagh": (28.6740, 77.1310),
    "dwarka": (28.5921, 77.0460), "rohini": (28.7325, 77.1199),
    "okhla": (28.5308, 77.2713), "mandir marg": (28.6364, 77.2011),
    "jahangirpuri": (28.7328, 77.1706), "bawana": (28.7762, 77.0511),
    "lodhi road": (28.5918, 77.2273), "wazirpur": (28.6998, 77.1655),
    "narela": (28.8228, 77.1018), "ashok vihar": (28.6956, 77.1820),
    "nehru nagar": (28.5678, 77.2505), "mundka": (28.6847, 77.0766),
    "vivek vihar": (28.6723, 77.3152), "pusa": (28.6396, 77.1463),
}
DELHI_CENTER = (28.6139, 77.2090)


def _norm(name: str) -> str:
    """Lower-case and strip everything except letters/digits."""
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def load_data() -> pd.DataFrame:
    """Read the CSV and rename recognised columns to standard names."""
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Put delhi-weather-aqi-2025.csv next to app.py ({CSV_PATH})")

    df = pd.read_csv(CSV_PATH)
    rename = {}
    for std, aliases in COLUMN_ALIASES.items():
        keys = [_norm(a) for a in aliases]
        free = [c for c in df.columns if c not in rename]
        # Exact name match first, then "starts with" (handles unit suffixes).
        match = next((c for c in free if _norm(c) in keys), None) or \
            next((c for c in free if any(_norm(c).startswith(k) for k in keys)), None)
        if match:
            rename[match] = std
    df = df.rename(columns=rename)

    if "aqi" not in df or "date" not in df:
        raise ValueError(f"CSV needs at least a date and an AQI column. Found: {list(df.columns)}")

    # The Kaggle file stores date (DD/MM/YYYY) and time (H:MM) in separate
    # columns, so join them before parsing. dayfirst=True reads 05/01 as 5 Jan.
    if "clock" in df:
        df["date"] = df["date"].astype(str) + " " + df["clock"].astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce", dayfirst=True)
    for col in ["lat", "lon", "aqi", "pm25", "pm10", "temp", "humidity", "wind"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["date", "aqi"]).sort_values("date")

    # Some APIs report AQI as a 1–5 level instead of the Indian 0–500 scale.
    # If so, rebuild the CPCB AQI from PM2.5 / PM10 (max of the sub-indices).
    if df["aqi"].max() <= 10 and "pm25" in df:
        scale = [0, 50, 100, 200, 300, 400, 500]
        aqi = np.interp(df["pm25"].fillna(0), [0, 30, 60, 90, 120, 250, 500], scale)
        if "pm10" in df:
            aqi = np.maximum(aqi, np.interp(df["pm10"].fillna(0), [0, 50, 100, 250, 350, 430, 600], scale))
        df["aqi"] = aqi

    if "station" not in df:
        df["station"] = "Delhi"

    # Fill missing coordinates from the known-station table (or city centre).
    if "lat" not in df or "lon" not in df:
        def lookup(name):
            key = str(name).lower()
            for known, coords in KNOWN_STATIONS.items():
                if known in key:
                    return coords
            return DELHI_CENTER
        coords = df["station"].map(lookup)
        df["lat"] = coords.map(lambda c: c[0])
        df["lon"] = coords.map(lambda c: c[1])
    return df


# ---------------------------------------------------------------------------
# 2. Forecast model: Linear Regression on lagged daily AQI
# ---------------------------------------------------------------------------
def train_forecast(df: pd.DataFrame) -> dict:
    """
    Average AQI per day across all stations, then learn
        AQI(today) ≈ a*AQI(t-1) + b*AQI(t-2) + c*AQI(t-3) + d
    Train on the first 80% of days, test on the last 20%, then roll the
    model forward recursively for the next 3 days.
    """
    daily = df.set_index("date")["aqi"].resample("D").mean().interpolate().dropna()
    frame = pd.DataFrame({"aqi": daily})
    for i in range(1, LAGS + 1):
        frame[f"lag{i}"] = frame["aqi"].shift(i)
    frame = frame.dropna()
    if len(frame) < 10:
        raise ValueError("Need at least ~2 weeks of daily data to train the model.")

    features = [f"lag{i}" for i in range(1, LAGS + 1)]
    split = int(len(frame) * 0.8)
    train, test = frame.iloc[:split], frame.iloc[split:]

    model = LinearRegression().fit(train[features], train["aqi"])
    predicted = model.predict(test[features])

    # Accuracy = 100% − mean absolute percentage error (floored at 0).
    mape = (abs(test["aqi"] - predicted) / test["aqi"].clip(lower=1)).mean() * 100
    accuracy = max(0.0, 100 - mape)

    # Recursive 3-day forecast: each prediction becomes the next day's lag1.
    history = list(daily.iloc[-LAGS:][::-1])  # [t-1, t-2, t-3]
    last_day = daily.index[-1]
    forecast = []
    for step in range(1, FORECAST_DAYS + 1):
        x = pd.DataFrame([history[:LAGS]], columns=features)
        value = float(max(0, model.predict(x)[0]))
        forecast.append({"date": (last_day + pd.Timedelta(days=step)).strftime("%Y-%m-%d"),
                         "aqi": round(value), "category": aqi_category(value)})
        history.insert(0, value)

    return {
        "accuracy": round(accuracy, 1),
        "chart": {
            "labels": [d.strftime("%Y-%m-%d") for d in test.index] + [f["date"] for f in forecast],
            "actual": [round(v) for v in test["aqi"]] + [None] * FORECAST_DAYS,
            "predicted": [round(v) for v in predicted] + [f["aqi"] for f in forecast],
        },
        "forecast": forecast,
        "current_aqi": round(float(daily.iloc[-1])),
    }


# ---------------------------------------------------------------------------
# 3. Helpers: AQI category, hotspots, routes, safest time, role alerts
# ---------------------------------------------------------------------------
def aqi_category(aqi: float) -> str:
    """Indian CPCB AQI bands."""
    for limit, label in [(50, "Good"), (100, "Satisfactory"), (200, "Moderate"),
                         (300, "Poor"), (400, "Very Poor")]:
        if aqi <= limit:
            return label
    return "Severe"


def station_hotspots(df: pd.DataFrame) -> list:
    """Average each station's readings over its most recent 7 days."""
    recent = df[df["date"] >= df["date"].max() - pd.Timedelta(days=7)]
    cols = [c for c in ["lat", "lon", "aqi", "pm25", "pm10", "temp", "humidity", "wind"] if c in recent]
    grouped = recent.groupby("station")[cols].mean().dropna(subset=["lat", "lon"]).reset_index()
    spots = []
    for _, row in grouped.sort_values("aqi", ascending=False).iterrows():
        spot = {"station": row["station"], "category": aqi_category(row["aqi"])}
        spot.update({c: round(float(row[c]), 4 if c in ("lat", "lon") else 1) for c in cols if pd.notna(row[c])})
        spots.append(spot)
    return spots


def commute_routes(spots: list) -> dict:
    """
    Demo commute between two fixed points (Connaught Place -> Saket).
    Red route detours past the two most polluted stations; green route
    passes the two cleanest. Exposure = average AQI of stations passed.
    """
    start = {"name": "Connaught Place", "lat": 28.6315, "lon": 77.2167}
    end = {"name": "Saket", "lat": 28.5245, "lon": 77.2066}
    worst, best = spots[:2], spots[-2:][::-1]

    def build(via):
        path = [[start["lat"], start["lon"]]] + [[s["lat"], s["lon"]] for s in via] + [[end["lat"], end["lon"]]]
        exposure = round(sum(s["aqi"] for s in via) / max(len(via), 1))
        return {"path": path, "via": [s["station"] for s in via], "avg_aqi": exposure}

    return {"start": start, "end": end, "red": build(worst), "green": build(best)}


def safest_window(df: pd.DataFrame) -> dict:
    """
    Find the 3-hour block with the lowest average AQI by hour of day.
    If the CSV has no time-of-day info, fall back to the typical Delhi
    pattern (afternoon, when the mixing layer is highest).
    """
    hours = df["date"].dt.hour
    if hours.nunique() < 6:
        return {"start": "13:00", "end": "16:00", "avg_aqi": None, "source": "typical Delhi pattern"}
    hourly = df.groupby(hours)["aqi"].mean().reindex(range(24)).interpolate().bfill()
    # Append hours 0-1 so windows can wrap past midnight; after dropping the
    # first 2 NaNs, position i is the mean of hours i, i+1, i+2.
    rolling = pd.concat([hourly, hourly.iloc[:2]]).rolling(3).mean().iloc[2:]
    start = int(rolling.values.argmin())
    return {"start": f"{start:02d}:00", "end": f"{(start + 3) % 24:02d}:00",
            "avg_aqi": round(float(rolling.min())), "source": "hourly averages from CSV"}


# Practical advice for each role at each severity level.
ROLE_ALERTS = {
    "Resident": {
        "low": ["Air is acceptable — outdoor exercise is fine.", "Ventilate your home in the safe window."],
        "mid": ["Limit long outdoor workouts; prefer the safe window.", "Sensitive groups should wear N95 outdoors.",
                "Use the green commute route."],
        "high": ["Avoid outdoor exercise entirely.", "Wear an N95 mask if you must go out.",
                 "Keep windows closed and run an air purifier."],
    },
    "School": {
        "low": ["Outdoor sports and assemblies can proceed normally."],
        "mid": ["Shorten outdoor PE; move assemblies indoors.", "Watch asthmatic students closely.",
                "Schedule recess inside the safe window."],
        "high": ["Cancel all outdoor activities.", "Consider hybrid / online classes (GRAP Stage III+).",
                 "Keep classroom windows shut; run purifiers."],
    },
    "Hospital": {
        "low": ["Normal operations."],
        "mid": ["Expect a rise in respiratory OPD visits.", "Stock nebulisers and inhalers."],
        "high": ["Activate respiratory surge protocol.", "Increase ER staffing for asthma/COPD cases.",
                 "Issue pollution advisories to discharged cardiac/respiratory patients."],
    },
    "Municipal": {
        "low": ["Routine monitoring; maintain dust control at sites."],
        "mid": ["Deploy water sprinklers on arterial roads.", "Inspect construction sites for dust norms.",
                "Crack down on open waste burning."],
        "high": ["Enforce GRAP: halt construction & demolition.", "Deploy anti-smog guns at hotspots.",
                 "Restrict heavy diesel vehicles; boost public transport."],
    },
}


def alerts_for(role: str, aqi: float) -> dict:
    level = "low" if aqi <= 100 else "mid" if aqi <= 200 else "high"
    return {"role": role, "aqi": round(aqi), "category": aqi_category(aqi),
            "level": level, "alerts": ROLE_ALERTS[role][level]}


# ---------------------------------------------------------------------------
# 4. API — everything is computed once at startup (CSV is static)
# ---------------------------------------------------------------------------
app = FastAPI(title="Smart-Air Delhi")
DATA = load_data()
MODEL = train_forecast(DATA)
SPOTS = station_hotspots(DATA)


@app.get("/")
def index():
    """Serve the dashboard page."""
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/dashboard")
def dashboard():
    """All dashboard data in one call."""
    return {
        "current_aqi": MODEL["current_aqi"],
        "current_category": aqi_category(MODEL["current_aqi"]),
        "accuracy": MODEL["accuracy"],
        "forecast": MODEL["forecast"],
        "chart": MODEL["chart"],
        "hotspots": SPOTS,
        "routes": commute_routes(SPOTS),
        "safest_window": safest_window(DATA),
        "roles": list(ROLE_ALERTS),
        "data_range": [DATA["date"].min().strftime("%Y-%m-%d"), DATA["date"].max().strftime("%Y-%m-%d")],
    }


@app.get("/api/alerts")
def alerts(role: str = "Resident"):
    """Role-specific alerts, based on the worst of today's and forecast AQI."""
    if role not in ROLE_ALERTS:
        raise HTTPException(400, f"role must be one of {list(ROLE_ALERTS)}")
    worst = max([MODEL["current_aqi"]] + [f["aqi"] for f in MODEL["forecast"]])
    return alerts_for(role, worst)
