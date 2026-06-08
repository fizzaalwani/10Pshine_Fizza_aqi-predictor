"""
src/feature_pipeline/fetch_data.py
-----------------------------------
Fetches raw AQI + meteorological data from:
  1. AQICN   — real-time AQI + pollutants (PM2.5, PM10, O3, NO2, SO2, CO)
  2. OpenWeatherMap — temperature, humidity, wind speed, pressure

Both APIs have free tiers. Sign up at:
  - https://aqicn.org/api/
  - https://openweathermap.org/api
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

import requests

from config.settings import (
    AQICN_API_KEY,
    CITY_LAT,
    CITY_LON,
    CITY_NAME,
    OPENWEATHER_API_KEY,
)
from src.utils.logger import logger


# ── AQICN ──────────────────────────────────────────────────────────────────

def fetch_aqicn(city: str = CITY_NAME) -> dict:
    """
    Fetch current AQI and pollutant concentrations from AQICN.

    Returns a flat dict with keys:
        aqi, pm25, pm10, o3, no2, so2, co, timestamp
    """
    url = f"https://api.waqi.info/feed/{city}/?token={AQICN_API_KEY}"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        if data.get("status") != "ok":
            logger.error(f"AQICN API error: {data.get('data')}")
            return {}

        raw = data["data"]
        iaqi = raw.get("iaqi", {})

        result = {
            "aqi":       float(raw.get("aqi", 0)),
            "pm25":      float(iaqi.get("pm25", {}).get("v", 0)),
            "pm10":      float(iaqi.get("pm10", {}).get("v", 0)),
            "o3":        float(iaqi.get("o3",   {}).get("v", 0)),
            "no2":       float(iaqi.get("no2",  {}).get("v", 0)),
            "so2":       float(iaqi.get("so2",  {}).get("v", 0)),
            "co":        float(iaqi.get("co",   {}).get("v", 0)),
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        logger.info(f"AQICN → AQI={result['aqi']}, PM2.5={result['pm25']}")
        return result

    except requests.RequestException as exc:
        logger.error(f"AQICN request failed: {exc}")
        return {}


# ── OpenWeatherMap ──────────────────────────────────────────────────────────

def fetch_openweather(lat: float = CITY_LAT, lon: float = CITY_LON) -> dict:
    """
    Fetch current weather conditions from OpenWeatherMap.

    Returns a flat dict with keys:
        temperature, humidity, wind_speed, wind_deg, pressure,
        clouds, weather_main, timestamp
    """
    url = (
        "https://api.openweathermap.org/data/2.5/weather"
        f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}&units=metric"
    )
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()

        result = {
            "temperature":   data["main"]["temp"],
            "humidity":      data["main"]["humidity"],
            "wind_speed":    data["wind"]["speed"],
            "wind_deg":      data["wind"].get("deg", 0),
            "pressure":      data["main"]["pressure"],
            "clouds":        data["clouds"]["all"],
            "weather_main":  data["weather"][0]["main"],
            "timestamp":     datetime.now(timezone.utc).isoformat(),
        }
        logger.info(
            f"OpenWeather → temp={result['temperature']}°C, "
            f"humidity={result['humidity']}%"
        )
        return result

    except requests.RequestException as exc:
        logger.error(f"OpenWeather request failed: {exc}")
        return {}


# ── OpenWeatherMap Air Pollution (backup / cross-check) ────────────────────

def fetch_openweather_air_pollution(
    lat: float = CITY_LAT, lon: float = CITY_LON
) -> dict:
    """
    Fetch air pollution data from OpenWeatherMap Air Pollution API.
    Useful as a fallback or cross-check against AQICN.
    """
    url = (
        "https://api.openweathermap.org/data/2.5/air_pollution"
        f"?lat={lat}&lon={lon}&appid={OPENWEATHER_API_KEY}"
    )
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        comp = data["list"][0]["components"]

        return {
            "ow_aqi":  data["list"][0]["main"]["aqi"],  # 1-5 scale
            "ow_pm25": comp.get("pm2_5", 0),
            "ow_pm10": comp.get("pm10", 0),
            "ow_no2":  comp.get("no2", 0),
            "ow_o3":   comp.get("o3", 0),
            "ow_so2":  comp.get("so2", 0),
            "ow_co":   comp.get("co", 0),
        }
    except requests.RequestException as exc:
        logger.warning(f"OW air pollution request failed: {exc}")
        return {}


# ── Historical AQICN (for backfill) ────────────────────────────────────────

def fetch_aqicn_historical(city: str = CITY_NAME, date: str | None = None) -> dict:
    """
    Attempt to fetch historical AQI data for a specific date.
    AQICN's free API doesn't support arbitrary history, so this
    wraps the current endpoint. For real historical backfill you'll
    need OpenWeatherMap's historical API (paid) or a saved cache.

    `date` format: 'YYYY-MM-DD'
    """
    # For the free tier, fall back to current data with a date override
    data = fetch_aqicn(city)
    if date and data:
        data["timestamp"] = f"{date}T12:00:00+00:00"
    return data


def fetch_all(city: str = CITY_NAME, lat: float = CITY_LAT,
              lon: float = CITY_LON) -> dict:
    """
    Convenience function: fetch from all sources and merge into one dict.
    """
    aqicn_data   = fetch_aqicn(city)
    weather_data = fetch_openweather(lat, lon)
    ow_air_data  = fetch_openweather_air_pollution(lat, lon)

    merged = {**aqicn_data, **weather_data, **ow_air_data}
    return merged


if __name__ == "__main__":
    raw = fetch_all()
    import json
    print(json.dumps(raw, indent=2))
