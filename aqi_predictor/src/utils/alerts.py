"""
src/utils/alerts.py
-------------------
Checks AQI predictions and returns human-readable alert messages
for hazardous air quality levels.
"""

from config.settings import AQI_CATEGORIES, HAZARDOUS_THRESHOLD
from src.utils.logger import logger


def get_aqi_category(aqi: float) -> tuple[str, str]:
    """Return (category_name, hex_colour) for a given AQI value."""
    for (low, high), (name, colour) in AQI_CATEGORIES.items():
        if low <= aqi <= high:
            return name, colour
    return "Hazardous", "#7e0023"


def check_alerts(predictions: dict[str, float]) -> list[dict]:
    """
    Check a dict of {date_str: aqi_value} predictions for hazardous levels.

    Returns a list of alert dicts:
        {"date": str, "aqi": float, "category": str, "colour": str, "message": str}
    """
    alerts = []
    for date_str, aqi_value in predictions.items():
        category, colour = get_aqi_category(aqi_value)
        if aqi_value > HAZARDOUS_THRESHOLD:
            msg = (
                f"⚠️  AQI Alert for {date_str}: {aqi_value:.0f} ({category}). "
                "Avoid prolonged outdoor activities."
            )
            logger.warning(msg)
            alerts.append({
                "date": date_str,
                "aqi": aqi_value,
                "category": category,
                "colour": colour,
                "message": msg,
            })
    return alerts


def format_aqi_badge(aqi: float) -> str:
    """Return a short coloured description string for display."""
    category, _ = get_aqi_category(aqi)
    return f"{aqi:.0f} — {category}"
