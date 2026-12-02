
import requests


WEATHER_API_URL = "https://api.open-meteo.com/v1/forecast"


def get_current_weather(latitude, longitude):
    """
    Fetch current weather using latitude and longitude.

    Returns:
        dict containing:
        temperature
        humidity
        rainfall
        latitude
        longitude
        time
    """

    try:
        latitude = float(latitude)
        longitude = float(longitude)
    except (TypeError, ValueError):
        raise ValueError("Latitude and longitude must be valid numbers.")

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": "temperature_2m,relative_humidity_2m,rain",
        "timezone": "auto"
    }

    response = requests.get(
        WEATHER_API_URL,
        params=params,
        timeout=10
    )

    response.raise_for_status()

    data = response.json()

    if "current" not in data:
        raise RuntimeError("Weather API did not return current weather data.")

    current = data["current"]

    temperature = current.get("temperature_2m")
    humidity = current.get("relative_humidity_2m")
    rainfall = current.get("rain")

    if temperature is None or humidity is None or rainfall is None:
        raise RuntimeError("Incomplete weather data received from API.")

    return {
        "temperature": float(temperature),
        "humidity": float(humidity),
        "rainfall": float(rainfall),
        "latitude": data.get("latitude", latitude),
        "longitude": data.get("longitude", longitude),
        "time": current.get("time")
    }


if __name__ == "__main__":
    # Test coordinates only.
    # The final frontend will provide the user's coordinates.
    weather = get_current_weather(12.2958, 76.6394)

    print("=" * 60)
    print("CURRENT WEATHER TEST")
    print("=" * 60)
    print(f"Temperature : {weather['temperature']} °C")
    print(f"Humidity    : {weather['humidity']} %")
    print(f"Rainfall    : {weather['rainfall']} mm")
    print(f"Time        : {weather['time']}")
    print("=" * 60)

