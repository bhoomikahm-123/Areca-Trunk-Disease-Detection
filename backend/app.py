#app.py
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from predictor import predict
from weather import get_current_weather

# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FRONTEND_DIR = PROJECT_ROOT / "frontend"
UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------
# FLASK APP
# ---------------------------------------------------------

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


ALLOWED_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------

def allowed_file(filename):
    return (
        filename
        and Path(filename).suffix.lower() in ALLOWED_EXTENSIONS
    )


# ---------------------------------------------------------
# FRONTEND
# ---------------------------------------------------------

@app.route("/")
def home():
    return send_from_directory(
        FRONTEND_DIR,
        "index.html"
    )


@app.route("/style.css")
def style():
    return send_from_directory(
        FRONTEND_DIR,
        "style.css"
    )


@app.route("/script.js")
def script():
    return send_from_directory(
        FRONTEND_DIR,
        "script.js"
    )


# ---------------------------------------------------------
# API STATUS
# ---------------------------------------------------------

@app.route("/api/status", methods=["GET"])
def api_status():
    return jsonify({
        "status": "success",
        "message": "Arecanut Disease Detection API is running.",
        "endpoints": {
            "prediction": "/predict",
            "weather": "/weather"
        }
    })


# ---------------------------------------------------------
# WEATHER API
# ---------------------------------------------------------

@app.route("/weather", methods=["GET"])
def weather():

    try:
        latitude = request.args.get("latitude")
        longitude = request.args.get("longitude")

        if latitude is None or longitude is None:
            return jsonify({
                "status": "error",
                "message": "Latitude and longitude are required."
            }), 400

        latitude = float(latitude)
        longitude = float(longitude)

        if not -90 <= latitude <= 90:
            return jsonify({
                "status": "error",
                "message": "Invalid latitude."
            }), 400

        if not -180 <= longitude <= 180:
            return jsonify({
                "status": "error",
                "message": "Invalid longitude."
            }), 400

        weather_data = get_current_weather(
            latitude,
            longitude
        )

        return jsonify({
            "status": "success",
            "weather": weather_data
        })

    except ValueError:
        return jsonify({
            "status": "error",
            "message": "Latitude and longitude must be numeric."
        }), 400

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500


# ---------------------------------------------------------
# DISEASE PREDICTION API
# ---------------------------------------------------------

@app.route("/predict", methods=["POST"])
def prediction():

    image_path = None

    try:
        if "image" not in request.files:
            return jsonify({
                "status": "error",
                "message": "No image was uploaded."
            }), 400

        image = request.files["image"]

        if image.filename == "":
            return jsonify({
                "status": "error",
                "message": "No image was selected."
            }), 400

        if not allowed_file(image.filename):
            return jsonify({
                "status": "error",
                "message": (
                    "Unsupported image format. "
                    "Use JPG, JPEG, PNG, BMP, or WEBP."
                )
            }), 400

        temperature = request.form.get("temperature")
        humidity = request.form.get("humidity")
        rainfall = request.form.get("rainfall")

        if (
            temperature is None
            or humidity is None
            or rainfall is None
        ):
            return jsonify({
                "status": "error",
                "message": (
                    "Temperature, humidity, and rainfall "
                    "are required."
                )
            }), 400

        temperature = float(temperature)
        humidity = float(humidity)
        rainfall = float(rainfall)

        if not 0 <= humidity <= 100:
            return jsonify({
                "status": "error",
                "message": "Humidity must be between 0 and 100."
            }), 400

        # Use a controlled filename.
        filename = (
            "uploaded_arecanut"
            + Path(image.filename).suffix.lower()
        )

        image_path = UPLOAD_DIR / filename

        image.save(image_path)

        result = predict(
            image_path=str(image_path),
            temperature=temperature,
            humidity=humidity,
            rainfall=rainfall
        )

        return jsonify({
            "status": "success",
            "prediction": {
                "class": result["predicted_class"],
                "class_index": result["predicted_index"],
                "confidence": result["confidence"],
                "probabilities": result["probabilities"]
            },
            "environment": {
                "temperature": result["temperature"],
                "humidity": result["humidity"],
                "rainfall": result["rainfall"]
            }
        })

    except ValueError:
        return jsonify({
            "status": "error",
            "message": (
                "Temperature, humidity, and rainfall "
                "must be numeric."
            )
        }), 400

    except Exception as e:
        return jsonify({
            "status": "error",
            "message": str(e)
        }), 500

    finally:
        if image_path is not None:
            try:
                if image_path.exists():
                    image_path.unlink()
            except Exception:
                pass


# ---------------------------------------------------------
# ERROR HANDLERS
# ---------------------------------------------------------

@app.errorhandler(413)
def file_too_large(error):
    return jsonify({
        "status": "error",
        "message": "Image file is too large. Maximum size is 10 MB."
    }), 413


# ---------------------------------------------------------
# RUN SERVER
# ---------------------------------------------------------

if __name__ == "__main__":
    print("=" * 70)
    print("ARECANUT DISEASE DETECTION SYSTEM")
    print("=" * 70)
    print("Frontend : http://127.0.0.1:5000/")
    print("API      : http://127.0.0.1:5000/api/status")
    print("Weather  : http://127.0.0.1:5000/weather")
    print("Predict  : http://127.0.0.1:5000/predict")
    print("=" * 70)

    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
