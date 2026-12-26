import os
import joblib
import pandas as pd

from flask import Flask, render_template, request, jsonify
from dotenv import dotenv_values

from ai_explanation import explain_prediction


# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_PATH = os.path.join(
    BASE_DIR, "dataset", "ppa_dataset.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
ENV_PATH = os.path.join(BASE_DIR, ".env")

app = Flask(__name__)

power_model = None
delay_model = None
area_model = None
feature_columns = None


# ==========================================
# LOAD ML MODELS
# ==========================================

def load_models():

    global power_model
    global delay_model
    global area_model
    global feature_columns

    model_files = {
        "power": os.path.join(MODEL_DIR, "power_model.pkl"),
        "delay": os.path.join(MODEL_DIR, "delay_model.pkl"),
        "area": os.path.join(MODEL_DIR, "area_model.pkl"),
        "features": os.path.join(MODEL_DIR, "feature_columns.pkl")
    }

    try:

        for name, path in model_files.items():
            if not os.path.exists(path):
                raise FileNotFoundError(
                    f"Missing {name} model file: {path}"
                )

        power_model = joblib.load(model_files["power"])
        delay_model = joblib.load(model_files["delay"])
        area_model = joblib.load(model_files["area"])
        feature_columns = joblib.load(model_files["features"])

        print("All ML models loaded successfully!")

    except Exception as error:

        power_model = None
        delay_model = None
        area_model = None
        feature_columns = None

        app.logger.exception("ML model loading failed: %s", error)


# ==========================================
# DATASET LOADER
# ==========================================

def get_dataset():

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError("PPA dataset not found.")

    df = pd.read_csv(DATASET_PATH)

    df.columns = df.columns.str.strip()

    required_columns = [
        "Category",
        "Circuit_Name",
        "Gate_Count",
        "Bit_Width"
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            "Missing dataset columns: " + ", ".join(missing)
        )

    df["Category"] = df["Category"].astype("string").str.strip()
    df["Circuit_Name"] = (
        df["Circuit_Name"].astype("string").str.strip()
    )

    return df


# ==========================================
# GEMINI API KEY CONFIGURATION
# ==========================================

def get_gemini_settings():

    # Render environment variables have priority.
    # Local .env is used when running on laptop.

    local_settings = dotenv_values(ENV_PATH)

    api_key = (
        os.environ.get("GEMINI_API_KEY")
        or local_settings.get("GEMINI_API_KEY")
        or ""
    )

    model_name = (
        os.environ.get("GEMINI_MODEL")
        or local_settings.get("GEMINI_MODEL")
        or "gemini-3.5-flash-lite"
    )

    return str(api_key).strip(), str(model_name).strip()


# ==========================================
# GEMINI DETAILED EXPLANATION
# ==========================================

def generate_gemini_explanation(
    category, circuit, power, delay, area
):

    api_key, model_name = get_gemini_settings()

    if not api_key:
        raise ValueError(
            "Gemini API key missing. Check Render Environment Variables."
        )

    try:

        # Import only when Gemini is requested.
        from google import genai

        client = genai.Client(api_key=api_key)

        prompt = f"""
You are an expert Digital VLSI design assistant.

Explain this selected digital VLSI circuit
for a final-year Electronics and Communication
Engineering student.

Circuit Category: {category}
Circuit Name: {circuit}

Machine Learning PPA Predictions:

Power: {power} mW
Delay: {delay} ns
Area: {area} um2

Write a detailed technical explanation using
the following headings:

1. Introduction to the selected circuit
2. Working principle
3. Power analysis
4. Performance and delay analysis
5. Area analysis
6. Advantages
7. Disadvantages
8. Applications
9. PPA optimization techniques
10. Overall conclusion

Use simple student-friendly English.

IMPORTANT:
- Explain the given predicted values.
- Do not invent hardware measurements.
- Clearly state that these values are ML estimates.
- Do not claim that physical synthesis measurements
  were performed.
"""

        response = client.models.generate_content(
            model=model_name,
            contents=prompt
        )

        explanation = getattr(response, "text", None)

        if not explanation:
            raise RuntimeError("Gemini returned an empty response.")

        return explanation

    except Exception as error:

        app.logger.exception("Gemini API request failed")

        raise RuntimeError(
            "Gemini explanation failed: " + str(error)
        )


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# GET CIRCUIT CATEGORIES AND NAMES
# ==========================================

@app.route("/api/circuits", methods=["GET"])
def get_circuits():

    try:

        df = get_dataset()

        result = {}

        categories = sorted(
            df["Category"].dropna().unique().tolist()
        )

        for category in categories:

            circuits = (
                df.loc[
                    df["Category"] == category,
                    "Circuit_Name"
                ]
                .dropna()
                .unique()
                .tolist()
            )

            result[category] = sorted(circuits)

        return jsonify(result)

    except Exception as error:

        app.logger.exception("Circuit API error")

        return jsonify({
            "error": str(error)
        }), 500


# ==========================================
# PPA PREDICTION
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    try:

        if (
            power_model is None
            or delay_model is None
            or area_model is None
            or feature_columns is None
        ):

            return jsonify({
                "error": (
                    "ML models are not loaded. "
                    "Check Render logs and models folder."
                )
            }), 503

        data = request.get_json(silent=True) or {}

        category = str(
            data.get("category", "")
        ).strip()

        circuit = str(
            data.get("circuit", "")
        ).strip()

        if not category or not circuit:

            return jsonify({
                "error": "Please select category and circuit."
            }), 400

        df = get_dataset()

        matched = df[
            df["Category"].str.casefold().eq(category.casefold())
            &
            df["Circuit_Name"].str.casefold().eq(circuit.casefold())
        ]

        if matched.empty:

            return jsonify({
                "error": "Circuit not found in dataset."
            }), 404

        gate_count = pd.to_numeric(
            matched["Gate_Count"],
            errors="coerce"
        ).median()

        bit_width = pd.to_numeric(
            matched["Bit_Width"],
            errors="coerce"
        ).median()

        if pd.isna(gate_count) or pd.isna(bit_width):

            return jsonify({
                "error": "Circuit input data is missing."
            }), 400

        input_data = pd.DataFrame([{
            "Category": category,
            "Gate_Count": gate_count,
            "Bit_Width": bit_width
        }])

        input_data = pd.get_dummies(
            input_data,
            columns=["Category"],
            dtype=int
        )

        input_data = input_data.reindex(
            columns=feature_columns,
            fill_value=0
        )

        power = float(
            power_model.predict(input_data)[0]
        )

        delay = float(
            delay_model.predict(input_data)[0]
        )

        area = float(
            area_model.predict(input_data)[0]
        )

        automatic_explanation = explain_prediction(
            power,
            delay,
            area,
            circuit,
            category
        )

        return jsonify({
            "category": category,
            "circuit": circuit,
            "power": power,
            "delay": delay,
            "area": area,
            "explanation": automatic_explanation
        })

    except Exception as error:

        app.logger.exception("Prediction error")

        return jsonify({
            "error": str(error)
        }), 500


# ==========================================
# GEMINI EXPLANATION API
# ==========================================

@app.route("/gemini-explanation", methods=["POST"])
def gemini_explanation():

    try:

        data = request.get_json(silent=True) or {}

        category = str(
            data.get("category", "")
        ).strip()

        circuit = str(
            data.get("circuit", "")
        ).strip()

        if not category or not circuit:

            return jsonify({
                "error": "Category and circuit are required."
            }), 400

        try:

            power = float(data.get("power"))
            delay = float(data.get("delay"))
            area = float(data.get("area"))

        except (TypeError, ValueError):

            return jsonify({
                "error": "Invalid PPA values."
            }), 400

        values = [power, delay, area]

        if not all(pd.notna(value) for value in values):
            return jsonify({
                "error": "Invalid PPA values."
            }), 400

        explanation = generate_gemini_explanation(
            category,
            circuit,
            power,
            delay,
            area
        )

        return jsonify({
            "gemini_explanation": explanation
        })

    except Exception as error:

        app.logger.exception("Gemini endpoint error")

        return jsonify({
            "error": str(error)
        }), 500


# ==========================================
# HEALTH CHECK
# ==========================================

@app.route("/health")
def health():

    api_key, model_name = get_gemini_settings()

    return jsonify({

        "status": "running",

        "models_loaded": all(model is not None for model in [
            power_model,
            delay_model,
            area_model
        ]),

        "dataset_exists": os.path.exists(DATASET_PATH),

        "gemini_api_key_configured": bool(api_key),

        "gemini_model_configured": bool(model_name)

    })


# ==========================================
# START APPLICATION
# ==========================================

load_models()

if __name__ == "__main__":

    print("Digital VLSI PPA Estimation Started")

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
