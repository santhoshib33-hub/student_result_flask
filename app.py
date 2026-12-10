
from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained pipeline
model = joblib.load("placement_pipeline.pkl")

# Expected input fields
required_fields = [
    "cgpa",
    "attendance",
    "aptitude_score",
    "projects",
    "communication",
    "internship"
]

# Homepage
@app.route("/")
def home():
    return render_template("index.html")


# Prediction function
def make_prediction(data):

    # Convert input into DataFrame
    input_df = pd.DataFrame([data], columns=required_fields)

    # Model prediction
    prediction = model.predict(input_df)[0]

    # Prediction probability
    probability = model.predict_proba(input_df)[0][1]

    result = "Placed" if prediction == 1 else "Not Placed"

    return result, round(float(probability) * 100, 2)


# HTML prediction route
@app.route("/predict", methods=["POST"])
def predict():

    try:
        data = {
            "cgpa": float(request.form["cgpa"]),
            "attendance": float(request.form["attendance"]),
            "aptitude_score": float(request.form["aptitude_score"]),
            "projects": int(request.form["projects"]),
            "communication": request.form["communication"],
            "internship": request.form["internship"]
        }

        # Input validation
        if not 0 <= data["cgpa"] <= 10:
            raise ValueError("CGPA must be between 0 and 10.")

        if not 0 <= data["attendance"] <= 100:
            raise ValueError("Attendance must be between 0 and 100.")

        if not 0 <= data["aptitude_score"] <= 100:
            raise ValueError("Aptitude score must be between 0 and 100.")

        if data["projects"] < 0:
            raise ValueError("Projects cannot be negative.")

        if data["communication"] not in ["Poor", "Average", "Good"]:
            raise ValueError("Invalid communication level.")

        if data["internship"] not in ["Yes", "No"]:
            raise ValueError("Invalid internship value.")

        result, probability = make_prediction(data)

        return render_template(
            "index.html",
            prediction=result,
            probability=probability
        )

    except (ValueError, KeyError) as e:
        return render_template(
            "index.html",
            error=str(e)
        ), 400


# REST API route
@app.route("/api/predict", methods=["POST"])
def api_predict():

    try:
        data = request.get_json()

        if not isinstance(data, dict):
            return jsonify({"error": "JSON object required"}), 400

        if set(data.keys()) != set(required_fields):
            return jsonify({
                "error": "Please provide exactly all required fields",
                "required_fields": required_fields
            }), 400

        # Convert numerical values
        data["cgpa"] = float(data["cgpa"])
        data["attendance"] = float(data["attendance"])
        data["aptitude_score"] = float(data["aptitude_score"])
        data["projects"] = int(data["projects"])

        # Validate categorical and numerical inputs
        if not 0 <= data["cgpa"] <= 10:
            raise ValueError("Invalid CGPA")

        if not 0 <= data["attendance"] <= 100:
            raise ValueError("Invalid attendance")

        if not 0 <= data["aptitude_score"] <= 100:
            raise ValueError("Invalid aptitude score")

        if data["projects"] < 0:
            raise ValueError("Invalid project count")

        if data["communication"] not in ["Poor", "Average", "Good"]:
            raise ValueError("Invalid communication level")

        if data["internship"] not in ["Yes", "No"]:
            raise ValueError("Invalid internship value")

        result, probability = make_prediction(data)

        return jsonify({
            "prediction": result,
            "placement_probability": probability
        })

    except (ValueError, TypeError, KeyError) as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(debug=True)
