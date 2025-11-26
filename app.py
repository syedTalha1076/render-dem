import pickle
import numpy as np
from flask import Flask, request, jsonify, render_template

# Load the saved model
model_path = 'model.pkl'
with open(model_path, "rb") as f:
    model = pickle.load(f)

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")      # Loads templates/index.html

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)

        if "features" not in data:
            return jsonify({"error": "JSON must include 'features' key"}), 400

        features = np.array(data["features"]).reshape(1, -1)

        # Must be exactly 10 diabetes features
        if features.shape[1] != 10:
            return jsonify({"error": "Expected 10 features"}), 400

        prediction = int(model.predict(features)[0])

        return jsonify({"prediction": prediction})

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
