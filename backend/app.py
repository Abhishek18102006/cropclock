from flask import Flask, request, jsonify
import joblib
import numpy as np
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

# -------- Load Crop Model --------
crop_model = joblib.load("crop_recommendation_model.pkl")

# -------- Load Price Model + Encoders --------
price_model = joblib.load("crop_price_model.pkl")
le_state = joblib.load("le_state.pkl")
le_crop = joblib.load("le_crop.pkl")
le_season = joblib.load("le_season.pkl")

# -------- Load Fertilizer Model + Encoders --------
fert_model = joblib.load("fertilizer_model.pkl")
fert_soil = joblib.load("fert_soil_encoder.pkl")
fert_crop = joblib.load("fert_crop_encoder.pkl")
fert_label = joblib.load("fert_label_encoder.pkl")


#################################
# ✅ Crop Recommendation API
#################################
@app.route('/predict', methods=['POST'])
def predict_crop():
    data = request.get_json()

    X = np.array([[
        float(data["N"]), float(data["P"]), float(data["K"]),
        float(data["temperature"]), float(data["humidity"]),
        float(data["ph"]), float(data["rainfall"])
    ]])

    result = crop_model.predict(X)[0]
    return jsonify({"crop": result})


#################################
# ✅ Price Prediction API (fixed error)
#################################
@app.route('/predict_price', methods=['POST'])
def predict_price():
    data = request.get_json()

    try:
        state = le_state.transform([data["State"]])[0]
        crop = le_crop.transform([data["Crop"]])[0]
        season = le_season.transform([data["Season"]])[0]

        month = int(data["Month"])
        stock = float(data["Stock_kg"])
        demand = float(data["Demand_Index"])
        storage_cost = float(data["Storage_Cost_Index"])

        X = [[state, crop, season, month, stock, demand, storage_cost]]
        predicted = price_model.predict(X)[0]

        price_quintal = round(predicted, 2)
        price_kg = round(price_quintal / 100, 2)
        total_value = round(price_quintal * (stock / 100), 2)

        recommendation = "Sell" if (demand < 5 or storage_cost > 6) else "Hold"

        return jsonify({
            "price_per_quintal": price_quintal,
            "price_per_kg": price_kg,
            "total_value": total_value,
            "recommendation": recommendation
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


#################################
# ✅ Fertilizer Recommendation API
#################################
@app.route('/predict_fertilizer', methods=['POST'])
def predict_fertilizer():
    data = request.get_json()

    try:
        soil = fert_soil.transform([data["Soil_Type"]])[0]
        crop = fert_crop.transform([data["Crop_Type"]])[0]

        X = [[
            float(data["Temperature"]),
            float(data["Humidity"]),
            float(data["Soil_Moisture"]),
            soil, crop,
            float(data["Nitrogen"]),
            float(data["Potassium"]),
            float(data["Phosphorus"])
        ]]

        pred = fert_model.predict(X)[0]
        fertilizer = fert_label.inverse_transform([pred])[0]

        return jsonify({"Recommended_Fertilizer": fertilizer})

    except Exception as e:
        return jsonify({"error": "Invalid input or unseen category: " + str(e)}), 400


#################################
# ✅ Run Backend
#################################
if __name__ == "__main__":
    app.run(debug=True, port=5000)
