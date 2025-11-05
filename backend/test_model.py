import joblib
import numpy as np

model = joblib.load("crop_recommendation_model.pkl")

# Example test: N, P, K, temp, humidity, pH, rainfall
input_data = np.array([[90,42,43,20.5,80,6.5,200]])

prediction = model.predict(input_data)
print("Recommended Crop:", prediction[0])
