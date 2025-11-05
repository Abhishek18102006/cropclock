import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

# Load dataset
df = pd.read_csv("crop_market_dataset.csv")

# Encode categorical columns
le_state = LabelEncoder()
le_crop = LabelEncoder()
le_season = LabelEncoder()

df["State"] = le_state.fit_transform(df["State"])
df["Crop"] = le_crop.fit_transform(df["Crop"])
df["Season"] = le_season.fit_transform(df["Season"])

# Features & Target
X = df[["State","Crop","Season","Month","Stock_kg","Demand_Index","Storage_Cost_Index"]]
y = df["Expected_Price"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("✅ Model training completed")
print(f"📌 MAE: {mae:.2f}")
print(f"📌 MSE: {mse:.2f}")
print(f"📌 R² Score: {r2:.4f}")

# Save model
joblib.dump(model, "crop_price_model.pkl")

print("💾 Model saved as crop_price_model.pkl")

# Save encoders for inference
joblib.dump(le_state, "le_state.pkl")
joblib.dump(le_crop, "le_crop.pkl")
joblib.dump(le_season, "le_season.pkl")
print("💾 Label encoders saved")
