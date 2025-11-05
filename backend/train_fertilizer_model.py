import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
df = pd.read_csv("data_core_updated.csv")  # change filename if different

# Rename columns to remove spaces
df.columns = df.columns.str.replace(" ", "_")

# Encode categorical columns
le_soil = LabelEncoder()
le_crop = LabelEncoder()
le_fert = LabelEncoder()

df["Soil_Type"] = le_soil.fit_transform(df["Soil_Type"])
df["Crop_Type"] = le_crop.fit_transform(df["Crop_Type"])
df["Fertilizer"] = le_fert.fit_transform(df["Fertilizer"])

# Features (X) and Target (y)
X = df[["Temperature","Humidity","Soil_Moisture","Soil_Type","Crop_Type","Nitrogen","Potassium","Phosphorus"]]
y = df["Fertilizer"]

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Model
model = RandomForestClassifier(n_estimators=300, random_state=42)
model.fit(X_train, y_train)

print("✅ Fertilizer Recommendation Model Trained")

# Save model & encoders
joblib.dump(model, "fertilizer_model.pkl")
joblib.dump(le_soil, "fert_soil_encoder.pkl")
joblib.dump(le_crop, "fert_crop_encoder.pkl")
joblib.dump(le_fert, "fert_label_encoder.pkl")

print("💾 Saved: fertilizer_model.pkl & encoders")
