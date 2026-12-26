import os
import joblib
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "ppa_dataset.csv")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)

df = pd.read_csv(DATASET_PATH)

required_columns = [
    "Circuit_Name",
    "Category",
    "Gate_Count",
    "Bit_Width",
    "Power_mW",
    "Delay_ns",
    "Area_um2"
]

missing = [c for c in required_columns if c not in df.columns]

if missing:
    raise ValueError(f"Missing dataset columns: {missing}")

df = df[required_columns].copy()

for col in required_columns[2:]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna()

if len(df) < 5:
    raise ValueError("Dataset lo minimum 5 valid rows undali.")

X = df[["Category", "Gate_Count", "Bit_Width"]]
X = pd.get_dummies(X, columns=["Category"], dtype=int)

feature_columns = list(X.columns)

joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.pkl"))

targets = {
    "power_model.pkl": "Power_mW",
    "delay_model.pkl": "Delay_ns",
    "area_model.pkl": "Area_um2"
}

for model_file, target in targets.items():
    y = df[target]

    if y.nunique() < 2:
        raise ValueError(
            f"{target} lo different values levu. "
            "Model training ki varied target values kavali."
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\nModel:", model_file)
    print("MAE:", mean_absolute_error(y_test, predictions))

    if len(y_test) > 1:
        print("R2 Score:", r2_score(y_test, predictions))

    joblib.dump(model, os.path.join(MODEL_DIR, model_file))

print("\nAll three ML models trained successfully!")
print("Models saved in:", MODEL_DIR)