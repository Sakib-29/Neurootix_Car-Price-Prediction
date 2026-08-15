import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


TARGET_COLUMN = "price"


def train_car_price_model(csv_path: str, test_size: float = 0.2, random_state: int = 42):
    data = pd.read_csv(csv_path)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Dataset must include '{TARGET_COLUMN}' column")

    X = data.drop(columns=[TARGET_COLUMN])
    y = data[TARGET_COLUMN]

    categorical_features = X.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    numerical_features = [col for col in X.columns if col not in categorical_features]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numerical_features,
            ),
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_features,
            ),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(n_estimators=300, random_state=random_state)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }

    return model, metrics


def predict_car_price(model, feature_values: dict):
    sample = pd.DataFrame([feature_values])
    return float(model.predict(sample)[0])


def main():
    parser = argparse.ArgumentParser(description="Train and run car price prediction model")
    parser.add_argument("--csv", required=True, help="Path to training CSV file")
    parser.add_argument(
        "--predict-json",
        help="JSON object of one car's features for prediction after training",
    )
    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists() or not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    model, metrics = train_car_price_model(str(csv_path))

    print("Model metrics:")
    print(json.dumps(metrics, indent=2))

    if args.predict_json:
        feature_values = json.loads(args.predict_json)
        price = predict_car_price(model, feature_values)
        print("Predicted price:")
        print(f"{price:.2f}")


if __name__ == "__main__":
    main()
