from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data/flights.csv")
MODEL_PATH = Path("models/flight_price_model.joblib")


def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} was not found. Run this command first: python src/create_dataset.py"
        )

    return pd.read_csv(path)


def split_features_and_target(df: pd.DataFrame):
    X = df.drop(columns=["price_try"])
    y = df["price_try"]

    return X, y


def build_model() -> Pipeline:
    numeric_features = [
        "distance_km",
        "days_before_flight",
        "stops",
        "departure_hour",
        "duration_minutes",
    ]

    categorical_features = [
        "airline",
        "source_city",
        "destination_city",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ]
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )

    return model


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, y_train: pd.Series) -> None:
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    baseline_predictions = np.full(shape=len(y_test), fill_value=y_train.mean())

    baseline_mae = mean_absolute_error(y_test, baseline_predictions)
    baseline_rmse = np.sqrt(mean_squared_error(y_test, baseline_predictions))
    baseline_r2 = r2_score(y_test, baseline_predictions)

    print("\nMODEL RESULTS")
    print("-" * 40)
    print(f"MAE  : {mae:.2f} TRY")
    print(f"RMSE : {rmse:.2f} TRY")
    print(f"R2   : {r2:.3f}")

    print("\nBASELINE RESULTS")
    print("-" * 40)
    print(f"Baseline MAE  : {baseline_mae:.2f} TRY")
    print(f"Baseline RMSE : {baseline_rmse:.2f} TRY")
    print(f"Baseline R2   : {baseline_r2:.3f}")


def predict_new_flight(model: Pipeline) -> None:
    new_flight = pd.DataFrame(
        [
            {
                "airline": "Turkish Airlines",
                "source_city": "Istanbul",
                "destination_city": "London",
                "distance_km": 2500,
                "days_before_flight": 20,
                "stops": 0,
                "departure_hour": 9,
                "duration_minutes": 210,
            }
        ]
    )

    predicted_price = model.predict(new_flight)[0]

    print("\nNEW FLIGHT PREDICTION")
    print("-" * 40)
    print(new_flight)
    print(f"\nPredicted price: {predicted_price:.2f} TRY")


def save_model(model: Pipeline, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)

    print(f"\nModel saved: {path}")


def main() -> None:
    df = load_data(DATA_PATH)

    print("First 5 rows:")
    print(df.head())

    X, y = split_features_and_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    model = build_model()

    model.fit(X_train, y_train)

    evaluate_model(model, X_test, y_test, y_train)

    predict_new_flight(model)

    save_model(model, MODEL_PATH)


if __name__ == "__main__":
    main()