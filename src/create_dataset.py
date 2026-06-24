from pathlib import Path

import numpy as np
import pandas as pd


def create_flight_dataset(output_path: str = "data/flights.csv", row_count: int = 800) -> None:
    rng = np.random.default_rng(42)

    airlines = np.array(["Turkish Airlines", "Pegasus", "AJet", "SunExpress"])
    source_cities = np.array(["Istanbul", "Ankara", "Izmir", "Antalya", "Adana"])
    destination_cities = np.array(["London", "Berlin", "Amsterdam", "Paris", "Rome", "Dubai"])

    airline = rng.choice(airlines, row_count, p=[0.34, 0.28, 0.20, 0.18])
    source_city = rng.choice(source_cities, row_count)
    destination_city = rng.choice(destination_cities, row_count)

    distance_map = {
        "London": 2500,
        "Berlin": 1800,
        "Amsterdam": 2200,
        "Paris": 2250,
        "Rome": 1400,
        "Dubai": 3000,
    }

    base_distance = np.array([distance_map[city] for city in destination_city])
    distance_km = base_distance + rng.normal(0, 120, row_count).round().astype(int)
    distance_km = np.clip(distance_km, 500, None)

    days_before_flight = rng.integers(1, 91, row_count)
    stops = rng.choice([0, 1, 2], row_count, p=[0.55, 0.35, 0.10])
    departure_hour = rng.integers(0, 24, row_count)

    duration_minutes = (distance_km / 13 + stops * 65 + rng.normal(0, 20, row_count)).round().astype(int)

    airline_effect = np.select(
        [
            airline == "Turkish Airlines",
            airline == "Pegasus",
            airline == "AJet",
            airline == "SunExpress",
        ],
        [900, 150, 250, 350],
        default=0,
    )

    city_effect = np.select(
        [
            source_city == "Istanbul",
            source_city == "Ankara",
            source_city == "Izmir",
            source_city == "Antalya",
            source_city == "Adana",
        ],
        [250, 120, 100, 180, 80],
        default=0,
    )

    busy_hour_effect = np.where(
        ((departure_hour >= 7) & (departure_hour <= 10))
        | ((departure_hour >= 17) & (departure_hour <= 21)),
        350,
        0,
    )

    early_booking_discount = days_before_flight * 18
    stop_discount = stops * 450
    random_noise = rng.normal(0, 400, row_count)

    price_try = (
        1200
        + distance_km * 1.25
        + airline_effect
        + city_effect
        + busy_hour_effect
        - early_booking_discount
        - stop_discount
        + random_noise
    )

    price_try = np.maximum(price_try, 700).round(2)

    df = pd.DataFrame(
        {
            "airline": airline,
            "source_city": source_city,
            "destination_city": destination_city,
            "distance_km": distance_km,
            "days_before_flight": days_before_flight,
            "stops": stops,
            "departure_hour": departure_hour,
            "duration_minutes": duration_minutes,
            "price_try": price_try,
        }
    )

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    df.to_csv(output_file, index=False)

    print(f"Dataset created: {output_file}")
    print(f"Row count: {len(df)}")
    print(df.head())


if __name__ == "__main__":
    create_flight_dataset()