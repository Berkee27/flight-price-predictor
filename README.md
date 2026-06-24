# Flight Price Predictor

This project is a beginner-friendly machine learning regression project that predicts flight ticket prices based on flight-related features.

## Project Goal

The goal of this project is to build a simple machine learning model that estimates flight ticket prices using features such as airline, source city, destination city, distance, number of stops, departure hour, flight duration, and how many days before the flight the ticket is purchased.

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-Learn
* Joblib

## Machine Learning Type

This is a supervised learning regression project.

The model learns from historical flight examples where both the input features and the correct ticket price are available.

## Dataset

The dataset is generated locally with realistic synthetic flight data.

Each row represents one flight ticket example.

## Features

The model uses the following input features:

```text
airline
source_city
destination_city
distance_km
days_before_flight
stops
departure_hour
duration_minutes
```

## Target

The target column is:

```text
price_try
```

This is the flight ticket price that the model tries to predict.

## Project Structure

```text
flight-price-predictor/
│
├── requirements.txt
├── README.md
├── src/
│   ├── create_dataset.py
│   └── train_model.py
│
├── data/
│   └── flights.csv
│
└── models/
    └── flight_price_model.joblib
```

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Create Dataset

Run:

```bash
python src/create_dataset.py
```

This command creates:

```text
data/flights.csv
```

## Train the Model

Run:

```bash
python src/train_model.py
```

## Example Output

```text
MODEL RESULTS
----------------------------------------
MAE  : 377.60 TRY
RMSE : 455.66 TRY
R2   : 0.771

BASELINE RESULTS
----------------------------------------
Baseline MAE  : 788.66 TRY
Baseline RMSE : 960.84 TRY
Baseline R2   : -0.017

NEW FLIGHT PREDICTION
----------------------------------------
Predicted price: 5227.19 TRY
```

## Evaluation Metrics

### MAE

Mean Absolute Error shows the average prediction error in Turkish Lira.

### RMSE

Root Mean Squared Error penalizes larger errors more strongly.

### R2 Score

R2 shows how much of the price variation is explained by the model.

## Baseline Model

The baseline model predicts the average ticket price for every flight.

The trained regression model performs better than the baseline, which means it learned useful patterns from the data.

## What This Project Demonstrates

* Data generation
* Tabular data handling with Pandas
* Feature and target separation
* Train/test split
* Data preprocessing
* One-hot encoding
* Standard scaling
* Scikit-Learn Pipeline
* Linear Regression
* Model evaluation with MAE, RMSE, and R2
* Baseline comparison
* Saving a trained model with Joblib

## Future Improvements

* Use real flight price data
* Add date and season information
* Add holiday and weekend features
* Try Random Forest Regressor
* Try XGBoost Regressor
* Add cross-validation
* Tune hyperparameters
* Deploy the model with FastAPI
