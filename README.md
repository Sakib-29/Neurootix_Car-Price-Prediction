# Neurootix_Car-Price-Prediction

A minimal machine-learning workflow for **Car Price Prediction**.

## Setup

```bash
pip install -r requirements.txt
```

## Train and evaluate

```bash
python car_price_prediction.py --csv /path/to/cars.csv
```

The CSV must include a `price` column and any feature columns (for example: `year`, `mileage`, `fuel`, `brand`).

## Predict a car price

```bash
python car_price_prediction.py \
  --csv /path/to/cars.csv \
  --predict-json '{"year": 2020, "mileage": 18000, "fuel": "Petrol", "brand": "Toyota"}'
```
