import tempfile
import unittest

import pandas as pd

from car_price_prediction import predict_car_price, train_car_price_model


class CarPricePredictionTests(unittest.TestCase):
    def test_training_and_prediction(self):
        data = pd.DataFrame(
            [
                {"year": 2020, "mileage": 20000, "fuel": "Petrol", "price": 15000},
                {"year": 2019, "mileage": 35000, "fuel": "Diesel", "price": 13000},
                {"year": 2018, "mileage": 50000, "fuel": "Petrol", "price": 12000},
                {"year": 2021, "mileage": 15000, "fuel": "Diesel", "price": 17000},
                {"year": 2017, "mileage": 65000, "fuel": "Petrol", "price": 10000},
                {"year": 2022, "mileage": 10000, "fuel": "Petrol", "price": 19000},
            ]
        )

        with tempfile.NamedTemporaryFile(mode="w", suffix=".csv", delete=False) as tmp_file:
            data.to_csv(tmp_file.name, index=False)
            model, metrics = train_car_price_model(tmp_file.name, test_size=0.33, random_state=0)

        self.assertIn("mae", metrics)
        self.assertIn("r2", metrics)

        predicted = predict_car_price(
            model,
            {"year": 2020, "mileage": 18000, "fuel": "Petrol"},
        )
        self.assertGreater(predicted, 0)


if __name__ == "__main__":
    unittest.main()
