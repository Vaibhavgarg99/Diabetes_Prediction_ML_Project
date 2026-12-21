
import os
import sys
import pandas as pd

from src.utils import load_object
from src.exception import CustomException
from src.logger import logging


class PredictPipeline:

    def __init__(self):
        self.preprocessor_path = os.path.join(
            "artifacts", "preprocessor.pkl"
        )

        self.model_path = os.path.join(
            "artifacts", "model.pkl"
        )

    def predict(self, features):

        try:
            logging.info("Prediction started")

            # Load saved preprocessor and model
            preprocessor = load_object(self.preprocessor_path)
            model = load_object(self.model_path)

            # Apply preprocessing
            transformed_features = preprocessor.transform(features)

            # Generate prediction
            predictions = model.predict(transformed_features)

            logging.info("Prediction completed successfully")

            return predictions

        except Exception as e:
            raise CustomException(e, sys)


class CustomData:

    def __init__(
        self,
        Pregnancies: int,
        Glucose: float,
        BloodPressure: float,
        SkinThickness: float,
        Insulin: float,
        BMI: float,
        DiabetesPedigreeFunction: float,
        Age: int
    ):

        self.Pregnancies = Pregnancies
        self.Glucose = Glucose
        self.BloodPressure = BloodPressure
        self.SkinThickness = SkinThickness
        self.Insulin = Insulin
        self.BMI = BMI
        self.DiabetesPedigreeFunction = DiabetesPedigreeFunction
        self.Age = Age

    def get_data_as_dataframe(self):

        try:
            custom_data_input_dict = {
                "Pregnancies": [self.Pregnancies],
                "Glucose": [self.Glucose],
                "BloodPressure": [self.BloodPressure],
                "SkinThickness": [self.SkinThickness],
                "Insulin": [self.Insulin],
                "BMI": [self.BMI],
                "DiabetesPedigreeFunction": [
                    self.DiabetesPedigreeFunction
                ],
                "Age": [self.Age]
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":

    sample_data = CustomData(
        Pregnancies=2,
        Glucose=120,
        BloodPressure=70,
        SkinThickness=25,
        Insulin=80,
        BMI=28.5,
        DiabetesPedigreeFunction=0.5,
        Age=30
    )

    input_df = sample_data.get_data_as_dataframe()

    prediction_pipeline = PredictPipeline()

    result = prediction_pipeline.predict(input_df)

    print("\nInput Data:")
    print(input_df)

    print("\nPrediction:", result[0])

    if result[0] == 1:
        print("Model Prediction: Diabetes = 1")
    else:
        print("Model Prediction: Diabetes = 0")
