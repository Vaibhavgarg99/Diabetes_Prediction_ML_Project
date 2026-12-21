
import os
import sys
import numpy as np
import pandas as pd

from dataclasses import dataclass

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


# Data Transformation Configuration
@dataclass
class DataTransformationConfig:

    preprocessor_obj_file_path: str = os.path.join(
        "artifacts", "preprocessor.pkl"
    )


# Data Transformation Component
class DataTransformation:

    def __init__(self):
        self.data_transformation_config = DataTransformationConfig()

    def get_data_transformation_object(self):

        try:
            logging.info("Creating preprocessing pipeline")

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median"))
                ]
            )

            logging.info("Preprocessing pipeline created successfully")

            return num_pipeline

        except Exception as e:
            raise CustomException(e, sys)

    def initiate_data_transformation(self, train_path, test_path):

        try:
            # Read train and test data
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            logging.info("Train and test data loaded successfully")

            # Separate input and target features
            target_column_name = "Outcome"

            drop_columns = [
                target_column_name
            ]

            input_feature_train_df = train_df.drop(
                columns=drop_columns,
                errors="ignore"
            )

            target_feature_train_df = train_df[target_column_name]

            input_feature_test_df = test_df.drop(
                columns=drop_columns,
                errors="ignore"
            )

            target_feature_test_df = test_df[target_column_name]

            # Replace invalid zeros with NaN
            zero_columns = [
                "Glucose",
                "BloodPressure",
                "SkinThickness",
                "Insulin",
                "BMI"
            ]

            input_feature_train_df[zero_columns] = (
                input_feature_train_df[zero_columns].replace(0, np.nan)
            )

            input_feature_test_df[zero_columns] = (
                input_feature_test_df[zero_columns].replace(0, np.nan)
            )

            logging.info("Invalid zero values replaced with NaN")

            # Create preprocessing object
            preprocessing_obj = self.get_data_transformation_object()

            # Fit on training data and transform both datasets
            input_feature_train_arr = preprocessing_obj.fit_transform(
                input_feature_train_df
            )

            input_feature_test_arr = preprocessing_obj.transform(
                input_feature_test_df
            )

            logging.info("Imputation completed successfully")

            # Combine input features and target feature
            train_arr = np.c_[
                input_feature_train_arr,
                np.array(target_feature_train_df)
            ]

            test_arr = np.c_[
                input_feature_test_arr,
                np.array(target_feature_test_df)
            ]

            # Save preprocessing object
            save_object(
                file_path=self.data_transformation_config.preprocessor_obj_file_path,
                obj=preprocessing_obj
            )

            logging.info("Preprocessor object saved successfully")

            return (
                train_arr,
                test_arr,
                self.data_transformation_config.preprocessor_obj_file_path
            )

        except Exception as e:
            logging.error("Error occurred during data transformation")
            raise CustomException(e, sys)
