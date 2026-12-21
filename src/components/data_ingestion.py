
import os
import sys
import pandas as pd

from dataclasses import dataclass
from sklearn.model_selection import train_test_split

from src.logger import logging
from src.exception import CustomException


# Data Ingestion Configuration
@dataclass
class DataIngestionConfig:

    train_data_path: str = os.path.join(
        "artifacts", "train.csv"
    )

    test_data_path: str = os.path.join(
        "artifacts", "test.csv"
    )

    raw_data_path: str = os.path.join(
        "artifacts", "raw.csv"
    )

    source_data_path: str = os.path.join(
        "data", "raw", "diabetes.csv"
    )


# Data Ingestion Component
class DataIngestion:

    def __init__(self):
        self.ingestion_config = DataIngestionConfig()

    def initiate_data_ingestion(self):

        logging.info("Data Ingestion started")

        try:
            # Read original dataset
            df = pd.read_csv(
                self.ingestion_config.source_data_path
            )

            logging.info("Dataset loaded successfully")

            # Create artifacts directory
            os.makedirs(
                os.path.dirname(
                    self.ingestion_config.raw_data_path
                ),
                exist_ok=True
            )

            # Save a copy of raw dataset
            df.to_csv(
                self.ingestion_config.raw_data_path,
                index=False
            )

            logging.info("Raw dataset saved successfully")

            # Train-test split
            logging.info("Performing train-test split")

            train_set, test_set = train_test_split(
                df,
                test_size=0.20,
                random_state=42,
                stratify=df["Outcome"]
            )

            # Save training data
            train_set.to_csv(
                self.ingestion_config.train_data_path,
                index=False
            )

            # Save testing data
            test_set.to_csv(
                self.ingestion_config.test_data_path,
                index=False
            )

            logging.info("Train and test data saved successfully")
            logging.info("Data Ingestion completed")

            return (
                self.ingestion_config.train_data_path,
                self.ingestion_config.test_data_path
            )

        except Exception as e:
            logging.error("Error occurred during Data Ingestion")
            raise CustomException(e, sys)

