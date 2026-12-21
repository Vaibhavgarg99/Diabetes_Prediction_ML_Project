
import sys

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer

from src.logger import logging
from src.exception import CustomException


class TrainingPipeline:

    def start_training_pipeline(self):

        try:
            logging.info("Training Pipeline Started")

            # Step 1: Data Ingestion
            data_ingestion = DataIngestion()

            train_data_path, test_data_path = (
                data_ingestion.initiate_data_ingestion()
            )

            logging.info("Data Ingestion Completed")

            # Step 2: Data Transformation
            data_transformation = DataTransformation()

            train_arr, test_arr, preprocessor_path = (
                data_transformation.initiate_data_transformation(
                    train_data_path,
                    test_data_path
                )
            )

            logging.info("Data Transformation Completed")

            # Step 3: Model Training
            model_trainer = ModelTrainer()

            best_model, model_score = (
                model_trainer.initiate_model_training(
                    train_arr,
                    test_arr
                )
            )

            logging.info("Model Training Completed")

            logging.info("Training Pipeline Completed Successfully")

            print("\n================================")
            print("TRAINING PIPELINE COMPLETED")
            print("================================")
            print("Preprocessor:", preprocessor_path)
            print("Best Model:", best_model)
            print("Model F1 Score:", model_score)

        except Exception as e:

            logging.error("Error occurred in Training Pipeline")

            raise CustomException(e, sys)


if __name__ == "__main__":

    pipeline = TrainingPipeline()

    pipeline.start_training_pipeline()
