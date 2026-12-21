
import os
import sys
import numpy as np

from dataclasses import dataclass

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


# Model Trainer Configuration
@dataclass
class ModelTrainerConfig:

    trained_model_file_path: str = os.path.join(
        "artifacts", "model.pkl"
    )


# Model Trainer Component
class ModelTrainer:

    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_training(self, train_array, test_array):

        try:
            logging.info("Model Training started")

            # Separate Independent and Dependent variables
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]

            X_test = test_array[:, :-1]
            y_test = test_array[:, -1]

            logging.info("Features and target variables separated")

            # Define models
            models = {
                "DecisionTree": DecisionTreeClassifier(
                    random_state=42
                ),

                "RandomForest": RandomForestClassifier(
                    random_state=42
                )
            }

            # Evaluate models using Cross Validation
            model_scores = {}

            for model_name, model in models.items():

                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=5,
                    scoring="f1",
                    n_jobs=-1
                )

                model_scores[model_name] = scores.mean()

                logging.info(
                    f"{model_name} CV F1 Score: {scores.mean():.4f}"
                )

            print("\nCross Validation Results:")
            print(model_scores)

            # Hyperparameter tuning for Random Forest
            logging.info("Random Forest Hyperparameter Tuning started")

            rf_model = RandomForestClassifier(
                random_state=42
            )

            param_grid = {
                "n_estimators": [100, 200],
                "max_depth": [None, 10, 15],
                "min_samples_split": [2, 5],
                "min_samples_leaf": [1, 2]
            }

            grid_search = GridSearchCV(
                estimator=rf_model,
                param_grid=param_grid,
                cv=5,
                scoring="f1",
                n_jobs=-1,
                verbose=1
            )

            grid_search.fit(X_train, y_train)

            best_rf_model = grid_search.best_estimator_

            model_scores["TunedRandomForest"] = (
                grid_search.best_score_
            )

            logging.info(
                f"Best Random Forest Parameters: "
                f"{grid_search.best_params_}"
            )

            print("\nBest Random Forest Parameters:")
            print(grid_search.best_params_)

            print("\nUpdated Cross Validation Results:")
            print(model_scores)

            # Select best model using CV scores
            best_model_name = max(
                model_scores,
                key=model_scores.get
            )

            if best_model_name == "TunedRandomForest":
                best_model = best_rf_model
            else:
                best_model = models[best_model_name]

            # Train selected model on complete training data
            best_model.fit(X_train, y_train)

            logging.info(
                f"Best Model Selected: {best_model_name}"
            )

            # Final evaluation on test data
            y_test_pred = best_model.predict(X_test)

            accuracy = accuracy_score(y_test, y_test_pred)
            f1 = f1_score(y_test, y_test_pred)

            print("\nBest Model:", best_model_name)

            print("\nTest Accuracy:", accuracy)
            print("Test F1 Score:", f1)

            print("\nConfusion Matrix:")
            print(confusion_matrix(y_test, y_test_pred))

            print("\nClassification Report:")
            print(
                classification_report(
                    y_test,
                    y_test_pred
                )
            )

            logging.info(
                f"Test Accuracy: {accuracy:.4f}, "
                f"Test F1 Score: {f1:.4f}"
            )

            # Save best model
            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            logging.info("Best model saved successfully")

            return best_model, f1

        except Exception as e:

            logging.error("Error occurred during Model Training")

            raise CustomException(e, sys)
