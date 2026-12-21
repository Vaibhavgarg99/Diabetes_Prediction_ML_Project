# Diabetes Prediction – End-to-End Machine Learning Project

## Project Overview

This project focuses on building an end-to-end Machine Learning classification system to predict whether a person is likely to have diabetes based on medical diagnostic features.

The project follows a modular, industry-style ML workflow, starting from data ingestion and preprocessing to model training, evaluation, and prediction using a saved model.

## Dataset

- **Dataset:** Pima Indians Diabetes Dataset
- **Total Records:** 768
- **Total Features:** 8
- **Target Variable:** `Outcome`
  - `0` – Non-diabetic
  - `1` – Diabetic

### Features

1. Pregnancies
2. Glucose
3. BloodPressure
4. SkinThickness
5. Insulin
6. BMI
7. DiabetesPedigreeFunction
8. Age

## Technologies & Libraries Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Pickle
- Git & GitHub

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

- Understanding dataset structure and statistical summaries.
- Identifying missing and duplicate values.
- Detecting invalid zero values in selected medical features.
- Analyzing feature distributions and outliers.
- Understanding relationships between features using correlation analysis.

### 2. Data Ingestion

- Loading the raw dataset.
- Saving a copy of the original dataset.
- Splitting data into training and testing sets.
- Using stratified sampling to maintain target-class distribution.

### 3. Data Transformation

- Replacing invalid zero values with NaN in selected columns.
- Handling missing values using median imputation.
- Creating and saving a reusable preprocessing pipeline.

### 4. Model Training

The following classification algorithms were evaluated:

- Decision Tree Classifier
- Random Forest Classifier

Cross-validation was used to compare model performance.

### 5. Hyperparameter Tuning

Random Forest was optimized using GridSearchCV with F1-score as the evaluation metric.

### 6. Model Evaluation

The selected model was evaluated using:

- Accuracy Score
- F1 Score
- Confusion Matrix
- Classification Report

### 7. Prediction Pipeline

- Loading the saved preprocessing object.
- Loading the trained model.
- Accepting new input features.
- Applying the same preprocessing steps.
- Generating predictions.

## Model Performance

**Selected Model:** Tuned Random Forest Classifier

| Metric | Score |
|---|---:|
| Test Accuracy | 75.32% |
| Test F1 Score | 0.62 |

*Note: These results are based on the project's test dataset and may vary if the training process or dataset split changes.*

## Project Structure

```text
Project_Diabetes_Deployment/
│
├── data/
│   ├── raw/
│   │   └── diabetes.csv
│   ├── interim/
│   └── processed/
│
├── notebooks/
│   ├── EDA.ipynb
│   └── Model_Training.ipynb
│
├── src/
│   ├── components/
│   │   ├── data_ingestion.py
│   │   ├── data_transformation.py
│   │   └── model_trainer.py
│   │
│   ├── pipeline/
│   │   ├── training_pipeline.py
│   │   └── prediction_pipeline.py
│   │
│   ├── logger.py
│   ├── exception.py
│   └── utils.py
│
├── artifacts/
│   ├── raw.csv
│   ├── train.csv
│   ├── test.csv
│   ├── preprocessor.pkl
│   └── model.pkl
│
├── logs/
├── tests/
├── requirements.txt
├── setup.py
├── .gitignore
└── README.md
```

## Installation & Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Vaibhavgarg99/Diabetes_Prediction_ML_Project.git
```

### 2. Navigate to Project Directory

```bash
cd Project_Diabetes_Deployment
```

### 3. Create Virtual Environment

```bash
python -m venv venv
```

### 4. Activate Virtual Environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Install Project in Editable Mode

```bash
pip install -e .
```

## Running the Project

### Train the Model

Run the following command from the project root directory:

```bash
python -m src.pipeline.training_pipeline
```

This executes the complete training workflow and saves the trained model and preprocessing object inside the `artifacts/` directory.

### Generate Predictions

```bash
python -m src.pipeline.prediction_pipeline
```

This loads the saved model and generates a prediction using sample input data.

## Future Improvements

- Develop a Streamlit web interface.
- Improve model performance through additional experimentation.
- Add automated testing and input validation.
- Deploy the application using a cloud platform.
- Improve model monitoring and documentation.

## Disclaimer

This project is developed for educational and machine learning practice purposes only. The predictions are not intended for medical diagnosis or treatment decisions. Always consult a qualified healthcare professional for medical advice.

## Author

**Vaibhav Garg**

Data Science & Artificial Intelligence Learner

**Skills:** Python | Machine Learning | Pandas | NumPy | Scikit-learn | SQL
