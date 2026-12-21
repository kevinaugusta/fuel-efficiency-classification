# Vehicle Fuel Efficiency Classification

An academic group project for **IS411 Data Modeling** at Universitas Multimedia Nusantara (UMN), Semester 4, 2026.

## Project Overview

This project classifies vehicle fuel efficiency into four levels (Poor, Average, Good, and Excellent) using vehicle and trip characteristics. The workflow follows CRISP-DM, from data understanding and preparation through model comparison, evaluation, and deployment with Streamlit.

## Dataset and Features

The original dataset contains 10,000 trip records and 18 attributes. Seven inputs are used in the model: vehicle type, fuel type, cleaned trip category, distance, trip duration, average speed, and base mileage. The target is `efficiency_band`.

The dataset is not distributed in this repository because its redistribution license has not been confirmed. The notebook requires an authorized copy of `cars_fuel_efficiency.csv` in the repository root. The supplied trained model allows the Streamlit prototype to run without the original CSV.

## Methodology

1. Inspect data quality, target distribution, descriptive statistics, outliers, and feature relationships.
2. Reconstruct trip categories from distance and clip average speed to 1–200 km/h.
3. Encode the four target classes and perform a stratified 80:20 train-test split.
4. Preprocess numerical features using median imputation and RobustScaler, and categorical features using most-frequent imputation and one-hot encoding.
5. Compare a Dummy Classifier baseline, Logistic Regression, Random Forest, Extra Trees, XGBoost, and CatBoost using test accuracy, balanced accuracy, and macro F1-score. Account for class imbalance in the relevant models.
6. Export the selected Random Forest pipeline and deploy it in a Streamlit prototype.

## Model Evaluation

Reported results from the original notebook on the 2,000-record held-out test set:

| Model | Test Accuracy | Balanced Accuracy | Macro F1-score |
| --- | ---: | ---: | ---: |
| Random Forest | 90.60% | 91.18% | 89.22% |
| XGBoost | 88.45% | 90.76% | 88.55% |
| Extra Trees | 81.10% | 84.61% | 76.39% |
| CatBoost | 73.35% | 80.90% | 71.43% |
| Logistic Regression | 28.90% | 36.35% | 25.96% |
| Dummy Classifier | 54.55% | 25.00% | 17.65% |

Random Forest was selected because it achieved the highest macro F1-score, the primary metric for the imbalanced target distribution.

## Streamlit Deployment

The application accepts vehicle type, fuel type, distance, trip duration, and base mileage. Trip category and average speed are calculated automatically, and the trained Random Forest pipeline returns one of the four efficiency levels.

### Run locally

Use Python 3.11 or 3.12. The model was serialized with scikit-learn 1.6.1.

```bash
pip install -r requirements.txt
streamlit run app.py
```

For model training, use an authorized dataset copy, install `requirements-training.txt`, and open `fuel_efficiency_modeling.ipynb` in a Jupyter-compatible environment.

## Repository Structure

```text
fuel-efficiency-classification/
├── app.py
├── fuel_efficiency_modeling.ipynb
├── fuel_efficiency_rf_model.pkl
├── requirements.txt
├── requirements-training.txt
├── .gitignore
└── README.md
```

## Personal Contribution

This was a collaborative academic project, not an individual project. Kevin Augusta Mahartadi contributed to data preparation and preprocessing, modeling, deployment, Streamlit development, and report writing, as documented in the original group submission.

## Limitations

The performance metrics above are taken from the academic notebook, not an independent external evaluation. The prototype is intended for educational demonstration, not real-world automotive decision-making. The original dataset and full academic report are not included.
