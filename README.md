# PredictX AI – Intelligent Industrial Predictive Maintenance

## Overview

PredictX AI is a machine learning-based predictive maintenance project designed to identify potential industrial machine failures using sensor data.

It uses a tuned XGBoost classifier to predict machine failure and incorporates Explainable AI (XAI) techniques to understand which sensor parameters influence model predictions.

The project demonstrates how machine learning can support proactive maintenance decisions and help reduce unexpected industrial downtime.

## Problem Statement

Unexpected industrial machine failures can result in production downtime, increased maintenance costs, and operational disruptions.

PredictX AI explores how machine learning algorithms can identify failure patterns from industrial sensor measurements and support early identification of potential machine failures.

## Dataset

- **Dataset:** AI4I 2020 Predictive Maintenance Dataset
- **Source:** UCI Machine Learning Repository
- **Total Records:** 10,000
- **Target Variable:** Machine failure
- **Task:** Binary classification
- **Input Features:** 8

### Original Dataset Features

- Air temperature
- Process temperature
- Rotational speed
- Torque
- Tool wear
- Machine type

Machine type was converted into three one-hot encoded features, resulting in eight model input features.

**Original Dataset:** https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

**Dataset DOI:** 10.24432/C5HS5C

**Dataset Limitation:** The original AI4I 2020 dataset is synthetic and does not represent live factory telemetry.

## Data Preprocessing

The dataset underwent the following preprocessing steps:

1. Data inspection and cleaning.
2. Duplicate and missing-value checks.
3. Removal of unnecessary identifier columns.
4. Removal of failure-mode columns to prevent target leakage.
5. Machine-type encoding using one-hot encoding.
6. Feature selection and preparation.
7. Stratified splitting into training, validation, and testing datasets.
8. Analysis and handling of class imbalance.

### Dataset Split

| Dataset | Records |
|---|---:|
| Training | 7,000 |
| Validation | 1,500 |
| Testing | 1,500 |
| **Total** | **10,000** |

The stratified split preserves the original class distribution across all three datasets.

## Methodology

The project follows a complete machine learning development workflow:

1. Dataset collection and exploration.
2. Data cleaning and preprocessing.
3. Feature engineering and machine-type encoding.
4. Prevention of data leakage.
5. Stratified dataset splitting.
6. Class imbalance analysis and handling.
7. Training multiple machine learning algorithms.
8. Model comparison and selection.
9. Hyperparameter optimization using RandomizedSearchCV.
10. Decision threshold selection using validation data.
11. Feature importance and SHAP-based explainability.
12. Final evaluation on held-out test data.

## Machine Learning Models

Three machine learning algorithms were trained and evaluated:

- Logistic Regression
- Random Forest Classifier
- XGBoost Classifier

**Selected Model:** Tuned XGBoost Classifier

XGBoost was selected based on its validation performance, particularly its ability to identify machine failures.

### Model Optimization

- **Algorithm:** XGBoost
- **Hyperparameter Optimization:** RandomizedSearchCV
- **Cross-validation:** 5-fold Stratified Cross-Validation
- **Parameter Combinations:** 25 randomized candidates
- **Optimization Metric:** Average Precision (PR-AUC)
- **Decision Threshold:** 0.60
- **Class Imbalance Handling:** `scale_pos_weight`

The decision threshold was selected using validation data to balance precision and recall.

## Model Input Features

The final model uses the following eight input features:

1. `air_temperature`
2. `process_temperature`
3. `rotational_speed`
4. `torque`
5. `tool_wear`
6. `type_h`
7. `type_l`
8. `type_m`

The model estimates the probability of machine failure based on these input parameters.

## Final Test Results

The selected XGBoost model was evaluated on an independent test dataset containing 1,500 records, including 51 machine failure cases.

| Evaluation Metric | Test Score |
|---|---:|
| Accuracy | 98.00% |
| Precision | 69.09% |
| Recall | 74.51% |
| F1 Score | 71.70% |
| PR-AUC | 81.28% |
| ROC-AUC | 97.48% |

These results represent performance on the held-out test split of the synthetic AI4I dataset. They should not be interpreted as guaranteed real-world industrial performance.

## Explainable AI (XAI)

PredictX AI incorporates feature importance analysis and SHAP (SHapley Additive exPlanations) to understand the influence of input features on model predictions.

The most influential features in the trained model were:

1. Torque
2. Rotational speed
3. Tool wear

These features collectively account for approximately 72.44% of the model's normalized feature importance.

SHAP analysis provides additional insight into how features contribute to individual predictions and overall model behavior.

**Note:** Feature importance and SHAP values describe model behavior and associations; they do not establish causation.

## Model Inference

The repository includes a Python inference script (`predict.py`) that:

- Loads the trained XGBoost model.
- Reads the feature configuration.
- Accepts industrial sensor measurements.
- Calculates the machine failure probability.
- Applies the configured decision threshold.
- Returns the predicted result and failure probability.

The inference script can be executed locally after installing the required dependencies.

### Installation

```bash
git clone https://github.com/Keerthi1027/PredictX_AI.git

cd PredictX_AI

pip install -r requirements.txt
```

### Run Prediction

```bash
python predict.py
```

## Repository Structure

```text
PredictX_AI/
├── PredictX_AI_Development.ipynb
├── README.md
├── predict.py
├── requirements.txt
├── predictx_xgboost.json
├── feature_config.json
├── test_metrics.json
└── confusion_matrix.png
```

## Published Resources

- **GitHub Repository:** https://github.com/Keerthi1027/PredictX_AI
- **Kaggle Dataset:** https://www.kaggle.com/datasets/keerthikodali7/predictx-ai-industrial-predictive-dataset
- **Hugging Face Model:** https://huggingface.co/KPK07/predictx-ai-machine-failure-prediction

## Limitations

- The original dataset is synthetic and does not represent real-time industrial sensor measurements.
- The model is designed for binary machine failure classification.
- Predictions should not replace industrial safety systems or expert maintenance decisions.
- Real-world deployment requires validation using representative factory sensor data.
- Model performance may vary across different machines, operating conditions, and industrial environments.

## Future Improvements

- Validate the model using real-world industrial sensor datasets.
- Develop a real-time predictive monitoring interface.
- Integrate model monitoring and data drift detection.
- Explore failure-type classification using suitable labeled datasets.
- Investigate Remaining Useful Life (RUL) prediction using appropriate time-series data.
- Explore edge deployment for industrial monitoring applications.

## License and Attribution

The original AI4I 2020 Predictive Maintenance Dataset is licensed under **CC BY 4.0**.

Please refer to and cite the original dataset when reusing its data:

**Dataset DOI:** https://doi.org/10.24432/C5HS5C

The license of the original dataset is separate from the licenses applicable to the project's code and trained model.

## Author

**Keerthi Pranavi Kodali**

GitHub: https://github.com/Keerthi1027
