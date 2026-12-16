# PredictX AI – Intelligent Industrial Predictive Maintenance

## Overview
PredictX AI is a machine learning-based predictive maintenance project that identifies potential industrial machine failures using sensor data. It uses a tuned XGBoost classifier to predict machine failure and applies explainable AI techniques to understand influential sensor parameters.

## Problem Statement
Unexpected industrial machine failures can lead to production downtime, maintenance costs, and operational disruptions. PredictX AI explores how machine learning can identify failure patterns from industrial sensor measurements and support proactive maintenance decisions.

## Dataset
- **Source:** AI4I 2020 Predictive Maintenance Dataset
- **Records:** 10,000
- **Target:** Machine failure (binary classification)
- **Features:** Air temperature, process temperature, rotational speed, torque, tool wear, and machine type.

Original dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

Original dataset DOI: 10.24432/C5HS5C

The AI4I dataset is synthetic and does not represent live factory telemetry.

## Methodology
1. Data cleaning and preprocessing.
2. Feature engineering and machine-type encoding.
3. Removal of identifiers and failure-mode columns to prevent data leakage.
4. Stratified training, validation, and test splitting.
5. Class imbalance handling.
6. Training and comparison of Logistic Regression, Random Forest, and XGBoost.
7. Hyperparameter tuning using RandomizedSearchCV.
8. Classification threshold selection.
9. Feature importance and SHAP-based explainability.
10. Final evaluation on held-out test data.

## Model
**Selected model:** Tuned XGBoost Classifier

**Decision threshold:** 0.60

The model uses eight input features to estimate the probability of machine failure.

## Final Test Results

| Metric | Score |
|---|---:|
| Accuracy | 0.9800 |
| Precision | 0.6909 |
| Recall | 0.7451 |
| F1 Score | 0.7170 |
| PR-AUC | 0.8128 |
| ROC-AUC | 0.9748 |

The test set contains 1,500 records, including 51 failure cases.

## Explainable AI
Feature importance and SHAP analysis identify torque, rotational speed, and tool wear as influential features in the model's predictions.

These relationships indicate model associations, not proof of causation.

## Repository Structure

PredictX_AI/
├── PredictX_AI_Development.ipynb
├── README.md
├── predict.py
├── requirements.txt
├── predictx_xgboost.json
├── feature_config.json
├── test_metrics.json
└── confusion_matrix.png


## Limitations
- The dataset is synthetic.
- The model is trained for binary machine failure classification.
- Predictions should not be treated as a replacement for industrial safety systems or expert maintenance decisions.
- Real-world deployment requires validation on representative factory data.

## Future Improvements
- Validate on real industrial sensor datasets.
- Develop a real-time predictive monitoring interface.
- Add model monitoring and drift detection.
- Explore failure-type classification and remaining useful life prediction using suitable datasets.

## License and Attribution
The original AI4I 2020 dataset is licensed under CC BY 4.0. Please cite the original dataset when reusing it.

## Author
**Keerthi Pranavi Kodali**

GitHub: https://github.com/Keerthi1027
