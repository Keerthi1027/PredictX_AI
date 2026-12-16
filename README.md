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

