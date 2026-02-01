# Bank Marketing Prediction -- Machine Learning

##  Project Overview

This project predicts whether a customer will subscribe to a **bank term
deposit** based on marketing campaign data.\
It implements a **production-style machine learning pipeline** with
preprocessing, model training, evaluation, and model persistence.

The dataset is **already separated**: - **bank-full.csv** → Training
data\
- **bank.csv** → Test data

------------------------------------------------------------------------

## Problem Statement

Given customer demographic and campaign-related features, predict:

-   **yes** → Customer subscribes to a term deposit\
-   **no** → Customer does not subscribe

This is a **binary classification problem** with **imbalanced classes**.

------------------------------------------------------------------------

## ML Approach

### 🔹 Preprocessing

-   Numeric features → StandardScaler
-   Categorical features → OneHotEncoder
-   Implemented using ColumnTransformer

### 🔹 Model

-   Logistic Regression\
-   class_weight="balanced" to handle class imbalance

### 🔹 Pipeline

An end-to-end Scikit-learn Pipeline ensures: - Same preprocessing for
training and testing - No data leakage - Clean and reusable code

------------------------------------------------------------------------

## Production Logic

The project uses saved-model logic:

-   If model exists → load it\
-   Else → train and save model

This avoids unnecessary retraining and mimics real-world ML systems.

------------------------------------------------------------------------

## Technologies Used

-   Python
-   Pandas
-   NumPy
-   Scikit-learn
-   Joblib

------------------------------------------------------------------------

## Project Structure


```text
Bank-Marketing-ML/
|
├── .gitignore
├── README.md
├── main.py
├── requirements.txt
|
├── data/
│   ├── bank-full.csv
│   ├── bank.csv
│   └── bank-names.txt
|
└── notebooks/
    ├── 01_data_understanding.ipynb
    ├── 02_EDA.ipynb
    ├── 03_preprocessing.ipynb
    └── 04_Train_Model.ipynb
```
  

------------------------------------------------------------------------

## How to Run

``` bash
pip install -r requirements.txt
python main.py
```

------------------------------------------------------------------------

## Evaluation Metrics

-   Accuracy
-   Precision
-   Recall
-   F1-score

Focus is given to **recall for "yes"**, as missing potential customers
is costly.

------------------------------------------------------------------------

## Key Learnings

-   Handling imbalanced data
-   Building production ML pipelines
-   Model persistence using joblib
-   Clean evaluation practices

------------------------------------------------------------------------

## Author

Dhruv Kashyap\
Aspiring Data Scientist \| Python \| Machine Learning
