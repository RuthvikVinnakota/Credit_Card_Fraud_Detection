1# Credit Card Fraud Detection System

A machine learning application built with Python to detect fraudulent financial transactions from highly imbalanced datasets using a Random Forest Classifier.

## Project Overview

Credit card fraud is a major concern for financial institutions. This project implements an end-to-end data science and machine learning workflow to accurately classify transactions as legitimate or fraudulent. Because fraud cases are extremely rare compared to normal transactions, the pipeline incorporates specialized evaluation metrics (like Precision, Recall, F1-Score, and the Matthews Correlation Coefficient) to measure true model performance rather than relying solely on accuracy.

## Tech Stack

* **Language:** Python
* **Libraries:** 
  * `pandas`, `numpy` for data manipulation and preprocessing
  * `scikit-learn` for machine learning modeling and evaluation
  * `matplotlib`, `seaborn` for exploratory data analysis and visualization

## Features

* **Exploratory Data Analysis (EDA):** Analyzes transaction distributions, class imbalance ratios, and correlation matrices.
* **Data Preprocessing:** Splits dataset into training and testing subsets with feature-target segregation and handling of missing data via imputation.
* **Machine Learning Model:** Trains a robust `RandomForestClassifier` to recognize complex patterns indicating fraudulent behavior.
* **Comprehensive Evaluation:** Computes and visualizes multiple performance indicators:
  * Accuracy Score
  * Precision & Recall
  * F1-Score
  * Matthews Correlation Coefficient (MCC)
  * Confusion Matrix Heatmap

## Project Structure

```text
├── Credit_Card_Fraud_Detection.py    # Main script containing the end-to-end pipeline
├── creditcard.csv                    # Dataset (Place your CSV file in the root directory)
└── README.md                         # Project documentation

```

## Getting Started

### Prerequisites

Ensure you have Python installed along with the required packages:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn

```

### Dataset

1. Obtain the credit card transaction dataset (typically formatted as `creditcard.csv`).
2. Place the CSV file in the same directory as the script.

### Running the Project

Execute the Python script from your terminal or IDE:

```bash
python Credit_Card_Fraud_Detection.py

```

## Model Evaluation Metrics

Due to heavy class imbalance, the script reports metrics that highlight how well the model catches fraud without generating excessive false positives:

* **Confusion Matrix:** Provides a breakdown of True Positives, True Negatives, False Positives, and False Negatives.
* **Precision/Recall:** Balances the trade-off between missing actual fraud cases and flagging false alarms.
* **MCC:** Offers a high-quality measure even for severely imbalanced binary classifications.

```

```
