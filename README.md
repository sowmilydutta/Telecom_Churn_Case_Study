# Telecom Customer Churn Prediction

## 🚀 Project Overview

This project aims to analyze customer-level data for a leading telecom firm, build predictive machine learning models to identify customers at high risk of churn, and determine the key indicators driving churn behavior.

The telecommunications industry faces high competition, resulting in an annual churn rate of 15–25%. Given that customer retention is significantly cheaper than acquisition, identifying potential churners in advance is a critical business objective.

### Business Objectives

1.  **Retention Focus:** Identify and retain high-value, high-profitable customers.
2.  **Prediction:** Build robust predictive models to forecast customer churn (churn probability = 1).
3.  **Indicator Analysis:** Identify the main features and usage patterns that serve as leading indicators of churn.

---

## ⚙️ Repository Setup and Requirements

To run the analysis and models, ensure you have the required Python libraries installed.

### Prerequisites

*   Python 3.8+
*   The original datasets (`train.csv`, `test.csv`, `data_dictionary.csv`) must be present in the project directory.

### Installation

Use `pip` to install the necessary packages:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn imbalanced-learn xgboost missingno
```

### Key Libraries Used

| Library | Purpose |
| :--- | :--- |
| `pandas`, `numpy` | Data manipulation and numerical operations. |
| `sklearn.model_selection` | Train-test split, Cross-validation, Hyperparameter tuning (`GridSearchCV`). |
| `sklearn.preprocessing` | Feature Scaling (`StandardScaler`), Imputation (`SimpleImputer`). |
| `sklearn.decomposition` | Dimensionality Reduction (`PCA`). |
| `imblearn.over_sampling` | Handling class imbalance (`SMOTE`). |
| `sklearn.linear_model` | Baseline modeling (`LogisticRegression`). |
| `sklearn.ensemble` | Advanced modeling (`RandomForestClassifier`). |
| `xgboost` | High-performance modeling (`XGBClassifier`). |
| `matplotlib`, `seaborn` | Data visualization and exploratory data analysis (EDA). |

---

## 📈 Methodology

The analysis followed a rigorous process covering data cleaning, extensive feature engineering, handling class imbalance, and advanced modeling techniques.

### 1. Data Cleaning and Preprocessing

*   **Duplicate Handling:** Removed duplicate rows from both training and test datasets.
*   **Constant Columns:** Dropped columns exhibiting constant variance (single unique value).
*   **Missing Value Imputation (Recharge Data):** Missing values in recharge-related columns (`total_rech_data_*`, `max_rech_data_*`, `av_rech_amt_data_*`) were imputed with `0`, as `NaN` logically indicated no recharge occurred.
*   **High Missingness Drop:** Columns related to Facebook/Night Pack usage (`fb_user_*`, `night_pck_user_*`) were dropped due to approximately 46% missing data, which was deemed too high for reliable imputation.

### 2. Feature Engineering & Selection

*   **Tenure Bucketing:** The `aon` (age on network in days) feature was converted into `tenure` categories (e.g., `0_1_year`, `5_12_year`). Visualization showed a clear trend: **churn decreases significantly as tenure increases.**
*   **Correlation Reduction:** Highly correlated and redundant aggregated features (e.g., `loc_og_mou_*`, `std_og_mou_*`, `total_og_mou_*`) were dropped to simplify the model and mitigate multicollinearity.
*   **Good Phase Aggregation (Months 6 & 7):** Since the churn observation period is Month 8, customer behavior during the "good phase" (Months 6 and 7) was crucial. Features across Month 6 and Month 7 were averaged (e.g., `arpu_avg_67`) to create stable, representative metrics.
*   **Outlier Treatment:** Continuous variables were capped using the 1st and 99.9th percentiles to minimize the influence of extreme outliers.
*   **One-Hot Encoding:** The categorical `tenure` feature was converted using `get_dummies`.

### 3. Scaling and Imbalance Handling

*   **Standard Scaling:** All continuous features were scaled using `StandardScaler`.
*   **Class Imbalance:** The target variable (`churn_probability`) was highly imbalanced (approx. 90% retention, 10% churn). To prevent the models from being biased toward the majority class, **SMOTE (Synthetic Minority Over-sampling Technique)** was applied to the training set to balance the classes.

---

## 🤖 Modeling and Evaluation

Given the business objective of identifying high-risk churners, **Recall (Sensitivity)** was prioritized as the primary performance metric. High recall ensures that we minimize False Negatives (FN), meaning fewer actual churners are missed by the model.

### Dimensionality Reduction (PCA)

Principal Component Analysis (PCA) was applied to reduce complexity and improve model training speed. We retained components explaining 95% of the total variance, which resulted in a reduction of features from over 80 to approximately 50 components.

### Models Tested

We built and tuned several models, including Logistic Regression (as a baseline), Random Forest, and XGBoost.

| Model Type | Feature Selection/Tuning | Accuracy (Test) | Recall (Test) | Note |
| :--- | :--- | :--- | :--- | :--- |
| **1. Logistic Regression** | RFE (Top 20 Features) | 84.32% | 65.05% | Strong baseline accuracy, but low recall. |
| **1.2. Logistic Regression** | PCA + GridSearch Tuning | 78.96% | 87.06% | Significantly higher recall after PCA/Tuning. |
| **2. Random Forest** | PCA + RandomSearch Tuning | N/A | N/A | Tuning error encountered in notebook. |
| **3. XGBoost Classifier** | PCA + GridSearch Tuning | **88.96%** | **70.68%** | Best overall performance (High Accuracy & Balanced Recall). |

### Conclusion: Best Model

The **XGBoost Classifier** model, trained on PCA components and tuned using `GridSearchCV`, provided the most balanced and highest performance:

*   **Test Accuracy:** 88.96%
*   **Test Recall (Sensitivity):** 70.68%

While the Logistic Regression model with PCA achieved a higher recall (87%), its lower accuracy (78.96%) suggests it generated many False Positives (predicting churn when none occurred). The XGBoost model strikes a better balance, making it the preferred choice for deployment.

---
19827,0
...
```
