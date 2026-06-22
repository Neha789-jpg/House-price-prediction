# House Price Prediction using Machine Learning

## Project Overview

This project predicts house prices using machine learning techniques. Multiple regression models were trained and compared to identify the best-performing algorithm for accurate house price estimation.

The project includes data preprocessing, feature engineering, model training, evaluation, and comparison of different machine learning algorithms.

---

## Dataset Features

The dataset contains information about properties, including:

- Bedrooms
- Bathrooms
- Square footage of living area
- Lot size
- Number of floors
- Waterfront availability
- View score
- Property condition
- Basement area
- Year built
- Year renovated
- Street
- City
- State ZIP
- Sale year
- Sale month

### Target Variable

- Price

---

## Data Preprocessing

The following preprocessing steps were performed:

- Removed invalid records with house price equal to 0
- Converted categorical columns into numerical format
- Extracted sale year and sale month from date information
- Selected relevant features for model training
- Split dataset into training and testing sets

---

## Models Used

### 1. Linear Regression
A baseline regression model used for initial performance evaluation.

### 2. Random Forest Regressor
An ensemble learning model based on multiple decision trees.

### 3. CatBoost Regressor
A gradient boosting algorithm optimized for categorical features.

### 4. XGBoost Regressor
An advanced gradient boosting algorithm that delivered the best performance.

---

## Model Performance

| Model | MAE | RMSE | R² Score |
|---------|---------|---------|---------|
| Linear Regression | 207,853 | 992,911 | 0.033 |
| Random Forest | 124,642 | 254,252 | 0.565 |
| CatBoost | 115,946 | 257,934 | 0.553 |
| XGBoost | **106,193** | **217,194** | **0.683** |

### Best Model

🏆 **XGBoost Regressor**

Performance:
- MAE: 106,193
- RMSE: 217,194
- R² Score: 0.683

---

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-Learn
- XGBoost
- CatBoost
- Matplotlib
- Jupyter Notebook

---

## Project Structure

```text
house-price-prediction/
│
├── notebooks/
│   └── House_Price_Prediction.ipynb
│
├── models/
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   ├── catboost.pkl
│   └── xgboost.pkl
│
├── requirements.txt
├── README.md
└── dataset.csv
```

---


## Future Improvements

- Hyperparameter tuning
- Advanced feature engineering
- Streamlit web application deployment
- House price prediction API
- Model explainability using SHAP

---

## Author
Neha Khundiya

B.Tech Computer Science Engineering

Machine Learning | Data Science | AI Enthusiast
