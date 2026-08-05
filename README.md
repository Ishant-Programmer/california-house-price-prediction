# 🏡 California House Price Prediction

A complete end-to-end Machine Learning project that predicts the median house value of California districts using housing characteristics and location-based features.

The project demonstrates the complete ML workflow—from exploratory data analysis and preprocessing to model training, evaluation, model persistence, and deployment through an interactive Streamlit web application.


### 🚀 Live Demo

**Try the application here:** 

https://california-house-price-prediction-ishant.streamlit.app/

**Tech Stack:** Python • Pandas • NumPy • Scikit-learn • Streamlit • Joblib • Matplotlib • Seaborn

---

## Project Overview

The objective of this project is to build a regression model capable of estimating the median house value of a California district based on demographic, geographic, and housing-related attributes.

The project includes:

- Exploratory Data Analysis (EDA)
- Data preprocessing using Scikit-learn Pipelines
- Stratified Train-Test Split
- Feature Engineering & Encoding
- Random Forest Regression
- Cross Validation
- Model Serialization using Joblib
- Interactive Streamlit Web Application

---

## Project Structure

```text
california-house-price-prediction
│
├── data
│   ├── housing.csv
│   └── input.csv
│
├── models
│   └── (generated after running train.py)
│   
│
├── notebooks
│   └── 01_housing_price_prediction.ipynb
│
├── screenshots
│   ├── app_home.png
│   ├── budget_prediction.png
│   ├── input_summary.png
│   ├── midrange_prediction.png
│   └── premium_prediction.png
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Dataset

**Dataset:** California Housing Prices

The dataset contains housing information collected from California districts, including:

- Longitude
- Latitude
- Housing Median Age
- Total Rooms
- Total Bedrooms
- Population
- Households
- Median Income
- Ocean Proximity
- Median House Value (Target)

---

## Machine Learning Workflow

### 1. Exploratory Data Analysis

The notebook includes:

- Dataset inspection
- Missing value analysis
- Statistical summary
- Distribution plots
- Correlation analysis
- Heatmap visualization

---

### 2. Data Preprocessing

The preprocessing pipeline performs:

- Median Imputation for missing numerical values
- Standard Scaling of numerical features
- One-Hot Encoding of categorical features
- ColumnTransformer for combining numerical and categorical pipelines

---

### 3. Train-Test Split

Instead of a random split, Stratified Shuffle Split was used based on income categories to preserve the distribution of median income across both training and testing datasets.

---

### 4. Model Training

Model Used:

- Random Forest Regressor

The model is trained using the processed features generated from the preprocessing pipeline.

---

### 5. Model Evaluation

The model is evaluated using 10-Fold Cross Validation. 
**Average Cross Validation RMSE:**49432.12

---

### 6. Model Persistence

The trained model and preprocessing pipeline are saved using Joblib.

Saved files:

- housing_price_model.pkl
- preprocessor.pkl

These files are loaded directly by the Streamlit application during inference.

---

# Streamlit Application

The project also includes an interactive web application built using Streamlit.

Users can:

- Enter housing details
- Predict house prices
- View an input summary
- Categorize predictions into:
  - Budget Segment
  - Mid-Range Segment
  - Premium Segment

---

# Application Preview

## Home Screen

![Home Screen](screenshots/app_home.png)

---

## Budget Prediction

![Budget Prediction](screenshots/budget_prediction.png)

---

## Input Summary

![Input Summary](screenshots/input_summary.png)

---

## Mid-Range Prediction

![Mid Range Prediction](screenshots/midrange_prediction.png)

---

## Premium Prediction

![Premium Prediction](screenshots/premium_prediction.png)

---

# Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit

---

# Installation

Clone the repository

```bash
git clone https://github.com/Ishant-Programmer/california-house-price-prediction.git
```

Move into the project directory

```bash
cd california-house-price-prediction
```

Install dependencies

```bash
pip install -r requirements.txt
```

---

# Train the Model

```bash
python train.py
```

This will:

This will:

- Train the Random Forest Regression model
- Evaluate it using 10-fold Cross Validation
- Save the trained model (`housing_price_model.pkl`)
- Save the preprocessing pipeline (`preprocessor.pkl`)

The model files are generated automatically inside the `models/` directory after training.

---

# Run the Application

```bash
streamlit run app.py
```

---

# Future Improvements

Possible future enhancements include:

- Hyperparameter tuning using GridSearchCV
- Feature engineering with additional derived attributes
- Comparison with Gradient Boosting and XGBoost models
- Interactive visualizations

---

# Author

**Ishant Singh**

GitHub: *https://github.com/Ishant-Programmer*

LinkedIn: *https://www.linkedin.com/in/ishant-singh-735204328/*

---
