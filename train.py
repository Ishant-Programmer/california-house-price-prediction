import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

MODEL_FILE = "models/housing_price_model.pkl"
PIPELINE_FILE = "models/preprocessor.pkl"

def build_pipeline(num_attribs, cat_attribs):
    # For numerical columns
    num_pipeline=Pipeline([
        ("impute",SimpleImputer(strategy="median")),
        ("scaler",StandardScaler())
    ])

    # For categorical columns
    cat_pipeline=Pipeline([
        ("onehot",OneHotEncoder(handle_unknown="ignore"))
    ])

    # Construct the full pipeline
    full_pipeline=ColumnTransformer([
        ("num",num_pipeline,num_attribs),
        ("cat",cat_pipeline,cat_attribs)
    ])
    return full_pipeline

# Load the dataset
housing = pd.read_csv("data/raw/housing.csv")

# Create an income category column just for stratified sampling 
# median_income is heavily skewed, so a plain random split can end up
# with a test set that doesn't represent the full income range well
housing["income_cat"] = pd.cut(housing["median_income"],
                             bins=[0,1.5,3.0,4.5,6.0,np.inf],
                             labels=[1,2,3,4,5])

# Create a stratified test set based on income category
split=StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
for train_index, test_index in split.split(housing, housing["income_cat"]):
    housing.loc[test_index].drop("income_cat",axis=1).to_csv("data/raw/input.csv",index=False) # Saving test set separately, used later for inference
    housing=housing.loc[train_index].drop("income_cat",axis=1)

# Labels and Features
housing_labels = housing["median_house_value"].copy()
housing_features = housing.drop("median_house_value",axis=1)

# num_attribs and cat_attribs
num_attribs = housing_features.drop("ocean_proximity",axis=1).columns.tolist()
cat_attribs = ["ocean_proximity"]

pipeline = build_pipeline(num_attribs,cat_attribs)  # Contains the full_pipeline returned by the function
housing_prepared=pipeline.fit_transform(housing_features)
# Contains processed numerical columns and one-hot encoded columns (all processed features in housing_prepared)

model = RandomForestRegressor(n_estimators=100,random_state=42)
model.fit(housing_prepared,housing_labels) # Model learning

# Check performance using cross validation on the training set
scores=cross_val_score(model,housing_prepared,housing_labels,scoring="neg_root_mean_squared_error",cv=10)
rmse_scores=-scores
print("Cross validation RMSE:",rmse_scores.mean())

os.makedirs("models",exist_ok=True)
joblib.dump(model, MODEL_FILE)  # Saves the trained model
joblib.dump(pipeline, PIPELINE_FILE) # Saves the pipeline
print("Model is trained and saved")
