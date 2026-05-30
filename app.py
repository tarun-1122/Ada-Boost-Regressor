
import streamlit as st
import pandas as pd
import numpy as np
import os
import pickle

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import AdaBoostRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

import matplotlib.pyplot as plt
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
CLEAN_DIR = os.path.join(BASE_DIR, "data", "cleaned")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(RAW_DIR, exist_ok=True)
os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

st.set_page_config(page_title="AdaBoost Regressor", layout="wide")
st.title("AdaBoost Regression with Diabetes Dataset")

st.header("1. Data Ingestion")

@st.cache_data
def load_data():
    data = load_diabetes(as_frame=True)
    df = data.frame
    raw_path = os.path.join(RAW_DIR, "diabetes_dataset.csv")
    df.to_csv(raw_path, index=False)
    np.random.seed(42)
    for col in df.columns[:-1]:
        df.loc[df.sample(frac=0.1).index, col] = np.nan
    return df

df = load_data()
st.success("Diabetes Dataset Loaded Successfully")
st.dataframe(df, use_container_width=True)

st.header("2. Data Cleaning")
strategy = st.selectbox("Missing Value Strategy", ["Mean", "Median", "Most Frequent", "Drop Rows"])

df_clean = df.copy()

if strategy == "Drop Rows":
    df_clean = df_clean.dropna()
else:
    fill_map = {"Mean": "mean", "Median": "median", "Most Frequent": "most_frequent"}
    imputer = SimpleImputer(strategy=fill_map[strategy])
    cols = df_clean.select_dtypes(include=np.number).columns
    df_clean[cols] = imputer.fit_transform(df_clean[cols])

st.dataframe(df_clean, use_container_width=True)

if st.button("Save Cleaned Dataset"):
    path = os.path.join(CLEAN_DIR, "cleaned_diabetes_dataset.csv")
    df_clean.to_csv(path, index=False)
    st.success("Dataset Saved Successfully")

st.header("3. Load Cleaned Dataset")

files = [f for f in os.listdir(CLEAN_DIR) if "diabetes_dataset" in f]
if not files:
    st.warning("No cleaned dataset found")
    st.stop()

file = st.selectbox("Select Dataset", files)
data = pd.read_csv(os.path.join(CLEAN_DIR, file))

X = data.drop(columns=["target"])
y = data["target"]

st.sidebar.header("Model Settings")
number_of_random_search_iterations = st.sidebar.slider("Randomized Search Iterations", 5, 50, 20)
number_of_cross_validation_folds = st.sidebar.slider("CV Folds", 2, 10, 5)
test_dataset_size = st.sidebar.slider("Test Dataset Size", 0.1, 0.5, 0.25)
random_seed = st.sidebar.slider("Random Seed", 1, 100, 42)

scaler = StandardScaler()
X = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_dataset_size, random_state=random_seed)

parameter_grid = {
    "n_estimators": [50,100,200,300,500],
    "learning_rate": [0.01,0.1,0.5,1.0,2.0]
}

st.header("4. Randomized Search CV Training")

adaboost_model = AdaBoostRegressor(random_state=random_seed)

random_search = RandomizedSearchCV(
    estimator=adaboost_model,
    param_distributions=parameter_grid,
    n_iter=number_of_random_search_iterations,
    cv=number_of_cross_validation_folds,
    random_state=random_seed,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

model = random_search.best_estimator_
predictions = model.predict(X_test)

st.success(f"R² Score: {r2_score(y_test, predictions):.4f}")
st.write("MSE:", mean_squared_error(y_test, predictions))
st.write("MAE:", mean_absolute_error(y_test, predictions))
st.write("Best Hyperparameters:", random_search.best_params_)

st.header("5. Feature Importance")
feature_importance_dataframe = pd.DataFrame({
    "Feature": data.drop(columns=["target"]).columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

fig, ax = plt.subplots(figsize=(10,6))
sns.barplot(data=feature_importance_dataframe, x="Importance", y="Feature", ax=ax)
st.pyplot(fig)

st.header("6. Save Model")
model_path = os.path.join(MODEL_DIR, "adaboost_regressor.pkl")
with open(model_path, "wb") as f:
    pickle.dump(model, f)

st.success(f"Model Saved At: {model_path}")

st.header("7. Sample Predictions")
sample_predictions = pd.DataFrame({
    "Actual": y_test.values[:10],
    "Predicted": predictions[:10]
})
st.dataframe(sample_predictions, use_container_width=True)
