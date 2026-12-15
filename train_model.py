import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor

print("Membaca dataset...")

train = pd.read_csv("train.csv")

X = train.drop("SalePrice", axis=1)
y = train["SalePrice"]

# Pisahkan fitur numerik dan kategorikal
numeric_features = X.select_dtypes(
    include=["int64", "float64"]
).columns

categorical_features = X.select_dtypes(
    include=["object"]
).columns

# Preprocessing numerik
numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

# Preprocessing kategorikal
categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Gabungkan preprocessing
preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

# Random Forest baseline
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42,
    n_jobs=-1
)

final_model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", model)
])

print("Melatih model...")

# Train menggunakan seluruh data
final_model.fit(X, y)

print("Menyimpan model...")

joblib.dump(final_model, "house_price_model.pkl")

print("================================")
print("Model berhasil dibuat ulang!")
print("File: house_price_model.pkl")
print("================================")