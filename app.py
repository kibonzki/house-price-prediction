import streamlit as st
import pandas as pd
import joblib

# Load model dan dataset
model = joblib.load("house_price_model.pkl")
test = pd.read_csv("test.csv")

# Konfigurasi halaman
st.set_page_config(
    page_title="Prediksi Harga Rumah",
    page_icon="🏠",
    layout="centered"
)

st.title("🏠 Prediksi Harga Rumah")
st.write(
    "Aplikasi prediksi harga rumah menggunakan "
    "Random Forest Regression."
)

st.divider()

# Pilih rumah
house_id = st.selectbox(
    "Pilih ID Rumah",
    test["Id"].tolist()
)

# Ambil satu data rumah
selected_house = test[test["Id"] == house_id].copy()

# Prediksi
prediction = model.predict(selected_house)[0]

# Hasil
st.subheader("Hasil Prediksi")

st.metric(
    "Estimasi Harga Rumah",
    f"${prediction:,.2f}"
)

# Tampilkan beberapa karakteristik
st.subheader("Karakteristik Rumah")

display_columns = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "TotalBsmtSF",
    "FullBath",
    "YearBuilt"
]

available_columns = [
    col for col in display_columns
    if col in selected_house.columns
]

characteristics = selected_house[available_columns].T
characteristics.columns = ["Nilai"]

st.dataframe(characteristics)