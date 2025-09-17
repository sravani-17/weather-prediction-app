import streamlit as st
import pandas as pd
import joblib

# Load trained model
model = joblib.load("forest_model.pkl")

st.title("🌍 Global Temperature Prediction App")

st.write("Upload a CSV file with columns:")
st.write("`LandAverageTemperature`, `LandMaxTemperature`, `LandMinTemperature`")

uploaded_file = st.file_uploader("Upload your weather dataset (CSV)", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data Preview")
    st.write(df.head())

    required_columns = ["LandAverageTemperature", "LandMaxTemperature", "LandMinTemperature"]

    if all(col in df.columns for col in required_columns):
        x_new = df[required_columns]
        predictions = model.predict(x_new)

        st.subheader("Predicted LandAndOceanAverageTemperature")
        df["Predicted_Temp"] = predictions
        st.write(df[["LandAverageTemperature", "LandMaxTemperature", "LandMinTemperature", "Predicted_Temp"]].head())

        # Option to download
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")
    else:
        st.error("❌ Uploaded CSV must contain the required columns.")
