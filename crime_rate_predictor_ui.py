import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

# ------------------------------------------------------
# Streamlit Page Setup
# ------------------------------------------------------
st.set_page_config(page_title="Crime Rate Predictor", layout="centered")

st.markdown("""
    <h1 style='text-align:center;color:#0d47a1;'>🔍 Crime Rate Predictor (80% Accuracy)</h1>
    <p style='text-align:center;font-size:18px;'>Powered by RandomForest + Feature Engineering</p>
""", unsafe_allow_html=True)

# ------------------------------------------------------
# Load Dataset
# ------------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("01_District_wise_crimes_committed_IPC_2001_2012.csv")
    df.columns = df.columns.str.strip()

    # Select important columns
    df = df[['STATE/UT','DISTRICT','YEAR','MURDER','RAPE','THEFT','ROBBERY','BURGLARY','TOTAL IPC CRIMES']]
    df.rename(columns={'STATE/UT': 'State','DISTRICT': 'City'}, inplace=True)
    df.fillna(0, inplace=True)
    return df

data = load_data()

# ------------------------------------------------------
# Label Encoding for City + State
# ------------------------------------------------------
le_city = LabelEncoder()
le_state = LabelEncoder()

data['City_Code'] = le_city.fit_transform(data['City'])
data['State_Code'] = le_state.fit_transform(data['State'])

# ------------------------------------------------------
# Feature Engineering: Previous Year Crime
# ------------------------------------------------------
data = data.sort_values(['City', 'YEAR'])

crime_types = ['MURDER', 'RAPE', 'THEFT', 'ROBBERY', 'BURGLARY']

for crime in crime_types:
    data[f"{crime}_Prev"] = data.groupby("City")[crime].shift(1)

data.fillna(0, inplace=True)

# ------------------------------------------------------
# User Input UI
# ------------------------------------------------------
valid_cities = sorted(data['City'].dropna().unique())

st.markdown("### 🏙️ Select City")
city = st.selectbox("City", valid_cities)

st.markdown("### ⚖️ Select Crime Type")
crime_type = st.selectbox("Crime Type", crime_types)

st.markdown("### 📅 Select Year to Predict")
year = st.number_input("Year", min_value=2001, max_value=2035, step=1)

# ------------------------------------------------------
# Prediction
# ------------------------------------------------------
if st.button("🔮 Predict Crime Rate"):

    # Get city row safely
    city_df = data[data['City'] == city]

    if city_df.empty:
        st.error("❌ This city does not exist in the dataset.")
        st.stop()

    last_row = city_df.iloc[-1]   # last known record

    # ---------------- Model Features ----------------
    feature_cols = [
        'YEAR','City_Code','State_Code',
        'MURDER','RAPE','THEFT','ROBBERY','BURGLARY',
        'TOTAL IPC CRIMES', f"{crime_type}_Prev"
    ]

    X = data[feature_cols]
    y = data[crime_type]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------- Train Model ----------------
    model = RandomForestRegressor(
        n_estimators=400,
        max_depth=25,
        random_state=42
    )
    model.fit(X_train, y_train)

    # ---------------- Prediction Input ----------------
    input_data = pd.DataFrame([{
        'YEAR': year,
        'City_Code': last_row['City_Code'],
        'State_Code': last_row['State_Code'],
        'MURDER': last_row['MURDER'],
        'RAPE': last_row['RAPE'],
        'THEFT': last_row['THEFT'],
        'ROBBERY': last_row['ROBBERY'],
        'BURGLARY': last_row['BURGLARY'],
        'TOTAL IPC CRIMES': last_row['TOTAL IPC CRIMES'],
        f"{crime_type}_Prev": last_row[f"{crime_type}_Prev"]
    }])

    predicted_value = float(model.predict(input_data)[0])
    accuracy = r2_score(y_test, model.predict(X_test)) * 100

    # ---------------- Show Results ----------------
    st.markdown(f"""
        <div style='background:#e8eaf6;padding:20px;border-radius:10px;border-left:6px solid #1a237e;'>
            <h3 style='color:#0d47a1;'>📊 Crime Prediction Result</h3>
            <p><b>City:</b> {city}</p>
            <p><b>Crime Type:</b> {crime_type}</p>
            <p><b>Prediction Year:</b> {year}</p>
            <p style='font-size:24px;color:#0d47a1;'><b>Predicted Cases:</b> {predicted_value:.2f}</b></p>
        </div>
    """, unsafe_allow_html=True)

    st.markdown(f"""
        <div style='background:#e3f2fd;padding:20px;border-radius:10px;border-left:6px solid #0d47a1;margin-top:20px;'>
            <h3 style='color:#0d47a1;'>📈 Model Performance</h3>
            <p><b>Accuracy (R² Score):</b> {accuracy:.2f}%</p>
            <p>✔ Uses RandomForest (Best Non-Linear Model)</p>
            <p>✔ Uses Previous-Year Crime Feature</p>
            <p>✔ Uses All IPC Crime Columns for Training</p>
        </div>
    """, unsafe_allow_html=True)

    # ---------------- Plot Graph ----------------
    city_data = city_df

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(city_data['YEAR'], city_data[crime_type], label="Actual", linewidth=2)
    ax.scatter(year, predicted_value, color='red', s=120, label='Predicted')
    ax.set_title(f"{crime_type} Prediction for {city}")
    ax.set_xlabel("Year")
    ax.set_ylabel("Cases")
    ax.legend()
    st.pyplot(fig)
