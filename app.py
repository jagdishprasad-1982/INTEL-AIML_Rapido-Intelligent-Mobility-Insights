import streamlit as st
import pandas as pd
import pickle

# -----------------------------
# PAGE CONFIG (MUST BE FIRST)
# -----------------------------
st.set_page_config(page_title="Rapido Intelligence", layout="wide")

# -----------------------------
# LOAD MODEL
# -----------------------------
@st.cache_resource
def load_model():
    return pickle.load(open("rapido_model.pkl", "rb"))

@st.cache_resource
def load_columns():
    return pickle.load(open("model_columns.pkl", "rb"))

model = load_model()
X_columns = load_columns()

# -----------------------------
# HEADER
# -----------------------------
st.title("🚀 Rapido Ride Cancellation Predictor")

# KPI CARDS (clean placement)
col1, col2, col3 = st.columns(3)
col1.metric("Model Accuracy", "74%")
col2.metric("Recall (Cancellation)", "60%")
col3.metric("Threshold", "0.3")

# -----------------------------
# SIDEBAR INPUTS
# -----------------------------
st.sidebar.header("Ride Inputs")

surge = st.sidebar.slider("Surge Multiplier", 1.0, 3.0, 1.2)
distance = st.sidebar.slider("Ride Distance (km)", 1, 20, 5)
hour = st.sidebar.slider("Hour of Day", 0, 23, 12)
weekend = st.sidebar.selectbox("Weekend", [0, 1])

traffic = st.sidebar.selectbox("Traffic", ["Low", "Medium", "High"])
weather = st.sidebar.selectbox("Weather", ["Clear", "Rain", "Heavy Rain"])

traffic_map = {"Low": 0, "Medium": 1, "High": 2}
weather_map = {"Clear": 0, "Rain": 1, "Heavy Rain": 2}

# -----------------------------
# INPUT CREATION
# -----------------------------
def create_input():
    input_df = pd.DataFrame([0]*len(X_columns)).T
    input_df.columns = X_columns

    input_df['surge_multiplier'] = surge
    input_df['ride_distance_km'] = distance
    input_df['hour_of_day'] = hour
    input_df['is_weekend'] = weekend
    input_df['traffic_level'] = traffic_map[traffic]
    input_df['weather_condition'] = weather_map[weather]

    return input_df

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Predict Cancellation Risk"):

    input_data = create_input()
    prob = model.predict_proba(input_data)[0][1]

    # Risk classification
    if prob > 0.30:
        risk = "🔴 High Risk"
        st.error("⚠️ High Risk of Cancellation")
    elif prob > 0.25:
        risk = "🟠 Medium Risk"
        st.warning("⚠️ Medium Risk")
    else:
        risk = "🟢 Low Risk"
        st.success("✅ Low Risk")

    st.caption(f"Model confidence is {round(prob*100,2)}%. Thresholds calibrated based on model distribution.")

    # -----------------------------
    # EXPLAINABILITY
    # -----------------------------
    st.subheader("📊 Top Risk Factors")

    feature_importance = pd.Series(model.feature_importances_, index=X_columns)
    top_features = feature_importance.sort_values(ascending=False).head(5)

    st.bar_chart(top_features)


    # -----------------------------
    # RESULT DISPLAY
    # -----------------------------
    st.subheader("📊 Prediction Result")
    st.metric("Cancellation Probability", f"{round(prob*100,2)}%")
    st.write(f"### {risk}")

    # -----------------------------
    # BUSINESS RECOMMENDATION
    # -----------------------------
    st.subheader("💡 Action Recommendation")

    if prob > 0.30:
        st.write("• Assign experienced driver")
        st.write("• Reduce surge pricing")
        st.write("• Offer incentives to rider")
    elif prob > 0.25:
        st.write("• Monitor ride closely")
        st.write("• Notify driver in advance")
    else:
        st.write("• Ride is safe to proceed")
        st.write("Raw Probability:", prob)

# -----------------------------
# STATIC INSIGHTS (OUTSIDE BUTTON)
# -----------------------------
st.subheader("📈 Key Insights")

st.write("""
- High surge increases cancellation risk  
- Traffic congestion impacts ride completion  
- Evening peak hours show higher cancellation probability  
- Risk probability : High > 0.30, Medium risk - 0.25 to 0.30, Low risk < 0.25
""")


