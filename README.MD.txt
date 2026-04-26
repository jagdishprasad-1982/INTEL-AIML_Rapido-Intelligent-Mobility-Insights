# 🚀 Rapido Ride Cancellation Prediction System

## 📌 Overview
This project predicts the likelihood of ride cancellation using machine learning and provides actionable insights for operational decision-making.

The system is deployed using Streamlit, allowing real-time prediction based on ride conditions such as surge pricing, traffic, and weather.

---

#Project Structure
rapido/
│
├── app.py
├── rapidomain.py
├── rapido_model.pkl
├── model_columns.pkl
├── requirements.txt
├── README.md

## 🎯 Business Problem
Ride cancellations impact:
- Revenue loss
- Customer dissatisfaction
- Driver inefficiency

The goal is to:
👉 Predict cancellation risk BEFORE the ride starts  
👉 Enable proactive decision-making  

---

## 🧠 Solution Approach

### 1. Data Processing
- Merged datasets: bookings, customers, drivers
- Handled missing values
- Removed duplicate columns (_x, _y)
- Feature engineering (time, behavior, ride metrics)

---

### 2. Target Engineering
Converted multi-class problem into binary:
- 1 → Cancelled
- 0 → Not Cancelled

---

### 3. Feature Engineering
Key features:
- Surge Multiplier
- Traffic Level
- Weather Condition
- Ride Distance
- Time Features

Removed leakage features:
- actual_ride_time
- cancellation_rate
- completed_rides

---

### 4. Model Building
- Algorithm: Random Forest Classifier
- Class imbalance handled using class_weight
- Evaluation metrics:
  - Precision
  - Recall
  - F1-score

---

### 5. Model Optimization

#### 🔥 Threshold Tuning
Default threshold (0.5) was not suitable.

Observed:
- Probabilities ranged between 0.2–0.35

Solution:
- Calibrated thresholds:
  - Low Risk: < 0.25
  - Medium Risk: 0.25 – 0.32
  - High Risk: > 0.32

👉 Improved recall for cancellation detection

---

## 📊 Model Performance

| Metric | Value |
|------|--------|
| Accuracy | 74% |
| Recall (Cancellation) | 60% |
| Precision | 46% |

---

## 🖥️ Streamlit Dashboard Features

- Real-time prediction
- Risk categorization (Low / Medium / High)
- Probability display
- Business recommendations
- Key insights
- Feature importance visualization

---

## 💡 Business Impact

The system enables:
- Early detection of risky rides
- Driver allocation optimization
- Surge pricing control
- Reduced cancellation rate

---

## ⚙️ Tech Stack

- Python
- Pandas / NumPy
- Scikit-learn
- Streamlit

---

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt


#Run streamlit display

streamlit run app.py

