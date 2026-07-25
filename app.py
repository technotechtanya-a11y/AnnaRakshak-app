import streamlit as st
import pandas as pd
import numpy as np
import os
from datetime import date, timedelta
from sklearn.ensemble import RandomForestRegressor

# Page Setup
st.set_page_config(page_title="AnnaRakshak — Zero Food Waste Mess AI", page_icon="🌾", layout="wide")

# --- 1. DYNAMIC DAILY QUOTE / THOUGHT GENERATOR ---
QUOTES = [
    "“Respect for food is a respect for life, for the soil, and for the hands that cultivate it.” — Anonymous",
    "“Cutting food waste is a delicious way of saving money, helping the environment, and feeding the world.” — Tristram Stuart",
    "“Annam Brahma — Food is Divine. Do not waste what feeds a life.”",
    "“There is food for everyone's need, but not for everyone's greed.” — Mahatma Gandhi",
    "“Small reductions in kitchen waste add up to giant impacts for our planet.”",
    "“Save food today, ensure a better tomorrow for everyone.”",
    "“A plate emptied with care is a gesture of respect to the farmer.”"
]

# Pick a quote based on the day of the year so it changes automatically every day
today_index = date.today().timetuple().tm_yday % len(QUOTES)
daily_thought = QUOTES[today_index]

# --- 2. LOCAL DATA STORAGE HANDLER (CSV DATABASE) ---
DATA_FILE = "mess_history.csv"

def load_history():
    if os.path.exists(DATA_FILE):
        return pd.read_csv(DATA_FILE)
    else:
        # Initial empty dataframe schema
        return pd.DataFrame(columns=["Date", "Meal", "Attendance", "Prepared (KG)", "Consumed (KG)", "Leftover Waste (KG)"])

def save_entry(date_str, meal, attendance, prepared, consumed):
    df = load_history()
    leftover = round(max(0.0, prepared - consumed), 1)
    
    new_row = pd.DataFrame([{
        "Date": date_str,
        "Meal": meal,
        "Attendance": attendance,
        "Prepared (KG)": prepared,
        "Consumed (KG)": consumed,
        "Leftover Waste (KG)": leftover
    }])
    
    df = pd.concat([df, new_row], ignore_index=True)
    df.to_csv(DATA_FILE, index=False)
    return leftover

# --- 3. ML MODEL SETUP ---
@st.cache_resource
def train_mess_model():
    np.random.seed(42)
    n_days = 365
    
    attendance = np.random.randint(150, 500, n_days)
    is_weekend = np.random.choice([0, 1], n_days, p=[0.7, 0.3])
    meal_type = np.random.choice([0, 1, 2], n_days)
    
    multipliers = np.array([0.25, 0.45, 0.50])
    base_food = attendance * multipliers[meal_type]
    weekend_factor = np.where(is_weekend == 1, 0.85, 1.0)
    
    food_consumed_kg = base_food * weekend_factor + np.random.normal(0, 2, n_days)
    
    X = pd.DataFrame({'attendance': attendance, 'is_weekend': is_weekend, 'meal_type': meal_type})
    y = food_consumed_kg
    
    model = RandomForestRegressor(n_estimators=50, random_state=42)
    model.fit(X, y)
    return model

model = train_mess_model()

# --- HEADER SECTION ---
st.title("🌾 AnnaRakshak (अन्न रक्षक)")
st.caption("AI-Powered Smart Hostel Mess Demand Forecasting System")

# Corner for Thought of the Day
st.info(f"💭 **Thought of the Day:** {daily_thought}")

st.divider()

# --- TABS NAVIGATION ---
tab1, tab2, tab3 = st.tabs([
    "🔮 Meal Prediction Engine", 
    "📝 Daily Log Entry", 
    "📊 Mess History & Analytics"
])

# --- TAB 1: AI PREDICTION ENGINE ---
with tab1:
    st.subheader("Predict Exact Cooking Quantities")
    
    col1, col2 = st.columns(2)
    with col1:
        target_date = st.date_input("Target Date", date.today() + timedelta(days=1))
        meal_name = st.selectbox("Meal Category", ["Breakfast", "Lunch", "Dinner"])
        meal_code = {"Breakfast": 0, "Lunch": 1, "Dinner": 2}[meal_name]
        
    with col2:
        expected_attendance = st.number_input("Expected Student Attendance", min_value=10, value=350, step=10)
        is_weekend = 1 if target_date.weekday() >= 5 else 0
        if is_weekend:
            st.warning("ℹ️ Weekend detected: Prediction adjusted for reduced attendance.")

    if st.button("Calculate Zero-Waste Prep Quantity", type="primary", use_container_width=True):
        input_data = pd.DataFrame([[expected_attendance, is_weekend, meal_code]], 
                                  columns=['attendance', 'is_weekend', 'meal_type'])
        
        predicted_kg = round(float(model.predict(input_data)[0]), 1)
        traditional_kg = round(expected_attendance * [0.35, 0.60, 0.65][meal_code], 1)
        potential_waste_saved = round(traditional_kg - predicted_kg, 1)
        
        st.success(f"### Recommended Prep Quantity: **{predicted_kg} KG**")
        
        m1, m2, m3 = st.columns(3)
        m1.metric("AI Predicted Requirement", f"{predicted_kg} kg")
        m2.metric("Traditional Over-Catering", f"{traditional_kg} kg")
        m3.metric("Estimated Saved Food", f"{potential_waste_saved} kg")

# --- TAB 2: DAILY LOG ENTRY ---
with tab2:
    st.subheader("Record Daily Consumption & Waste")
    st.caption("Log meal data here to automatically record history and track hostel mess performance.")
    
    with st.form("daily_mess_form"):
        c1, c2 = st.columns(2)
        with c1:
            log_date = st.date_input("Date", date.today())
            log_meal = st.selectbox("Meal Type", ["Breakfast", "Lunch", "Dinner"])
            actual_attendance = st.number_input("Actual Attendance Count", min_value=1, value=320)
        with c2:
            prepared_kg = st.number_input("Total Food Prepared (KG)", min_value=0.0, value=150.0)
            consumed_kg = st.number_input("Total Food Consumed (KG)", min_value=0.0, value=138.0)
            
        submitted = st.form_submit_button("Save Entry to Mess Database", type="primary")
        if submitted:
            leftover = save_entry(str(log_date), log_meal, actual_attendance, prepared_kg, consumed_kg)
            st.success(f"✅ Record Saved for {log_date} ({log_meal})! Leftover: **{leftover} KG**")
            if leftover > 8.0:
                st.warning(f"⚠️ High excess detected ({leftover} KG) for this meal!")

# --- TAB 3: DATA HISTORY & STORAGE ---
with tab3:
    st.subheader("📊 Saved Per-Day & Per-Meal History")
    
    history_df = load_history()
    
    if history_df.empty:
        st.info("No records stored yet! Go to the 'Daily Log Entry' tab to add your first meal record.")
    else:
        # Summary Overview
        tot_prepared = history_df["Prepared (KG)"].sum()
        tot_consumed = history_df["Consumed (KG)"].sum()
        tot_leftover = history_df["Leftover Waste (KG)"].sum()
        
        k1, k2, k3 = st.columns(3)
        k1.metric("Total Food Prepared", f"{round(tot_prepared, 1)} kg")
        k2.metric("Total Food Consumed", f"{round(tot_consumed, 1)} kg")
        k3.metric("Total Waste Recorded", f"{round(tot_leftover, 1)} kg")
        
        st.write("---")
        st.subheader("Daily History Table")
        st.dataframe(history_df.sort_index(ascending=False), use_container_width=True)

st.divider()
st.caption("AnnaRakshak • AI-Driven Zero Food Waste System")