import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(page_title="Student Performance Predictor", page_icon="🎓")
st.title("🎓 Student Performance Predictor")
st.caption("Predict exam marks from study hours and attendance (Linear Regression)")


@st.cache_data
def make_data(n=300):
    rng = np.random.default_rng(42)
    hours = rng.uniform(0, 10, n)
    attendance = rng.uniform(50, 100, n)
    marks = 6 * hours + 0.35 * attendance + 5 + rng.normal(0, 4, n)
    return pd.DataFrame({
        "Study Hours": hours.round(1),
        "Attendance": attendance.round(1),
        "Marks": np.clip(marks, 0, 100).round(1),
    })


@st.cache_resource
def train(df):
    X = df[["Study Hours", "Attendance"]]
    y = df["Marks"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression().fit(X_tr, y_tr)
    return model, r2_score(y_te, model.predict(X_te))


df = make_data()
model, score = train(df)

st.subheader("Enter student details")
hours = st.slider("Study hours per day", 0.0, 10.0, 4.0, 0.5)
attendance = st.slider("Attendance (%)", 50, 100, 80)

if st.button("Predict marks", type="primary"):
    pred = float(np.clip(model.predict([[hours, attendance]])[0], 0, 100))
    st.metric("Predicted marks", f"{pred:.1f} / 100")
    st.progress(int(pred))
    if pred >= 75:
        st.success("Excellent! Keep it up 🎉")
    elif pred >= 40:
        st.info("Good, but there is room to improve 📈")
    else:
        st.warning("Needs more study time and better attendance ⚠️")

with st.expander("Model details"):
    st.write(f"R² score on test data: **{score:.2f}**")
    st.write("Training data: 300 synthetic student records.")
    st.scatter_chart(df, x="Study Hours", y="Marks")
