import streamlit as st
import numpy as np
import joblib

# Load trained model
model = joblib.load("and_perceptron.joblib")
weights = model["weights"]
bias = model["bias"]

# Sigmoid function
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

st.title("🔵 AND Gate Perceptron Predictor")

x1 = st.number_input("Input 1 (x1):", min_value=0, max_value=1, step=1)
x2 = st.number_input("Input 2 (x2):", min_value=0, max_value=1, step=1)

if st.button("Predict"):
    data = np.array([x1, x2])
    result = sigmoid(np.dot(data, weights) + bias)
    st.success(f"Predicted Output: {int(round(result[0]))}")
