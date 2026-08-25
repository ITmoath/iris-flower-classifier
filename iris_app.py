import streamlit as st
import joblib
import numpy as np

# عنوان التطبيق
st.title("Iris Flower Classifier")
st.write("Predict the Iris flower species using a trained Machine Learning model.")

st.divider()

# 1. تحميل النموذج المدرب
@st.cache_resource
def load_model():
    return joblib.load("iris_model.pkl")

model = load_model()

class_names = ['Setosa', 'Versicolor', 'Virginica']

st.subheader("Enter Flower Features (cm):")
sepal_length = st.number_input("Sepal length", min_value=0.0, max_value=15.0, value=5.1, step=0.1)
sepal_width = st.number_input("Sepal width", min_value=0.0, max_value=10.0, value=3.5, step=0.1)
petal_length = st.number_input("Petal length", min_value=0.0, max_value=15.0, value=1.4, step=0.1)
petal_width = st.number_input("Petal width", min_value=0.0, max_value=10.0, value=0.2, step=0.1)

if st.button("Predict Species"):
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    prediction_idx = model.predict(input_data)[0]
    species = class_names[prediction_idx]
    
    st.success(f"The predicted Iris species is: **{species}**")