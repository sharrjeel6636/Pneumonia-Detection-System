import streamlit as st
import tensorflow as tf
from PIL import Image
import numpy as np

# Load the trained model
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('pneumonia_model.keras')

model = load_model()

st.title("🫁 Pneumonia Detection System (AI Powered)")

st.write("Upload a chest X-ray image to detect if it shows **Pneumonia** or **Normal** lungs.")

uploaded_file = st.file_uploader("Choose a chest X-ray image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Force RGB to handle grayscale X-rays
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Chest X-ray", use_column_width=True)
    
    # Preprocess
    img = image.resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)  # Shape: (1, 224, 224, 3)
    
    if st.button("🔍 Detect Pneumonia"):
        with st.spinner("Analyzing the X-ray..."):
            prediction = model.predict(img_array)[0][0]
        
        result = "Pneumonia" if prediction > 0.5 else "Normal"
        confidence = prediction * 100 if prediction > 0.5 else (1 - prediction) * 100
        
        st.markdown(f"### **Prediction: {result}**")
        st.markdown(f"**Confidence: {confidence:.2f}%**")
        
        # Bar chart
        prob_normal = (1 - prediction) * 100
        prob_pneumonia = prediction * 100
        st.bar_chart({"Normal": prob_normal, "Pneumonia": prob_pneumonia})