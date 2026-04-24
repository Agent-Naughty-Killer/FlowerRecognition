import streamlit as st
from predict import predict_top3, generate_gradcam
from PIL import Image
import os
import cv2

st.set_page_config(page_title="Flower Classifier", layout="centered")

st.title("🌸 Flower Recognition App")
st.write("Upload an image to classify flower type")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", width="stretch")

    temp_path = "temp.jpg"
    image.save(temp_path)

    # ✅ TOP-3
    st.subheader("Top 3 Predictions")

    results = predict_top3(temp_path)

    for i, (label, prob) in enumerate(results):
        st.write(f"{i+1}. {label} — {prob:.4f}")
        st.progress(int(prob * 100))

    # ✅ GRAD-CAM
    st.subheader("Grad-CAM Visualization")

    gradcam_img = generate_gradcam(temp_path)
    gradcam_img = cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB)

    st.image(gradcam_img, caption="Model Attention Heatmap", width="stretch")

    os.remove(temp_path)