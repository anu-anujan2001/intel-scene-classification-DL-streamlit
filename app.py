import streamlit as st
from PIL import Image
import json
import tensorflow as tf
import numpy as np

st.set_page_config(page_title="Intel Model Comparison", layout="wide")
st.title("📊 Intel Image Classification Using CNN Models")

# -----------------------------
# Load Model + Class Names
# -----------------------------
@st.cache_resource
def load_model():
    model = tf.keras.models.load_model("Intel_Image_Classification_model.h5")
    return model

@st.cache_data
def load_class_names():
    with open("class_indices.json", "r") as f:
        class_indices = json.load(f)
    return class_indices

model = load_model()
class_indices = load_class_names()

# Image Preprocessing
# -----------------------------
IMG_SIZE = (150, 150)
def preprocess_image(image):
    image = image.resize(IMG_SIZE)
    img_array = np.array(image)
    img_array = img_array.astype("float32") / 255.0   # IMPORTANT (if you trained with rescale=1./255)
    img_array = np.expand_dims(img_array, axis=0)
    return img_array

# -----------------------------
# Upload Image
# -----------------------------
uploaded_file = st.file_uploader("📤 Upload an Image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=300)
    
    img_array = preprocess_image(image)

    prediction = model.predict(img_array)
    predicted_class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    predicted_class_name = class_indices[str(predicted_class_index)]

    st.success(f"🎯 Prediction: **{predicted_class_name.upper()}**")
    st.info(f"Confidence: {confidence*100:.2f}%")
    
    # Show probability for all classes
    st.write("### 📊 Class Probabilities")
    for i, prob in enumerate(prediction[0]):
        class_name = class_indices[str(i)]
        st.write(f"{class_name} : {prob*100:.2f}%")