import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from pathlib import Path

st.set_page_config(page_title="Crop Disease Prediction", page_icon="🌿", layout="centered")

MODEL_PATH = Path("models/leaf.h5")
CLASS_FILE = Path("class_names.txt")
IMAGE_SIZE = (128, 128)  # Read from the uploaded model's saved architecture

@st.cache_resource
def load_crop_model():
    return tf.keras.models.load_model(MODEL_PATH, compile=False)

def load_class_names():
    return [line.strip() for line in CLASS_FILE.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")]

st.title("🌿 Crop Disease Prediction")
st.write("Upload a crop leaf image to get a model prediction.")

if not MODEL_PATH.exists():
    st.error("Model not found. Put leaf.h5 inside the models folder.")
    st.stop()

try:
    model = load_crop_model()
    class_names = load_class_names()
except Exception as error:
    st.error(f"Could not load the model or class names: {error}")
    st.stop()

if model.output_shape[-1] != len(class_names):
    st.error(
        f"Model has {model.output_shape[-1]} output classes, but class_names.txt "
        f"contains {len(class_names)} labels. Make sure the label list matches "
        "the class_indices order used during training."
    )
    st.stop()

uploaded_file = st.file_uploader("Choose a leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded leaf image", use_container_width=True)

        image = image.resize(IMAGE_SIZE)
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_array = np.expand_dims(image_array, axis=0)

        with st.spinner("Analyzing image..."):
            predictions = model.predict(image_array, verbose=0)[0]

        predicted_index = int(np.argmax(predictions))
        confidence = float(predictions[predicted_index])

        st.subheader("Prediction")
        st.success(class_names[predicted_index].replace("___", " — ").replace("_", " "))
        st.write(f"Confidence: **{confidence * 100:.2f}%**")

        st.subheader("Top 5 predictions")
        top_indices = np.argsort(predictions)[-5:][::-1]
        for index in top_indices:
            st.write(
                f"{class_names[int(index)].replace('___', ' — ').replace('_', ' ')}: "
                f"{float(predictions[index]) * 100:.2f}%"
            )
    except Exception as error:
        st.error(f"Could not process this image: {error}")

st.caption("This is an ML model prediction, not a confirmed agricultural diagnosis.")
