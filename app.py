import json
import zipfile
import tempfile
import os
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from huggingface_hub import hf_hub_download

# Page configuration
st.set_page_config(
    page_title="AgriSense AI",
    page_icon="🌱",
    layout="centered"
)

# Hugging Face model repository
MODEL_REPO = "romeyosj/agrisense-ai-model"

# Must match the alphabetical class order
# used when training the model.
CLASS_NAMES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___healthy"
]

# Download and load model
@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id=MODEL_REPO,
        filename="agrisense_model.h5"
    )
    return tf.keras.models.load_model(model_path)

    # Streamlit Cloud runs Linux; load the full archive there.
    if os.name != "nt":
        return tf.keras.models.load_model(model_path)

    # Windows workaround for local testing.
    with zipfile.ZipFile(model_path, "r") as archive:
        config = json.loads(archive.read("config.json"))
        weights_path = archive.extract(
            "model.weights.h5",
            tempfile.gettempdir()
        )

    model = tf.keras.models.model_from_json(json.dumps(config))
    model.load_weights(weights_path)
    return model

# Website interface
st.title("🌱 AgriSense AI")
st.subheader("Smart Plant Disease Detection")

st.write(
    "Helping farmers identify possible tomato "
    "leaf diseases using Artificial Intelligence."
)

# Load AI model
try:
    with st.spinner("Loading AgriSense AI model..."):
        model = load_model()

    st.success("AI Model Ready!")

except Exception as e:
    st.error("Unable to load the AI model.")
    st.exception(e)
    st.stop()

# Image upload
uploaded_file = st.file_uploader(
    "Upload or capture a tomato leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(
        image,
        caption="Your uploaded tomato leaf",
        use_container_width=True
    )

    if st.button("🔍 Detect Disease", use_container_width=True):

        with st.spinner("Analysing leaf image..."):

            img = image.resize((224, 224))
            img_array = np.array(img, dtype=np.float32)
            img_array = np.expand_dims(img_array, axis=0)

            predictions = model.predict(
                img_array,
                verbose=0
            )

            if len(CLASS_NAMES) != predictions.shape[1]:
                st.error("Model classes do not match the configured labels.")
                st.stop()

            index = int(np.argmax(predictions[0]))

            disease = CLASS_NAMES[index]
            confidence = float(predictions[0][index]) * 100

        st.subheader("Detection Results")

        st.success(
            disease.replace("Tomato___", "").replace("_", " ").title()
        )

        st.metric(
            "Model Confidence",
            f"{confidence:.2f}%"
        )

        st.info(
            "This is an AI prediction, not a confirmed diagnosis. "
            "Please verify the result before making crop-treatment decisions."
        )

st.divider()

st.caption("AgriSense AI | AI-powered agricultural assistance")
