
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="PestOracle",
    page_icon="🌶️",
    layout="centered"
)

st.title("🌶️ PestOracle")
st.subheader("Chilli Leaf Disease Detection")
st.write("Upload a chilli leaf image to identify its disease.")

MODEL_PATH = "models/best_model.keras"

CLASS_NAMES = [
    "anthracnose",
    "bacterial_spot",
    "cercospora_spot",
    "healthy",
    "leaf_curl",
    "mosaic_virus",
    "powdery_mildew",
    "thrips_damage"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

uploaded = st.file_uploader(
    "Upload chilli leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded chilli leaf", use_container_width=True)

    if st.button("🔍 Detect Disease", type="primary"):

        try:
            model = load_model()

            # Resize image to the model's input size
            image_array = tf.convert_to_tensor(
                np.asarray(image),
                dtype=tf.float32
            )

            image_array = tf.image.resize(
                image_array,
                [96, 96],
                antialias=True
            )

            image_array = tf.expand_dims(image_array, axis=0)

            # Predict disease
            with st.spinner("Analysing chilli leaf..."):
                predictions = model.predict(
                    image_array,
                    verbose=0
                )[0]

            predicted_index = int(np.argmax(predictions))
            predicted_class = CLASS_NAMES[predicted_index]
            confidence = float(predictions[predicted_index]) * 100

            st.markdown("---")
            st.header("Detection Results")

            st.success(
                f"Predicted Disease: {predicted_class.replace('_', ' ').title()}"
            )

            st.metric(
                "Model Confidence",
                f"{confidence:.2f}%"
            )

            st.subheader("Class-wise Predictions")

            for i, name in enumerate(CLASS_NAMES):
                score = float(predictions[i]) * 100

                st.write(
                    f"**{name.replace('_', ' ').title()}**"
                )
                st.progress(score / 100)
                st.caption(f"{score:.2f}%")

            st.info(
                "This is a preliminary AI-based disease screening result. "
                "The confidence score is not a guarantee of diagnosis."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

else:
    st.info("Please upload a chilli leaf image to begin.")
