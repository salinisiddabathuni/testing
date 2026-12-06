
import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
import os

st.set_page_config(
    page_title="PestOracle",
    page_icon="🌶️",
    layout="centered"
)

st.title("🌶️ PestOracle")
st.subheader("Chilli Leaf Disease Detection")
st.write("Upload a chilli leaf image to identify its disease.")

MODEL_PATH = "models/pestoracle_best_model.keras"
TFLITE_PATH = "models/pestoracle_mobilenetv2_int8.tflite"
LABEL_PATH = "models/class_labels.txt"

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
def load_keras():
    return tf.keras.models.load_model(MODEL_PATH)

@st.cache_resource
def load_tflite():
    interpreter = tf.lite.Interpreter(model_path=TFLITE_PATH)
    interpreter.allocate_tensors()
    return interpreter

def predict_tflite(interpreter, image_array):
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]

    x = image_array.astype(np.float32)
    scale, zero = inp["quantization"]

    if np.issubdtype(inp["dtype"], np.integer):
        if scale:
            x = np.round(x / scale + zero)
        info = np.iinfo(inp["dtype"])
        x = np.clip(x, info.min, info.max).astype(inp["dtype"])
    else:
        x = x.astype(inp["dtype"])

    interpreter.set_tensor(inp["index"], x)
    interpreter.invoke()
    result = interpreter.get_tensor(out["index"])[0]

    scale, zero = out["quantization"]
    if np.issubdtype(result.dtype, np.integer) and scale:
        result = (result.astype(np.float32) - zero) * scale
    else:
        result = result.astype(np.float32)

    if np.any(result < 0) or not np.isclose(result.sum(), 1, atol=0.03):
        e = np.exp(result - np.max(result))
        result = e / e.sum()

    return result

uploaded = st.file_uploader(
    "Upload chilli leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded:
    image = Image.open(uploaded).convert("RGB")
    st.image(image, caption="Uploaded leaf", use_container_width=True)

    if st.button("🔍 Detect Disease", type="primary"):
        try:
            resized = image.resize((96, 96))
            arr = np.asarray(resized, dtype=np.float32)
            batch = np.expand_dims(arr, axis=0)

            with st.spinner("Analysing leaf image..."):
                keras_model = load_keras()
                keras_result = keras_model.predict(batch, verbose=0)[0]

                interpreter = load_tflite()
                tflite_result = predict_tflite(interpreter, batch)

            k = int(np.argmax(keras_result))
            t = int(np.argmax(tflite_result))

            st.markdown("## Detection Results")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("### Keras Model")
                st.success(CLASS_NAMES[k].replace("_", " ").title())
                st.metric("Confidence", f"{keras_result[k]*100:.2f}%")

            with col2:
                st.markdown("### INT8 TFLite Model")
                st.success(CLASS_NAMES[t].replace("_", " ").title())
                st.metric("Confidence", f"{tflite_result[t]*100:.2f}%")

            if k == t:
                st.success("Both models predict the same disease.")
            else:
                st.warning("The models disagree. Please verify the result.")

            st.markdown("### Class-wise predictions")

            for i, name in enumerate(CLASS_NAMES):
                st.write(
                    f"**{name.replace('_', ' ').title()}** — "
                    f"Keras: {keras_result[i]*100:.2f}% | "
                    f"TFLite: {tflite_result[i]*100:.2f}%"
                )

            st.info(
                "Predictions are model outputs, not guaranteed diagnoses. "
                "This is a preliminary disease-screening tool."
            )

        except Exception as e:
            st.error(f"Prediction error: {e}")

else:
    st.info("Please upload a chilli leaf image to begin.")
