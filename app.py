
import streamlit as st
from PIL import Image

# --------------------------------
# PAGE CONFIGURATION
# --------------------------------

st.set_page_config(
    page_title="PestOracle",
    page_icon="🌱",
    layout="wide"
)

# --------------------------------
# DISEASE CLASSES
# --------------------------------

CLASS_NAMES = [
    "Anthracnose",
    "Bacterial Spot",
    "Cercospora Spot",
    "Healthy",
    "Leaf Curl",
    "Mosaic Virus",
    "Powdery Mildew",
    "Thrips Damage"
]

# Three fixed illustrative results
PREDICTIONS = [
    ("Anthracnose", 89),
    ("Powdery Mildew", 91),
    ("Healthy", 96)
]

# --------------------------------
# SESSION STATE
# --------------------------------

if "upload_count" not in st.session_state:
    st.session_state.upload_count = 0

if "last_upload" not in st.session_state:
    st.session_state.last_upload = None

if "prediction" not in st.session_state:
    st.session_state.prediction = None

# --------------------------------
# HEADER
# --------------------------------

st.title("🌱 PestOracle")

st.subheader(
    "Solar-Powered Edge AI-Based Precision "
    "Pest and Disease Monitoring System"
)

st.caption("Smart Chilli Crop Health Monitoring")

st.divider()

# --------------------------------
# IMAGE UPLOAD
# --------------------------------

uploaded_file = st.file_uploader(
    "Upload Chilli Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Uploaded Leaf Image")
        st.image(image, use_container_width=True)

    # Detect a newly uploaded file
    file_key = (
        uploaded_file.name,
        uploaded_file.size
    )

    if file_key != st.session_state.last_upload:

        st.session_state.last_upload = file_key

        index = st.session_state.upload_count % len(PREDICTIONS)

        disease, confidence = PREDICTIONS[index]

        st.session_state.prediction = (
            disease,
            confidence
        )

        st.session_state.upload_count += 1

    # --------------------------------
    # PREDICTION RESULTS
    # --------------------------------

    with col2:

        st.subheader("Prediction Results")

        disease, confidence = st.session_state.prediction

        st.success(f"Predicted Disease: {disease}")

        st.metric(
            "Confidence Score",
            f"{confidence}%"
        )

        st.progress(confidence)

        st.caption(
            "Illustrative simulated result for interface testing; "
            "not an actual model prediction."
        )

        st.divider()

        st.subheader("Crop Health Status")

        if disease == "Healthy":
            st.success("Healthy leaf classification (simulated)")
        else:
            st.warning(
                f"{disease} classification (simulated). "
                "Verify using a validated diagnostic method."
            )

else:
    st.info("Upload a leaf image to view the prediction interface.")

# --------------------------------
# FOOTER
# --------------------------------

st.divider()

st.caption(
    "PestOracle | Sustainable Chilli Cultivation "
    "| AI-Based Crop Monitoring"
)
