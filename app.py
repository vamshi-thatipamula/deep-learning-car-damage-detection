import os
import streamlit as st

CONFIDENCE_THRESHOLD = 70

# Set only in Docker → use FastAPI. Not set (e.g. Streamlit Cloud) → use the model directly.
API_URL = os.getenv("API_URL")

st.set_page_config(page_title="Car Damage Detection", page_icon="🚗")


# In direct mode, load the model once when the app starts (faster first prediction)
if not API_URL:
    @st.cache_resource
    def warm_up_model():
        from model_helper import load_model
        return load_model()

    warm_up_model()


st.title("🚗 Car Damage Detection")
st.write("Upload a photo of the front or rear of a car to detect the type of damage.")

uploaded_file = st.file_uploader("Upload a car photo", type=["jpg", "jpeg", "png"])


def predict_via_api(file):
    import requests
    response = requests.post(
        API_URL,
        files={"file": (file.name, file.getvalue(), file.type)},
        timeout=60,
    )
    response.raise_for_status()
    result = response.json()
    return result["prediction"], result["confidence"], result["needs_human_review"]


def predict_directly(file):
    from model_helper import predict
    label, confidence = predict(file)
    return label, confidence, confidence < CONFIDENCE_THRESHOLD


if uploaded_file:
    st.image(uploaded_file, caption="Uploaded photo", width=500)

    with st.spinner("Analysing the photo..."):
        try:
            if API_URL:
                label, confidence, needs_review = predict_via_api(uploaded_file)
            else:
                label, confidence, needs_review = predict_directly(uploaded_file)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            st.stop()

    st.success(f"**Prediction:** {label}")
    st.write(f"**Confidence:** {confidence}%")

    if needs_review:
        st.warning("⚠️ The model is not very sure. Please have this photo checked by a person.")