
import streamlit as st
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog

# Load trained model
model = joblib.load("svm_model.pkl")

st.set_page_config(
    page_title="Deepfake Image Detector",
    page_icon="🔍",
    layout="centered"
)

st.title("🔍 Deepfake Image Detector")
st.write("Machine Learning Based Detection System")
st.markdown("---")

uploaded_file = st.file_uploader(
    "Upload a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Image", width=300)

    if st.button("Detect Image"):

        processed_image = image.convert("L")
        processed_image = processed_image.resize((128, 128))

        image_array = np.array(processed_image)

        features = hog(
            image_array,
            orientations=9,
            pixels_per_cell=(8, 8),
            cells_per_block=(2, 2),
            block_norm="L2-Hys"
        )

        features = features.reshape(1, -1)

        prediction = model.predict(features)[0]

        st.markdown("---")

        if prediction == 0:
            st.success("RESULT: REAL IMAGE")
        else:
            st.error("RESULT: FAKE IMAGE")

        st.caption("Prediction generated using HOG features and SVM classifier.")
