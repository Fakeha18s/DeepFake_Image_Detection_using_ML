
import streamlit as st
import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog

st.set_page_config(
    page_title="Deepfake Image Detector",
    page_icon="🔍",
    layout="centered"
)

# Load trained model
model = joblib.load("svm_model.pkl")

st.title("🔍 Deepfake Image Detector")
st.write("Machine Learning Based Image Detection System")
st.markdown("---")

st.subheader("Upload Your Image")

uploaded_file = st.file_uploader(
    "Choose a face image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    try:
        # Check whether image is valid
        check_image = Image.open(uploaded_file)
        check_image.verify()

        # Reopen image after verification
        uploaded_file.seek(0)
        image = Image.open(uploaded_file).convert("RGB")

        st.success("Image uploaded successfully!")
        st.image(image, caption="Uploaded Image", width=300)

        if st.button("Detect Image"):

            # Preprocessing
            processed_image = image.convert("L")
            processed_image = processed_image.resize((128, 128))
            image_array = np.array(processed_image)

            # HOG Feature Extraction
            features = hog(
                image_array,
                orientations=9,
                pixels_per_cell=(8, 8),
                cells_per_block=(2, 2),
                block_norm="L2-Hys"
            )

            features = features.reshape(1, -1)

            # Prediction
            prediction = model.predict(features)[0]

            st.markdown("---")

            if prediction == 0:
                st.success("RESULT: REAL IMAGE")
            else:
                st.error("RESULT: FAKE IMAGE")

            st.caption("Prediction generated using HOG and SVM.")

    except Exception:
        st.error("Invalid or corrupted image. Please upload another image.")
