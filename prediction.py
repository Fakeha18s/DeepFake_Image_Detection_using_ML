import joblib
import numpy as np
from PIL import Image
from skimage.feature import hog

# Load trained model
model = joblib.load("svm_model.pkl")

# Select an image
image_path = input("Enter image path: ")

# Preprocess image
image = Image.open(image_path).convert("L")
image = image.resize((128, 128))

image_array = np.array(image)

# Extract HOG features
features = hog(
    image_array,
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys"
)

features = features.reshape(1, -1)

# Predict image
prediction = model.predict(features)[0]

if prediction == 0:
    print("Prediction: REAL IMAGE")
else:
    print("Prediction: FAKE IMAGE")