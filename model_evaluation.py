import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

X_valid = np.load("hog_features/valid_features.npy")
y_valid = np.load("hog_features/valid_labels.npy")

model = joblib.load("svm_model.pkl")

predictions = model.predict(X_valid)

accuracy = accuracy_score(y_valid, predictions)

print("MODEL EVALUATION RESULTS")
print("Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(
    y_valid,
    predictions,
    target_names=["Real", "Fake"]
))

cm = confusion_matrix(y_valid, predictions)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Real", "Fake"]
)

display.plot()
plt.title("SVM Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.close()

print("\nConfusion matrix saved successfully!")