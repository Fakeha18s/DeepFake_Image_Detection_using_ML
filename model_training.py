import numpy as np
import joblib
from sklearn.svm import SVC

X_train = np.load("hog_features/train_features.npy")
y_train = np.load("hog_features/train_labels.npy")

print("Training data loaded:", X_train.shape)

model = SVC(kernel="linear", C=1.0)

print("SVM training started...")

model.fit(X_train, y_train)

joblib.dump(model, "svm_model.pkl")

print("SVM MODEL TRAINING COMPLETED!")
print("Model saved successfully!")