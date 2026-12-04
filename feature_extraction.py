import os
import numpy as np
from PIL import Image
from skimage.feature import hog

dataset_path = "processed_dataset"
output_path = "hog_features"

os.makedirs(output_path, exist_ok=True)

for split in ["train", "valid"]:

    features = []
    labels = []

    for category, label in [("Real", 0), ("Fake", 1)]:

        folder_path = os.path.join(dataset_path, split, category)

        for file in os.listdir(folder_path):

            image_path = os.path.join(folder_path, file)

            try:
                image = np.array(Image.open(image_path))

                hog_features = hog(
                    image,
                    orientations=9,
                    pixels_per_cell=(8, 8),
                    cells_per_block=(2, 2),
                    block_norm="L2-Hys"
                )

                features.append(hog_features)
                labels.append(label)

            except Exception as error:
                print("Error:", image_path, error)

        print(split, category, "features extracted")

    np.save(os.path.join(output_path, split + "_features.npy"),
            np.array(features))

    np.save(os.path.join(output_path, split + "_labels.npy"),
            np.array(labels))

    print(split, "total features:", len(features))

print("\nHOG FEATURE EXTRACTION COMPLETED!")