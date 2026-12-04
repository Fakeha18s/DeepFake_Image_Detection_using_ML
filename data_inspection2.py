import os
import pandas as pd
import hashlib
dataset_path = "rvf10k"

print("DEEPFAKE DATASET INSPECTION")

for split in ["train", "valid"]:
    print(f"\n{split.upper()} DATASET")

    for category in ["Real", "Fake"]:
        folder_path = os.path.join(dataset_path, split, category)

        images = [
            file for file in os.listdir(folder_path)
            if file.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

        print(f"{category}: {len(images)} images")

print("\nCSV FILE INSPECTION")

for file_name in ["train.csv", "valid.csv"]:
    data = pd.read_csv(file_name)

    print(f"\n{file_name}")
    print("Total records:", len(data))
    print("Columns:", data.columns.tolist())
    print("Missing values:")
    print(data.isnull().sum())
    print("\nMISSING VALUES CHECK")

for file_name in ["train.csv", "valid.csv"]:
    data = pd.read_csv(file_name)

    print(f"\n{file_name}")
    print(data.isnull().sum().to_string())
    from PIL import Image
import os

dataset_path = "rvf10k"
corrupt_images = []

print("\nCORRUPT IMAGE CHECKING")

for split in ["train", "valid"]:
    for category in ["Real", "Fake"]:

        folder_path = os.path.join(dataset_path, split, category)

        for file in os.listdir(folder_path):
            image_path = os.path.join(folder_path, file)

            try:
                with Image.open(image_path) as img:
                    img.verify()

            except Exception:
                corrupt_images.append(image_path)

print("\nTotal corrupt images:", len(corrupt_images))

for image in corrupt_images:
    print(image)
    import hashlib
import os

dataset_path = "rvf10k"
image_hashes = {}
duplicates = []

print("\nDUPLICATE IMAGE CHECKING")

for split in ["train", "valid"]:
    for category in ["Real", "Fake"]:

        folder_path = os.path.join(dataset_path, split, category)

        for file in os.listdir(folder_path):
            image_path = os.path.join(folder_path, file)

            try:
                with open(image_path, "rb") as img:
                    file_hash = hashlib.md5(img.read()).hexdigest()

                if file_hash in image_hashes:
                    duplicates.append((image_path, image_hashes[file_hash]))
                else:
                    image_hashes[file_hash] = image_path

            except Exception as error:
                print("Error:", image_path,error)

print("\nTotal duplicate images:", len(duplicates))

for duplicate in duplicates:
    print("Duplicate:", duplicate)