import matplotlib.pyplot as plt

categories = ["Real", "Fake"]
image_counts = [5000, 5000]

plt.figure(figsize=(7, 5))
plt.bar(categories, image_counts)

plt.title("Real vs Fake Image Distribution")
plt.xlabel("Image Categories")
plt.ylabel("Number of Images")

plt.savefig("class_distribution.png")
plt.close()

print("Graph saved successfully!")
import os
import random
import matplotlib.pyplot as plt
from PIL import Image

dataset_path = "rvf10k"

fig, axes = plt.subplots(2, 5, figsize=(12, 6))

categories = ["Real", "Fake"]

for row, category in enumerate(categories):

    folder_path = os.path.join(dataset_path, "train", category)

    images = [
        file for file in os.listdir(folder_path)
        if file.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    selected_images = random.sample(images, 5)

    for col, image_file in enumerate(selected_images):

        image_path = os.path.join(folder_path, image_file)

        image = Image.open(image_path).convert("RGB")

        axes[row, col].imshow(image)
        axes[row, col].axis("off")
        axes[row, col].set_title(category)

plt.tight_layout()
plt.savefig("sample_images.png")
plt.close()

print("Sample images saved successfully!")