import os
from PIL import Image

dataset_path = "rvf10k"
output_path = "processed_dataset"

total_processed = 0
failed_images = 0

for split in ["train", "valid"]:
    for category in ["Real", "Fake"]:

        input_folder = os.path.join(dataset_path, split, category)
        save_folder = os.path.join(output_path, split, category)

        os.makedirs(save_folder, exist_ok=True)

        for file in os.listdir(input_folder):

            if file.lower().endswith((".jpg", ".jpeg", ".png")):

                image_path = os.path.join(input_folder, file)

                try:
                    image = Image.open(image_path).convert("L")
                    image = image.resize((128, 128))

                    save_path = os.path.join(save_folder, file)
                    image.save(save_path)

                    total_processed += 1

                except Exception:
                    failed_images += 1

        print(split, category, "completed")

print("\nPREPROCESSING COMPLETED")
print("Total processed images:", total_processed)
print("Failed images:", failed_images)