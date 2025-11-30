import os
import shutil
import random

DATASET_PATH = "./dataset/sorted_Images"
OUTPUT_TRAIN = "./dataset/Train"
OUTPUT_VAL = "./dataset/Validation"

CLASS_FOLDERS = ["BEN", "BCC", "MEL"]

def clean_images():
    deleted = 0
    for cls in CLASS_FOLDERS:
        folder = os.path.join(DATASET_PATH, cls)
        for img in os.listdir(folder):
            if img.lower().startswith("a"):
                os.remove(os.path.join(folder, img))
                deleted += 1
    print(f"Deleted {deleted} unwanted images.")

def split_dataset():
    print("Creating Train/Validation folders...")

    for out in [OUTPUT_TRAIN, OUTPUT_VAL]:
        for cls in CLASS_FOLDERS:
            os.makedirs(os.path.join(out, cls), exist_ok=True)

    print("Splitting dataset 80/20...")

    for cls in CLASS_FOLDERS:
        class_path = os.path.join(DATASET_PATH, cls)
        images = os.listdir(class_path)

        if len(images) == 0:
            print(f"⚠ WARNING: No images found in {class_path}")
            continue

        random.shuffle(images)

        split_index = int(0.8 * len(images))
        train_imgs = images[:split_index]
        val_imgs = images[split_index:]

        for img in train_imgs:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(OUTPUT_TRAIN, cls, img))

        for img in val_imgs:
            shutil.copy(os.path.join(class_path, img),
                        os.path.join(OUTPUT_VAL, cls, img))

        print(f"{cls}: {len(train_imgs)} train, {len(val_imgs)} validation")

if __name__ == "__main__":
    print("Starting preprocessing...")
    clean_images()
    split_dataset()
    print("✅ Preprocessing Completed!")
