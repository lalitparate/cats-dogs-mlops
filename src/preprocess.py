import os
import random
import shutil
from pathlib import Path
from PIL import Image

IMG_SIZE = (224, 224)
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def preprocess_and_save_image(src_path: str, dst_path: str, img_size=IMG_SIZE):
    image = Image.open(src_path).convert("RGB")
    image = image.resize(img_size)
    image.save(dst_path)


def collect_images_by_class(raw_dir: str):
    raw_path = Path(raw_dir)

    class_map = {
        "cat": [],
        "dog": []
    }

    for file_path in raw_path.rglob("*"):
        if file_path.suffix.lower() in VALID_EXTENSIONS:
            name_lower = file_path.name.lower()
            parts_lower = [part.lower() for part in file_path.parts]

            if "cat" in name_lower or "cats" in parts_lower or "cat" in parts_lower:
                class_map["cat"].append(str(file_path))
            elif "dog" in name_lower or "dogs" in parts_lower or "dog" in parts_lower:
                class_map["dog"].append(str(file_path))

    return class_map


def split_data(file_list, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1, seed=42):
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6
    random.seed(seed)
    random.shuffle(file_list)

    total = len(file_list)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_files = file_list[:train_end]
    val_files = file_list[train_end:val_end]
    test_files = file_list[val_end:]

    return train_files, val_files, test_files


def save_split(files, split_name, class_name, output_dir):
    split_dir = os.path.join(output_dir, split_name, class_name)
    ensure_dir(split_dir)

    for file_path in files:
        file_name = os.path.basename(file_path)
        dst_path = os.path.join(split_dir, file_name)
        preprocess_and_save_image(file_path, dst_path)


def prepare_dataset(raw_dir="data/raw", output_dir="data/processed"):
    if os.path.exists(output_dir):
        shutil.rmtree(output_dir)

    class_data = collect_images_by_class(raw_dir)

    for class_name, files in class_data.items():
        if not files:
            raise ValueError(f"No files found for class: {class_name}")

        train_files, val_files, test_files = split_data(files)

        save_split(train_files, "train", class_name, output_dir)
        save_split(val_files, "val", class_name, output_dir)
        save_split(test_files, "test", class_name, output_dir)

    print("Dataset prepared successfully.")


if __name__ == "__main__":
    prepare_dataset()

