import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

from src.common.image_utils import is_image_file, save_preprocessed_image
from src.common.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, ensure_directories
from src.common.logger import get_logger

logger = get_logger(__name__)


CLASS_NAMES = ["cat", "dog"]


def infer_class_from_path(path: Path) -> str | None:
    parts_lower = [part.lower() for part in path.parts]
    name_lower = path.name.lower()

    if any("cat" == part or "cats" == part for part in parts_lower) or "cat" in name_lower:
        return "cat"
    if any("dog" == part or "dogs" == part for part in parts_lower) or "dog" in name_lower:
        return "dog"
    return None


def collect_images(raw_dir: Path) -> Dict[str, List[Path]]:
    class_map: Dict[str, List[Path]] = {"cat": [], "dog": []}

    for path in raw_dir.rglob("*"):
        if path.is_file() and is_image_file(path):
            label = infer_class_from_path(path)
            if label:
                class_map[label].append(path)

    return class_map


def split_items(
    items: List[Path],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[List[Path], List[Path], List[Path]]:
    if round(train_ratio + val_ratio + test_ratio, 10) != 1.0:
        raise ValueError("train_ratio + val_ratio + test_ratio must equal 1.0")

    items_copy = list(items)
    random.Random(seed).shuffle(items_copy)

    total = len(items_copy)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_items = items_copy[:train_end]
    val_items = items_copy[train_end:val_end]
    test_items = items_copy[val_end:]

    return train_items, val_items, test_items


def clean_processed_dir(processed_dir: Path) -> None:
    if processed_dir.exists():
        shutil.rmtree(processed_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)


def write_split(files: List[Path], split_name: str, class_name: str, processed_dir: Path) -> None:
    target_dir = processed_dir / split_name / class_name
    target_dir.mkdir(parents=True, exist_ok=True)

    for src_path in files:
        dst_path = target_dir / src_path.name
        save_preprocessed_image(src_path, dst_path)


def prepare_dataset(
    raw_dir: Path = RAW_DATA_DIR,
    processed_dir: Path = PROCESSED_DATA_DIR,
    seed: int = 42,
) -> None:
    ensure_directories()
    clean_processed_dir(processed_dir)

    class_map = collect_images(raw_dir)

    for class_name in CLASS_NAMES:
        files = class_map[class_name]
        if not files:
            raise ValueError(f"No files found for class '{class_name}' in {raw_dir}")

        train_files, val_files, test_files = split_items(files, seed=seed)

        write_split(train_files, "train", class_name, processed_dir)
        write_split(val_files, "val", class_name, processed_dir)
        write_split(test_files, "test", class_name, processed_dir)

        logger.info(
            "prepared_split",
            extra={
                "class_name": class_name,
                "train_count": len(train_files),
                "val_count": len(val_files),
                "test_count": len(test_files),
            },
        )

    logger.info("dataset_preparation_completed")


if __name__ == "__main__":
    prepare_dataset()

