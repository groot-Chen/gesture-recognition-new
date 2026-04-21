import shutil
import random
from pathlib import Path


# ====== Paths to check or modify ======
# Source directory containing original no_gesture images
SOURCE_NO_GESTURE_DIR = r"F:\hagridv2_512\HaGRIDv2_dataset_512\no_gesture"

# Final dataset directory currently in use
FINAL_DATASET_DIR = r"D:\gesture-recognition\train_dataset"

# Output directory for the newly sampled 1000 no_gesture images
OUTPUT_DIR = r"D:\gesture-recognition\test_dataset\no_gesture"

# Number of images to sample
SAMPLE_NUM = 1000

# Random seed for reproducibility
RANDOM_SEED = 42
# =====================================


IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def get_all_image_paths(root_dir):
    root = Path(root_dir)
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXTS]


def main():
    random.seed(RANDOM_SEED)

    source_dir = Path(SOURCE_NO_GESTURE_DIR)
    final_dir = Path(FINAL_DATASET_DIR)
    output_dir = Path(OUTPUT_DIR)

    if not source_dir.exists():
        raise FileNotFoundError(f"Source no_gesture directory does not exist: {source_dir}")
    if not final_dir.exists():
        raise FileNotFoundError(f"final_dataset directory does not exist: {final_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    print("1) Scanning filenames already used in final_dataset...")
    final_paths = get_all_image_paths(final_dir)
    used_filenames = {p.name for p in final_paths}
    print(f"Total images in final_dataset: {len(final_paths)}")
    print(f"Unique used filenames: {len(used_filenames)}")

    print("2) Scanning source no_gesture images...")
    source_paths = get_all_image_paths(source_dir)
    print(f"Total source no_gesture images: {len(source_paths)}")

    print("3) Filtering out images whose filenames already exist in final_dataset...")
    candidate_paths = [p for p in source_paths if p.name not in used_filenames]
    print(f"Available no_gesture candidate images: {len(candidate_paths)}")

    if len(candidate_paths) < SAMPLE_NUM:
        raise ValueError(f"Only {len(candidate_paths)} candidate images found, fewer than {SAMPLE_NUM}.")

    print(f"4) Randomly sampling {SAMPLE_NUM} images...")
    sampled_paths = random.sample(candidate_paths, SAMPLE_NUM)

    print("5) Copying sampled images to output directory...")
    record_lines = []

    for idx, src_path in enumerate(sampled_paths, 1):
        new_name = f"no_gesture_extra_{idx:04d}{src_path.suffix.lower()}"
        dst_path = output_dir / new_name
        shutil.copy2(src_path, dst_path)
        record_lines.append(f"{src_path} -> {dst_path}")

        if idx % 200 == 0 or idx == SAMPLE_NUM:
            print(f"Copied: {idx}/{SAMPLE_NUM}")

    record_file = output_dir / "sample_record.txt"
    with open(record_file, "w", encoding="utf-8") as f:
        f.write("\n".join(record_lines))

    print("\nDone.")
    print(f"Sampled images saved to: {output_dir}")
    print(f"Record file saved to: {record_file}")


if __name__ == "__main__":
    main()