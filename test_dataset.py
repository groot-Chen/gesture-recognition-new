import csv
import random
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE_DIR = Path(r"F:\hagridv2_512\HaGRIDv2_dataset_512")
TARGET_DIR = Path(r"D:\gesture-recognition\test_dataset")
CSV_PATH = TARGET_DIR / "test_sample.csv"

USED_DATASET_DIRS = [
    Path(r"D:\gesture-recognition\train_dataset"),
]

SAMPLE_RATIO = 0.04
MIN_IMAGES_PER_SOURCE_CLASS = 1
RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_MAPPING = {
    "call": "call",
    "dislike": "dislike",
    "fist": "fist",
    "four": "four",
    "hand_heart": "hand_heart",
    "hand_heart2": "hand_heart",
    "like": "like",
    "no_gesture": "no_gesture",
    "ok": "ok",
    "one": "one",
    "peace": "peace",
    "peace_inverted": "peace",
    "point": "point",
    "stop": "stop",
    "stop_inverted": "stop",
    "three": "three",
    "three2": "three",
    "three3": "three",
    "two_up": "two_up",
    "two_up_inverted": "two_up",
}

SELECTED_TARGET_CLASSES = {
    "call",
    "dislike",
    "fist",
    "four",
    "hand_heart",
    "like",
    "no_gesture",
    "ok",
    "one",
    "peace",
    "point",
    "stop",
    "three",
    "two_up",
}

random.seed(RANDOM_SEED)


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTS


def is_valid_class_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    if path.name.startswith("."):
        return False
    if path.name.startswith("__"):
        return False
    return True


def get_unique_destination(dst_path: Path) -> Path:
    if not dst_path.exists():
        return dst_path

    stem = dst_path.stem
    suffix = dst_path.suffix
    parent = dst_path.parent
    index = 1

    while True:
        candidate = parent / f"{stem}_{index}{suffix}"
        if not candidate.exists():
            return candidate
        index += 1


def collect_source_images():
    source_images = {}
    for class_dir in sorted(SOURCE_DIR.iterdir()):
        if not is_valid_class_dir(class_dir):
            continue
        images = [p for p in class_dir.iterdir() if is_image_file(p)]
        source_images[class_dir.name] = images
    return source_images


def build_target_to_sources():
    target_to_sources = defaultdict(list)
    for source_class, target_class in CLASS_MAPPING.items():
        if target_class in SELECTED_TARGET_CLASSES:
            target_to_sources[target_class].append(source_class)
    return dict(target_to_sources)


def collect_used_filenames_by_target():
    used_filenames_by_target = defaultdict(set)

    for used_dir in USED_DATASET_DIRS:
        if not used_dir.exists():
            print(f"[Warning] Used dataset directory does not exist: {used_dir}")
            continue

        for target_class in SELECTED_TARGET_CLASSES:
            class_dir = used_dir / target_class
            if not class_dir.exists() or not class_dir.is_dir():
                continue

            for img_path in class_dir.iterdir():
                if is_image_file(img_path):
                    used_filenames_by_target[target_class].add(img_path.name)

    return dict(used_filenames_by_target)


def sample_from_source_images(images, sample_ratio, excluded_filenames):
    filtered_images = [p for p in images if p.name not in excluded_filenames]
    total_available_after_exclusion = len(filtered_images)

    if total_available_after_exclusion == 0:
        return [], 0

    sample_count = max(
        MIN_IMAGES_PER_SOURCE_CLASS,
        int(total_available_after_exclusion * sample_ratio)
    )
    sample_count = min(sample_count, total_available_after_exclusion)

    selected = random.sample(filtered_images, sample_count)
    return selected, total_available_after_exclusion


def main():
    if not SOURCE_DIR.exists():
        print(f"Source directory does not exist: {SOURCE_DIR}")
        return

    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    source_images = collect_source_images()
    target_to_sources = build_target_to_sources()
    used_filenames_by_target = collect_used_filenames_by_target()

    if not target_to_sources:
        print("No selected target classes were found in the mapping.")
        return

    summary_rows = []
    detail_rows = []

    for target_class in sorted(target_to_sources.keys()):
        target_class_dir = TARGET_DIR / target_class
        target_class_dir.mkdir(parents=True, exist_ok=True)

        source_classes = target_to_sources[target_class]
        excluded_filenames = used_filenames_by_target.get(target_class, set())

        target_total_original = 0
        target_total_available_after_exclusion = 0
        target_total_sampled = 0
        target_total_copied = 0
        target_total_excluded = 0
        missing_sources = []

        for source_class in source_classes:
            images = source_images.get(source_class, None)

            if images is None:
                missing_sources.append(source_class)
                detail_rows.append({
                    "target_class": target_class,
                    "source_class": source_class,
                    "source_total_images": 0,
                    "excluded_images": 0,
                    "available_after_exclusion": 0,
                    "sample_ratio": SAMPLE_RATIO,
                    "sampled_images": 0,
                    "copied_images": 0,
                    "status": "missing_source_class",
                })
                continue

            total_images = len(images)
            target_total_original += total_images

            if total_images == 0:
                detail_rows.append({
                    "target_class": target_class,
                    "source_class": source_class,
                    "source_total_images": 0,
                    "excluded_images": 0,
                    "available_after_exclusion": 0,
                    "sample_ratio": SAMPLE_RATIO,
                    "sampled_images": 0,
                    "copied_images": 0,
                    "status": "no_images",
                })
                continue

            selected_images, available_after_exclusion = sample_from_source_images(
                images,
                SAMPLE_RATIO,
                excluded_filenames,
            )

            excluded_count = total_images - available_after_exclusion
            sampled_count = len(selected_images)
            copied_count = 0

            for img_path in selected_images:
                dst_path = target_class_dir / img_path.name
                dst_path = get_unique_destination(dst_path)
                shutil.copy2(img_path, dst_path)
                copied_count += 1

            target_total_available_after_exclusion += available_after_exclusion
            target_total_excluded += excluded_count
            target_total_sampled += sampled_count
            target_total_copied += copied_count

            status = "sampled" if sampled_count > 0 else "no_available_images_after_exclusion"

            print(
                f"[Done] target={target_class} "
                f"source={source_class} "
                f"total={total_images} "
                f"excluded={excluded_count} "
                f"available={available_after_exclusion} "
                f"sampled={sampled_count} "
                f"copied={copied_count}"
            )

            detail_rows.append({
                "target_class": target_class,
                "source_class": source_class,
                "source_total_images": total_images,
                "excluded_images": excluded_count,
                "available_after_exclusion": available_after_exclusion,
                "sample_ratio": SAMPLE_RATIO,
                "sampled_images": sampled_count,
                "copied_images": copied_count,
                "status": status,
            })

        summary_rows.append({
            "target_class": target_class,
            "source_classes": "|".join(source_classes),
            "total_original_images": target_total_original,
            "total_excluded_images": target_total_excluded,
            "total_available_after_exclusion": target_total_available_after_exclusion,
            "sample_ratio": SAMPLE_RATIO,
            "total_sampled_images": target_total_sampled,
            "total_copied_images": target_total_copied,
            "used_filenames_count": len(excluded_filenames),
            "missing_source_classes": "|".join(missing_sources) if missing_sources else "",
        })

    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "section",
            "target_class",
            "source_classes",
            "total_original_images",
            "total_excluded_images",
            "total_available_after_exclusion",
            "sample_ratio",
            "total_sampled_images",
            "total_copied_images",
            "used_filenames_count",
            "missing_source_classes",
            "source_class",
            "source_total_images",
            "excluded_images",
            "available_after_exclusion",
            "sampled_images",
            "copied_images",
            "status",
        ])

        for row in summary_rows:
            writer.writerow([
                "summary",
                row["target_class"],
                row["source_classes"],
                row["total_original_images"],
                row["total_excluded_images"],
                row["total_available_after_exclusion"],
                row["sample_ratio"],
                row["total_sampled_images"],
                row["total_copied_images"],
                row["used_filenames_count"],
                row["missing_source_classes"],
                "",
                "",
                "",
                "",
                "",
                "",
                "",
            ])

        for row in detail_rows:
            writer.writerow([
                "detail",
                row["target_class"],
                "",
                "",
                "",
                "",
                row["sample_ratio"],
                "",
                "",
                "",
                "",
                row["source_class"],
                row["source_total_images"],
                row["excluded_images"],
                row["available_after_exclusion"],
                row["sampled_images"],
                row["copied_images"],
                row["status"],
            ])

    print("Finished.")
    print(f"Output directory: {TARGET_DIR}")
    print(f"CSV summary: {CSV_PATH}")


if __name__ == "__main__":
    main()