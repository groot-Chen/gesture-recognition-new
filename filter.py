import csv
import math
import random
import shutil
from collections import defaultdict
from pathlib import Path

SOURCE_DIR = Path(r"F:\hagridv2_512\HaGRIDv2_dataset_512")
TARGET_DIR = Path(r"D:\gesture-recognition\Simple_dataset")
CSV_PATH = TARGET_DIR / "sampling_summary.csv"

DEFAULT_SAMPLES_PER_CLASS = 1000
SPECIAL_SAMPLE_COUNTS = {
    "three": 1500,
    "hand_heart": 1200,
    "stop": 1200,
    "two_up": 1200,
    "thumb_index": 1200,
    "grabbing": 1200,
}

RANDOM_SEED = 42
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_MAPPING = {
    "call": "call",
    "dislike": "dislike",
    "fist": "fist",
    "four": "four",
    "grabbing": "grabbing",
    "grip": "grabbing",
    "hand_heart": "hand_heart",
    "hand_heart2": "hand_heart",
    "holy": "holy",
    "like": "like",
    "little_finger": "little_finger",
    "middle_finger": "middle_finger",
    "mute": "mute",
    "no_gesture": "no_gesture",
    "ok": "ok",
    "one": "one",
    "palm": "palm",
    "peace": "peace",
    "peace_inverted": "peace",
    "point": "point",
    "rock": "rock",
    "stop": "stop",
    "stop_inverted": "stop",
    "take_picture": "take_picture",
    "three": "three",
    "three_gun": "three_gun",
    "three2": "three",
    "three3": "three",
    "thumb_index": "thumb_index",
    "thumb_index2": "thumb_index",
    "timeout": "timeout",
    "two_up": "two_up",
    "two_up_inverted": "two_up",
    "xsign": "xsign",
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


def collect_source_images(source_dir: Path):
    source_images = {}
    for class_dir in sorted(source_dir.iterdir()):
        if not is_valid_class_dir(class_dir):
            continue
        images = [p for p in class_dir.iterdir() if is_image_file(p)]
        source_images[class_dir.name] = images
    return source_images


def build_target_to_sources(mapping: dict):
    target_to_sources = defaultdict(list)
    for source_class, target_class in mapping.items():
        target_to_sources[target_class].append(source_class)
    return dict(target_to_sources)


def get_target_sample_count(target_class: str) -> int:
    return SPECIAL_SAMPLE_COUNTS.get(target_class, DEFAULT_SAMPLES_PER_CLASS)


def stratified_sample(source_to_images: dict, total_needed: int):
    available_counts = {k: len(v) for k, v in source_to_images.items()}
    total_available = sum(available_counts.values())

    if total_available == 0:
        return {}, 0, "skipped_no_images"

    if total_available <= total_needed:
        selected = {k: list(v) for k, v in source_to_images.items()}
        return selected, total_available, "copied_all_available"

    quotas = {k: 0 for k in source_to_images}
    remainders = []

    for source_class, images in source_to_images.items():
        count = len(images)
        exact_quota = total_needed * count / total_available
        base_quota = math.floor(exact_quota)
        quotas[source_class] = min(base_quota, count)
        remainder = exact_quota - base_quota
        remainders.append((remainder, source_class))

    assigned = sum(quotas.values())
    remaining = total_needed - assigned

    remainders.sort(reverse=True)

    while remaining > 0:
        progress = False
        for _, source_class in remainders:
            if remaining == 0:
                break
            if quotas[source_class] < available_counts[source_class]:
                quotas[source_class] += 1
                remaining -= 1
                progress = True
        if not progress:
            break

    selected = {}
    total_selected = 0

    for source_class, images in source_to_images.items():
        quota = quotas[source_class]
        if quota > 0:
            selected[source_class] = random.sample(images, quota)
            total_selected += quota
        else:
            selected[source_class] = []

    return selected, total_selected, "sampled_stratified"


def copy_selected_images(target_class_dir: Path, selected_by_source: dict):
    copied_count = 0

    for source_class in sorted(selected_by_source.keys()):
        for img_path in selected_by_source[source_class]:
            dst_path = target_class_dir / img_path.name
            dst_path = get_unique_destination(dst_path)
            shutil.copy2(img_path, dst_path)
            copied_count += 1

    return copied_count


def main():
    if not SOURCE_DIR.exists():
        print(f"Source directory does not exist: {SOURCE_DIR}")
        return

    TARGET_DIR.mkdir(parents=True, exist_ok=True)

    source_images = collect_source_images(SOURCE_DIR)
    target_to_sources = build_target_to_sources(CLASS_MAPPING)

    summary_rows = []
    detail_rows = []

    for target_class in sorted(target_to_sources.keys()):
        source_classes = target_to_sources[target_class]

        source_to_images = {}
        missing_sources = []

        for source_class in source_classes:
            if source_class not in source_images:
                missing_sources.append(source_class)
                source_to_images[source_class] = []
            else:
                source_to_images[source_class] = source_images[source_class]

        target_needed = get_target_sample_count(target_class)
        selected_by_source, selected_count, status = stratified_sample(source_to_images, target_needed)

        target_class_dir = TARGET_DIR / target_class
        target_class_dir.mkdir(parents=True, exist_ok=True)

        copied_count = copy_selected_images(target_class_dir, selected_by_source)

        total_available = sum(len(v) for v in source_to_images.values())
        merged_sources_text = "|".join(source_classes)
        missing_sources_text = "|".join(missing_sources) if missing_sources else ""

        print(
            f"[Done] {target_class}: "
            f"sources={merged_sources_text} "
            f"available={total_available} "
            f"target={target_needed} "
            f"copied={copied_count} "
            f"status={status}"
        )

        summary_rows.append({
            "target_class": target_class,
            "source_classes": merged_sources_text,
            "total_available_images": total_available,
            "target_sample_count": target_needed,
            "selected_images": selected_count,
            "copied_images": copied_count,
            "status": status,
            "missing_source_classes": missing_sources_text,
        })

        for source_class in source_classes:
            detail_rows.append({
                "target_class": target_class,
                "source_class": source_class,
                "source_images_available": len(source_to_images[source_class]),
                "selected_from_source": len(selected_by_source[source_class]),
            })

    with open(CSV_PATH, "w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow([
            "section",
            "target_class",
            "source_classes",
            "total_available_images",
            "target_sample_count",
            "selected_images",
            "copied_images",
            "status",
            "missing_source_classes",
            "source_class",
            "source_images_available",
            "selected_from_source",
        ])

        for row in summary_rows:
            writer.writerow([
                "summary",
                row["target_class"],
                row["source_classes"],
                row["total_available_images"],
                row["target_sample_count"],
                row["selected_images"],
                row["copied_images"],
                row["status"],
                row["missing_source_classes"],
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
                "",
                "",
                "",
                row["source_class"],
                row["source_images_available"],
                row["selected_from_source"],
            ])

    print("\nFinished.")
    print(f"Output directory: {TARGET_DIR}")
    print(f"CSV summary: {CSV_PATH}")


if __name__ == "__main__":
    main()