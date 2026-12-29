from pathlib import Path
import cv2
import random
import shutil
import hashlib

# مسیرها
BASE = Path(__file__).parent

DATASET = BASE / "pics" / "DeepPCB-master" / "PCBData"
OUTPUT = BASE / "yolo_dataset"

# کلاس‌های DeepPCB به YOLO
CLASS_MAP = {
    1: 0,  # Open
    2: 1,  # Short
    3: 2,  # Mousebite
    4: 3,  # Spur
    6: 4,  # Pin-hole
    5: 5   # Spurious copper
}

CLASS_NAMES = [
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Pin-hole",
    "Spurious copper"
]

# نسبت تقسیم دیتاست
RATIOS = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15
}

# نسبت تصاویر سالم به خراب
HEALTHY_RATIO = 0.10

random.seed(42)

# پیدا کردن گروه‌های دیتاست
groups = sorted(DATASET.glob("group*"))

if len(groups) < 3:
    raise ValueError("Not enough dataset groups")

random.shuffle(groups)

# تعداد کل تصاویر خراب
total_images = sum(
    len(list(group.rglob("*_test.jpg")))
    for group in groups
)

targets = {
    split: total_images * ratio
    for split, ratio in RATIOS.items()
}

counts = {
    split: 0
    for split in RATIOS
}

assignments = {}

# تقسیم بر اساس گروه، نه تصویر
groups.sort(
    key=lambda g: len(list(g.rglob("*_test.jpg"))),
    reverse=True
)

for i, group in enumerate(groups):

    size = len(list(group.rglob("*_test.jpg")))

    if i < 3:
        split = list(RATIOS)[i]
    else:
        split = max(
            RATIOS,
            key=lambda s: (
                targets[s] - counts[s]
            ) / targets[s]
        )

    assignments[group] = split
    counts[split] += size


# حذف خروجی قبلی برای جلوگیری از باقی ماندن تصاویر اضافی
if OUTPUT.exists():
    shutil.rmtree(OUTPUT)


# ساخت فولدرهای خروجی
for split in RATIOS:

    (OUTPUT / "images" / split).mkdir(
        parents=True, exist_ok=True
    )

    (OUTPUT / "labels" / split).mkdir(
        parents=True, exist_ok=True
    )


# جلوگیری از تصاویر سالم تکراری
healthy_hashes = {}

# لیست تصاویر سالم هر بخش
healthy_candidates = {
    split: []
    for split in RATIOS
}

# آمار دیتاست
stats = {
    split: {
        "defective": 0,
        "healthy": 0,
        "defects": 0
    }
    for split in RATIOS
}


# پردازش گروه‌ها
for group, split in assignments.items():

    print(f"Processing {group.name} -> {split}")

    # پیدا کردن تصاویر خراب
    test_images = sorted(
        group.rglob("*_test.jpg")
    )

    for image_path in test_images:

        stem = image_path.name.replace(
            "_test.jpg", ""
        )

        label_path = (
            group /
            f"{image_path.parent.name}_not" /
            f"{stem}.txt"
        )

        if not label_path.exists():
            raise FileNotFoundError(label_path)

        image = cv2.imread(str(image_path))

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        height, width = image.shape[:2]

        yolo_labels = []

        # تبدیل مختصات به فرمت YOLO
        with open(label_path, "r") as file:

            for line in file:

                if not line.strip():
                    continue

                x1, y1, x2, y2, old_id = map(
                    int, line.split()
                )

                if old_id not in CLASS_MAP:
                    raise ValueError(
                        f"Unknown class: {old_id}"
                    )

                if not (
                    0 <= x1 < x2 <= width
                    and 0 <= y1 < y2 <= height
                ):
                    raise ValueError(
                        f"Invalid coordinates in {label_path}"
                    )

                class_id = CLASS_MAP[old_id]

                x_center = (
                    (x1 + x2) / 2 / width
                )

                y_center = (
                    (y1 + y2) / 2 / height
                )

                box_width = (x2 - x1) / width
                box_height = (y2 - y1) / height

                yolo_labels.append(
                    f"{class_id} "
                    f"{x_center:.6f} "
                    f"{y_center:.6f} "
                    f"{box_width:.6f} "
                    f"{box_height:.6f}"
                )

        # کپی تصویر خراب
        shutil.copy2(
            image_path,
            OUTPUT / "images" / split / image_path.name
        )

        # ذخیره لیبل YOLO
        output_label = (
            OUTPUT / "labels" / split /
            f"{image_path.stem}.txt"
        )

        output_label.write_text(
            "\n".join(yolo_labels),
            encoding="utf-8"
        )

        stats[split]["defective"] += 1
        stats[split]["defects"] += len(yolo_labels)


    # جمع‌آوری تصاویر سالم
    temp_images = sorted(
        group.rglob("*_temp.jpg")
    )

    for image_path in temp_images:

        image_hash = hashlib.sha256(
            image_path.read_bytes()
        ).hexdigest()

        # جلوگیری از تصاویر تکراری
        if image_hash in healthy_hashes:

            if healthy_hashes[image_hash] != split:
                raise ValueError(
                    "Duplicate healthy image across splits"
                )

            continue

        healthy_hashes[image_hash] = split

        healthy_candidates[split].append(
            image_path
        )


# انتخاب تعداد محدودی از تصاویر سالم
for split in RATIOS:

    healthy_limit = round(
        stats[split]["defective"] * HEALTHY_RATIO
    )

    candidates = healthy_candidates[split]

    if len(candidates) < healthy_limit:
        raise ValueError(
            f"Not enough healthy images in {split}"
        )

    selected_healthy = random.sample(
        candidates,
        healthy_limit
    )

    for image_path in selected_healthy:

        # کپی تصویر سالم
        shutil.copy2(
            image_path,
            OUTPUT / "images" / split / image_path.name
        )

        # فایل لیبل خالی برای تصویر سالم
        empty_label = (
            OUTPUT / "labels" / split /
            f"{image_path.stem}.txt"
        )

        empty_label.write_text(
            "",
            encoding="utf-8"
        )

        stats[split]["healthy"] += 1


# ساخت فایل data.yaml
yaml_content = f"""path: {OUTPUT.resolve().as_posix()}

train: images/train
val: images/val
test: images/test

nc: 6

names:
  0: Open
  1: Short
  2: Mousebite
  3: Spur
  4: Pin-hole
  5: Spurious copper
"""

(OUTPUT / "data.yaml").write_text(
    yaml_content,
    encoding="utf-8"
)


# نمایش گزارش نهایی
print("\nDataset preparation completed!")

for split, values in stats.items():

    print(f"\n{split.upper()}")
    print("Defective images:", values["defective"])
    print("Healthy images:", values["healthy"])
    print("Total defects:", values["defects"])

print("\nTotal defective images:", sum(
    stats[s]["defective"] for s in RATIOS
))

print("Total healthy images:", sum(
    stats[s]["healthy"] for s in RATIOS
))

print("\nOutput:", OUTPUT)