
from pathlib import Path
from collections import Counter
import cv2
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
DATASET = BASE / "yolo_dataset"

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Pin-hole",
    "Spurious copper"
]

COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 255, 0),
    (255, 0, 255),
    (0, 255, 255)
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

total_stats = Counter()
all_errors = []
sample = None


def get_images(folder):
    return sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )


for split in SPLITS:

    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    if not image_dir.exists() or not label_dir.exists():
        raise FileNotFoundError(f"Missing folders: {split}")

    images = get_images(image_dir)
    labels = sorted(label_dir.glob("*.txt"))

    image_map = {p.stem: p for p in images}
    label_map = {p.stem: p for p in labels}

    missing_labels = set(image_map) - set(label_map)
    extra_labels = set(label_map) - set(image_map)

    print(f"\n========== {split.upper()} ==========")
    print("Images:", len(images))
    print("Labels:", len(labels))
    print("Missing labels:", len(missing_labels))
    print("Extra labels:", len(extra_labels))

    total_stats[f"{split}_images"] = len(images)
    total_stats[f"{split}_labels"] = len(labels)

    for name in sorted(missing_labels):
        all_errors.append(f"Missing label: {split}/{name}")

    for name in sorted(extra_labels):
        all_errors.append(f"Extra label: {split}/{name}")

    stats = Counter()

    for image_path in images:

        label_path = label_map.get(image_path.stem)

        if label_path is None:
            continue

        image = cv2.imread(str(image_path))

        if image is None:
            all_errors.append(f"Cannot read image: {image_path}")
            continue

        height, width = image.shape[:2]

        lines = label_path.read_text(
            encoding="utf-8"
        ).splitlines()

        if not any(line.strip() for line in lines):
            stats["healthy"] += 1
            total_stats["healthy"] += 1
            continue

        stats["defective"] += 1
        total_stats["defective"] += 1

        for line_number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            try:
                values = list(map(float, line.split()))

                if len(values) != 5:
                    raise ValueError("Expected 5 values")

                class_value, xc, yc, bw, bh = values

                if not class_value.is_integer():
                    raise ValueError("Class ID must be integer")

                class_id = int(class_value)

                if not 0 <= class_id < len(CLASS_NAMES):
                    raise ValueError("Unknown class ID")

                if not (
                    0 <= xc <= 1
                    and 0 <= yc <= 1
                    and 0 < bw <= 1
                    and 0 < bh <= 1
                ):
                    raise ValueError("Invalid normalized coordinates")

                if not (
                    xc - bw / 2 >= -1e-6
                    and yc - bh / 2 >= -1e-6
                    and xc + bw / 2 <= 1.000001
                    and yc + bh / 2 <= 1.000001
                ):
                    raise ValueError("Bounding box outside image")

                stats[CLASS_NAMES[class_id]] += 1
                total_stats[CLASS_NAMES[class_id]] += 1

            except ValueError as error:
                all_errors.append(
                    f"{label_path.name}, line {line_number}: {error}"
                )

        if sample is None and len(lines) > 0:
            sample = (image_path, label_path)


    print("Healthy images:", stats["healthy"])
    print("Defective images:", stats["defective"])

    print("Defect statistics:")

    for name in CLASS_NAMES:
        print(f"{name}: {stats[name]}")


print("\n========== FINAL REPORT ==========")

print("Total images:",
      sum(total_stats[f"{s}_images"] for s in SPLITS))

print("Healthy images:", total_stats["healthy"])
print("Defective images:", total_stats["defective"])

print("\nClass statistics:")

for name in CLASS_NAMES:
    print(f"{name}: {total_stats[name]}")

print("\nTotal errors:", len(all_errors))

for error in all_errors[:30]:
    print(error)


# نمایش نمونه لیبل روی تصویر
if sample:

    image_path, label_path = sample
    image = cv2.imread(str(image_path))

    height, width = image.shape[:2]

    for line in label_path.read_text(encoding="utf-8").splitlines():

        if not line.strip():
            continue

        class_id, xc, yc, bw, bh = map(
            float, line.split()
        )

        class_id = int(class_id)

        x1 = int((xc - bw / 2) * width)
        y1 = int((yc - bh / 2) * height)
        x2 = int((xc + bw / 2) * width)
        y2 = int((yc + bh / 2) * height)

        color = COLORS[class_id]

        cv2.rectangle(
            image, (x1, y1), (x2, y2), color, 2
        )

        cv2.putText(
            image,
            CLASS_NAMES[class_id],
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            color,
            1
        )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(10, 10))
    plt.imshow(image)
    plt.title(image_path.name)
    plt.axis("off")
    plt.show()
