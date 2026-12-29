from pathlib import Path
import cv2

BASE = Path(__file__).parent

DATASET = BASE / "yolo_dataset" / "images"
OUTPUT = BASE / "preprocessed"

SPLITS = ["train", "val", "test"]

# کرنل کوچک برای حفظ جزئیات خرابی‌ها
kernel = cv2.getStructuringElement(
    cv2.MORPH_RECT, (3, 3)
)

total_images = 0

for split in SPLITS:

    input_folder = DATASET / split

    if not input_folder.exists():
        raise FileNotFoundError(
            f"Folder not found: {input_folder}"
        )

    images = sorted(input_folder.glob("*.jpg"))

    print(f"\nProcessing {split}: {len(images)} images")

    for image_path in images:

        image = cv2.imread(
            str(image_path),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Cannot read image: {image_path}"
            )

        # 1. Gaussian Blur
        gaussian = cv2.GaussianBlur(
            image, (3, 3), 0
        )

        # 2. Thresholding
        _, threshold = cv2.threshold(
            gaussian,
            127,
            255,
            cv2.THRESH_BINARY
        )

        # معکوس کردن تصویر برای عملیات مورفولوژی
        inverted = cv2.bitwise_not(threshold)

        # 3. Morphological Opening
        opening = cv2.morphologyEx(
            inverted,
            cv2.MORPH_OPEN,
            kernel
        )

        opening = cv2.bitwise_not(opening)

        # 4. Morphological Closing
        closing = cv2.morphologyEx(
            inverted,
            cv2.MORPH_CLOSE,
            kernel
        )

        closing = cv2.bitwise_not(closing)

        results = {
            "original": image,
            "gaussian": gaussian,
            "threshold": threshold,
            "opening": opening,
            "closing": closing
        }

        # ذخیره جداگانه خروجی هر مرحله
        for operation, result in results.items():

            output_folder = (
                OUTPUT / operation / split
            )

            output_folder.mkdir(
                parents=True,
                exist_ok=True
            )

            output_path = (
                output_folder /
                f"{image_path.stem}.png"
            )

            success = cv2.imwrite(
                str(output_path),
                result
            )

            if not success:
                raise IOError(
                    f"Cannot save: {output_path}"
                )

        total_images += 1

    print(f"{split} completed!")

print("\nPreprocessing completed!")
print("Total processed images:", total_images)
print("Output:", OUTPUT)