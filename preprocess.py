
from pathlib import Path
import shutil
import cv2

BASE = Path(__file__).resolve().parent

DATASET = BASE / "yolo_dataset"
OUTPUT = BASE / "preprocessed"

SPLITS = ["train", "val", "test"]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

CLASS_NAMES = [
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Pin-hole",
    "Spurious copper"
]


def histogram_equalization(image):
    """
    Histogram Equalization on luminance channel.
    Preserve the original color information.
    """

    ycrcb = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2YCrCb
    )

    y, cr, cb = cv2.split(ycrcb)

    y_equalized = cv2.equalizeHist(y)

    result = cv2.merge(
        (y_equalized, cr, cb)
    )

    return cv2.cvtColor(
        result,
        cv2.COLOR_YCrCb2BGR
    )


def gaussian_smoothing(image):
    """
    Gaussian smoothing with a small 3x3 kernel.
    """

    return cv2.GaussianBlur(
        image,
        (3, 3),
        0
    )


def save_data_yaml(output_root):

    yaml_content = f"""path: "{output_root.as_posix()}"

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

    (output_root / "data.yaml").write_text(
        yaml_content,
        encoding="utf-8"
    )


def main():

    if not DATASET.exists():
        raise FileNotFoundError(DATASET)

    variants = [
        "histogram_equalization",
        "gaussian",
        "histogram_equalization_gaussian"
    ]

    # Remove previous generated datasets
    for variant in variants:

        variant_root = OUTPUT / variant

        if variant_root.exists():
            shutil.rmtree(variant_root)

        for split in SPLITS:

            (variant_root / "images" / split).mkdir(
                parents=True,
                exist_ok=True
            )

            (variant_root / "labels" / split).mkdir(
                parents=True,
                exist_ok=True
            )

        save_data_yaml(variant_root)

    total_images = 0

    for split in SPLITS:

        image_folder = DATASET / "images" / split
        label_folder = DATASET / "labels" / split

        if not image_folder.exists():
            raise FileNotFoundError(image_folder)

        images = sorted(
            p for p in image_folder.iterdir()
            if p.suffix.lower() in IMAGE_EXTENSIONS
        )

        print(f"\nProcessing {split}: {len(images)} images")

        for index, image_path in enumerate(images):

            label_path = label_folder / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(
                    f"Missing label: {label_path}"
                )

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(
                    f"Cannot read image: {image_path}"
                )

            # Generate processed versions
            equalized = histogram_equalization(image)

            gaussian = gaussian_smoothing(image)

            combined = gaussian_smoothing(equalized)

            results = {
                "histogram_equalization": equalized,
                "gaussian": gaussian,
                "histogram_equalization_gaussian": combined
            }

            # Save each version with its original label
            for variant, result in results.items():

                output_root = OUTPUT / variant

                output_image = (
                    output_root /
                    "images" /
                    split /
                    image_path.name
                )

                output_label = (
                    output_root /
                    "labels" /
                    split /
                    label_path.name
                )

                if not cv2.imwrite(
                    str(output_image),
                    result
                ):
                    raise IOError(
                        f"Cannot save image: {output_image}"
                    )

                shutil.copy2(
                    label_path,
                    output_label
                )

            # Save a comparison preview
            if split == "train" and index == 0:

                preview_folder = OUTPUT / "previews"
                preview_folder.mkdir(
                    parents=True,
                    exist_ok=True
                )

                panels = [
                    ("Original", image),
                    ("Histogram Equalization", equalized),
                    ("Gaussian", gaussian),
                    ("Equalization + Gaussian", combined)
                ]

                for title, panel in panels:

                    cv2.putText(
                        panel,
                        title,
                        (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (0, 0, 255),
                        2
                    )

                comparison = cv2.hconcat(
                    [panel.copy() for _, panel in panels]
                )

                cv2.imwrite(
                    str(preview_folder / "comparison.jpg"),
                    comparison
                )

            total_images += 1

        print(f"{split} completed!")

    print("\nPreprocessing completed!")

    print("Source images:", total_images)

    print("Generated variants:", len(variants))

    print(
        "Total generated images:",
        total_images * len(variants)
    )

    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
