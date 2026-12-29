
from pathlib import Path
import shutil
import cv2

from image_processing import preprocess_board


BASE = Path(__file__).resolve().parent

DATASET = BASE / "yolo_dataset"
OUTPUT = BASE / "preprocessed" / "grayscale_combined"

SPLITS = ["train", "val", "test"]

CLASS_NAMES = [
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Pin-hole",
    "Spurious copper"
]


def main():

    for split in SPLITS:

        image_dir = DATASET / "images" / split
        label_dir = DATASET / "labels" / split

        output_images = OUTPUT / "images" / split
        output_labels = OUTPUT / "labels" / split

        if not image_dir.exists() or not label_dir.exists():
            raise FileNotFoundError(
                f"Dataset split not found: {split}"
            )

        if output_images.exists():
            shutil.rmtree(output_images)

        if output_labels.exists():
            shutil.rmtree(output_labels)

        output_images.mkdir(parents=True)
        output_labels.mkdir(parents=True)

        images = sorted(
            p for p in image_dir.iterdir()
            if p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )

        print(f"\nProcessing {split}: {len(images)} images")

        for index, image_path in enumerate(images):

            label_path = label_dir / f"{image_path.stem}.txt"

            if not label_path.exists():
                raise FileNotFoundError(label_path)

            image = cv2.imread(str(image_path))

            if image is None:
                raise ValueError(f"Cannot read {image_path}")

            # Apply the shared preprocessing pipeline
            results = preprocess_board(image)

            processed = results["model_input"]

            output_path = output_images / image_path.name

            if not cv2.imwrite(str(output_path), processed):
                raise IOError(f"Cannot save {output_path}")

            # Preserve the original YOLO coordinates
            shutil.copy2(
                label_path,
                output_labels / label_path.name
            )

            # Create a visual comparison of the first image
            if split == "train" and index == 0:

                preview_dir = OUTPUT / "previews"
                preview_dir.mkdir(parents=True, exist_ok=True)

                panels = [
                    ("Original", image),
                    ("Grayscale", cv2.cvtColor(
                        results["gray"], cv2.COLOR_GRAY2BGR
                    )),
                    ("Histogram Equalization", cv2.cvtColor(
                        results["equalized"], cv2.COLOR_GRAY2BGR
                    )),
                    ("Final", processed.copy())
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
                    [panel for _, panel in panels]
                )

                cv2.imwrite(
                    str(preview_dir / "comparison.jpg"),
                    comparison
                )

        print(f"{split} completed!")

    # Generate YOLO configuration
    yaml_content = f"""path: "{OUTPUT.resolve().as_posix()}"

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

    print("\nPreprocessing completed!")
    print("Output:", OUTPUT)


if __name__ == "__main__":
    main()
