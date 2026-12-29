
from pathlib import Path
import torch
from ultralytics import YOLO

BASE = Path(__file__).resolve().parent

# Final preprocessed dataset
DATA = (
    BASE /
    "preprocessed" /
    "grayscale_combined" /
    "data.yaml"
)

MODEL = "yolo11n.pt"

DEVICE = 0 if torch.cuda.is_available() else "cpu"


def train():

    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA}"
        )

    print("\n========== TRAINING ==========")
    print("Model:", MODEL)
    print("Dataset:", DATA)
    print("Device:", DEVICE)
    print("Epochs: 30")
    print("Image size: 640")
    print("Batch size: 4")

    model = YOLO(MODEL)

    model.train(
        data=str(DATA),

        epochs=30,
        imgsz=640,
        batch=4,

        device=DEVICE,
        workers=0,

        seed=42,
        deterministic=True,

        pretrained=True,
        patience=30,

        # Preserve grayscale input during augmentation
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.2,

        amp=torch.cuda.is_available(),

        project=str(BASE / "runs" / "experiments"),
        name="pcb_grayscale_30_epochs",
        exist_ok=False,

        plots=True,
        save=True,
        val=True
    )

    save_dir = Path(model.trainer.save_dir)

    best_model = save_dir / "weights" / "best.pt"

    print("\n========== COMPLETED ==========")
    print("Results:", save_dir)
    print("Best model:", best_model)
    print("Exists:", best_model.exists())


if __name__ == "__main__":
    train()
