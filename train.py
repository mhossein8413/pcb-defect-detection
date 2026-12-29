from pathlib import Path
from ultralytics import YOLO

BASE = Path(__file__).parent
DATA = BASE / "yolo_dataset" / "data.yaml"

model = YOLO("yolo11n.pt")

if __name__ == "__main__":
    model.train(
        data=str(DATA),
        epochs=50,
        imgsz=640,
        batch=8,
        workers=0,
        project=str(BASE / "runs"),
        name="pcb_defect_detection"
    )