# PCB Defect Detection

A PCB defect detection project using digital image
processing and YOLO object detection.

## Defect Classes

1. Open
2. Short
3. Mousebite
4. Spur
5. Pin-hole
6. Spurious copper

## Project Structure

- check_dataset.py: Dataset validation
- prepare_yolo.py: Dataset preparation
- preprocess.py: Image preprocessing
- train.py: YOLO model training
- yolo_dataset/: Dataset configuration and local data

## Requirements

Install dependencies:

```bash
pip install -r requirements.txt