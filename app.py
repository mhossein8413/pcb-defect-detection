
from pathlib import Path
import json

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from PIL import Image, UnidentifiedImageError
from ultralytics import YOLO

from image_processing import preprocess_board


# Project paths
BASE = Path(__file__).resolve().parent

MODEL_PATH = BASE / "weights" / "best.pt"

CLASS_NAMES = [
    "Open",
    "Short",
    "Mousebite",
    "Spur",
    "Pin-hole",
    "Spurious copper"
]

# BGR colors for drawing bounding boxes
COLORS = [
    (255, 0, 0),
    (0, 255, 0),
    (0, 0, 255),
    (255, 180, 0),
    (255, 0, 255),
    (0, 200, 255)
]


# Page configuration
st.set_page_config(
    page_title="PCB Defect Inspector",
    page_icon="🔬",
    layout="wide"
)

st.markdown("""
<style>
    .main {
        direction: rtl;
    }

    h1, h2, h3, p, label {
        text-align: right;
    }

    [data-testid="stFileUploader"] {
        direction: rtl;
    }
</style>
""", unsafe_allow_html=True)


# Load model only once
@st.cache_resource
def load_model(model_path):

    return YOLO(model_path)


# Application header
st.title("🔬 PCB Defect Inspector")

st.caption(
    "سیستم هوشمند تشخیص و مکان‌یابی خرابی بردهای مدار چاپی"
)

st.divider()


# Check model
if not MODEL_PATH.exists():

    st.error("فایل مدل best.pt پیدا نشد.")

    st.code("weights/best.pt")

    st.stop()


try:

    model = load_model(str(MODEL_PATH))

except Exception as error:

    st.error(f"Model loading error: {error}")

    st.stop()


# Sidebar settings
with st.sidebar:

    st.header("تنظیمات تشخیص")

    confidence = st.slider(
        "حداقل Confidence",
        min_value=0.05,
        max_value=0.95,
        value=0.25,
        step=0.05
    )

    iou_threshold = st.slider(
        "IoU Threshold",
        min_value=0.1,
        max_value=0.9,
        value=0.45,
        step=0.05
    )

    st.divider()

    st.write("**مدل فعال:** YOLO11n")

    st.write("**تعداد کلاس‌ها:** 6")


# Upload image
uploaded_file = st.file_uploader(
    "تصویر PCB را بارگذاری کنید",
    type=["jpg", "jpeg", "png"],
    max_upload_size=20
)


if uploaded_file is not None:

    try:

        # Read uploaded image as RGB
        original_pil = Image.open(
            uploaded_file
        ).convert("RGB")

        original_rgb = np.asarray(
            original_pil
        )

    except (UnidentifiedImageError, OSError) as error:

        st.error(f"Invalid image: {error}")
        st.stop()

    # Convert RGB to OpenCV BGR
    original_bgr = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2BGR
    )

    height, width = original_bgr.shape[:2]

    st.write(
        f"**ابعاد تصویر:** {width} × {height} پیکسل"
    )

    # Shared preprocessing pipeline
    with st.spinner("در حال بهبود تصویر..."):

        processed_data = preprocess_board(
            original_bgr
        )

    processed_gray = processed_data["processed"]

    model_input = processed_data["model_input"]

    # Run YOLO detection
    with st.spinner("شبکه عصبی در حال تشخیص خرابی‌هاست..."):

        prediction = model.predict(
            source=model_input,
            conf=confidence,
            iou=iou_threshold,
            imgsz=640,
            verbose=False
        )[0]

    # Draw on original image
    annotated_bgr = original_bgr.copy()

    detections = []

    if prediction.boxes is not None:

        for box in prediction.boxes:

            # Bounding box coordinates
            coordinates = (
                box.xyxy[0]
                .detach()
                .cpu()
                .numpy()
            )

            x1, y1, x2, y2 = map(
                int,
                np.round(coordinates)
            )

            # Keep coordinates inside image
            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width - 1))

            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height - 1))

            class_id = int(box.cls[0].item())

            score = float(
                box.conf[0].item()
            )

            class_name = CLASS_NAMES[class_id]

            color = COLORS[class_id]

            # Draw bounding box
            cv2.rectangle(
                annotated_bgr,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            # Prepare label
            label = f"{class_name} {score:.2%}"

            font = cv2.FONT_HERSHEY_SIMPLEX

            font_scale = 0.5
            thickness = 1

            (text_width, text_height), baseline = (
                cv2.getTextSize(
                    label,
                    font,
                    font_scale,
                    thickness
                )
            )

            label_y = max(
                y1,
                text_height + baseline + 5
            )

            # Label background
            cv2.rectangle(
                annotated_bgr,
                (x1, label_y - text_height - baseline - 5),
                (x1 + text_width + 8, label_y + baseline),
                color,
                -1
            )

            # Label text
            cv2.putText(
                annotated_bgr,
                label,
                (x1 + 4, label_y - 3),
                font,
                font_scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA
            )

            # Save detection information
            detections.append({
                "نوع خرابی": class_name,
                "Confidence (%)": round(score * 100, 2),
                "X1": x1,
                "Y1": y1,
                "X2": x2,
                "Y2": y2,
                "Width": x2 - x1,
                "Height": y2 - y1
            })

    # Convert images for Streamlit
    processed_rgb = cv2.cvtColor(
        processed_gray,
        cv2.COLOR_GRAY2RGB
    )

    annotated_rgb = cv2.cvtColor(
        annotated_bgr,
        cv2.COLOR_BGR2RGB
    )

    # Display images
    st.divider()

    st.subheader("نتیجه پردازش تصویر")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.image(
            original_rgb,
            caption="تصویر اصلی",
            width="stretch"
        )

    with col2:

        st.image(
            processed_rgb,
            caption="تصویر پس از پیش‌پردازش",
            width="stretch"
        )

    with col3:

        st.image(
            annotated_rgb,
            caption="تصویر دارای خرابی‌های مشخص‌شده",
            width="stretch"
        )

    # Detection statistics
    st.divider()

    st.subheader("گزارش تشخیص")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "تعداد خرابی‌های شناسایی‌شده",
            len(detections)
        )

    with col2:

        st.metric(
            "تعداد انواع خرابی",
            len({
                item["نوع خرابی"]
                for item in detections
            })
        )

    if detections:

        st.success(
            f"{len(detections)} ناحیه مشکوک شناسایی شد."
        )

        dataframe = pd.DataFrame(detections)

        st.dataframe(
            dataframe,
            width="stretch",
            hide_index=True
        )

    else:

        st.info(
            "با آستانه اطمینان فعلی، هیچ خرابی‌ای شناسایی نشد."
        )

    # Create JSON report
    report = {
        "image": uploaded_file.name,
        "image_width": width,
        "image_height": height,
        "detected_count": len(detections),
        "detections": detections
    }

    json_data = json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    ).encode("utf-8")

    st.divider()

    st.subheader("دریافت خروجی")

    col1, col2 = st.columns(2)

    with col1:

        success, encoded = cv2.imencode(
            ".png",
            annotated_bgr
        )

        if success:

            st.download_button(
                "دانلود تصویر دارای کادرها",
                data=encoded.tobytes(),
                file_name="pcb_detection_result.png",
                mime="image/png",
                width="stretch"
            )

    with col2:

        st.download_button(
            "دانلود گزارش JSON",
            data=json_data,
            file_name="pcb_defect_report.json",
            mime="application/json",
            width="stretch"
        )

else:

    st.info(
        "برای شروع، تصویر یک برد مدار چاپی را انتخاب کنید."
    )
