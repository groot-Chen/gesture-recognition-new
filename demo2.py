# d:\gesture-recognition\.venv\Scripts\python.exe -m streamlit run d:\gesture-recognition\demo2.py
from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import cv2
import mediapipe as mp
import numpy as np
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms
from torchvision.models import (
    EfficientNet_B0_Weights,
    MobileNet_V3_Large_Weights,
    ResNet18_Weights,
)

IMG_SIZE = 224
HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")

MODEL_CONFIGS = {
    "EfficientNet-B0": {
        "checkpoint": Path(r"D:\gesture-recognition\valid_resluts\efficientnet_b0\best_efficientnet_b0.pth"),
    },
    "MobileNetV3": {
        "checkpoint": Path(r"D:\gesture-recognition\valid_resluts\mobilenetv3\best_mobilenetv3.pth"),
    },
    "ResNet18": {
        "checkpoint": Path(r"D:\gesture-recognition\valid_resluts\resnet18\best_resnet18.pth"),
    },
}


def build_model(model_key: str, num_classes: int) -> nn.Module:
    if model_key == "EfficientNet-B0":
        model = models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        head = model.classifier[-1]
        if not isinstance(head, nn.Linear):
            raise TypeError("EfficientNet classifier head is not nn.Linear")
        model.classifier[-1] = nn.Linear(head.in_features, num_classes)
        return model

    if model_key == "MobileNetV3":
        model = models.mobilenet_v3_large(weights=MobileNet_V3_Large_Weights.DEFAULT)
        head = model.classifier[-1]
        if not isinstance(head, nn.Linear):
            raise TypeError("MobileNetV3 classifier head is not nn.Linear")
        model.classifier[-1] = nn.Linear(head.in_features, num_classes)
        return model

    if model_key == "ResNet18":
        model = models.resnet18(weights=ResNet18_Weights.DEFAULT)
        head = model.fc
        if not isinstance(head, nn.Linear):
            raise TypeError("ResNet18 fc head is not nn.Linear")
        model.fc = nn.Linear(head.in_features, num_classes)
        return model

    raise ValueError(f"Unsupported model key: {model_key}")


def get_val_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])


def load_checkpoint(checkpoint_path: Path, device: torch.device):
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError("Checkpoint format is invalid: expected dict.")
    if "model_state_dict" not in ckpt:
        raise ValueError("Checkpoint does not contain 'model_state_dict'.")
    if "class_names" not in ckpt:
        raise ValueError("Checkpoint does not contain 'class_names'.")

    class_names = ckpt["class_names"]
    if not isinstance(class_names, list) or not all(isinstance(x, str) for x in class_names):
        raise ValueError("class_names in checkpoint is invalid.")

    return ckpt["model_state_dict"], class_names, ckpt


@st.cache_resource
def load_predictor(model_key: str):
    checkpoint_path = MODEL_CONFIGS[model_key]["checkpoint"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")

    state_dict, class_names, ckpt = load_checkpoint(checkpoint_path, device)

    model = build_model(model_key, len(class_names))
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    transform = get_val_transform()
    return model, transform, class_names, device, ckpt


def classify_crop(crop_pil: Image.Image, model, transform, class_names, device):
    if crop_pil.mode != "RGB":
        crop_pil = crop_pil.convert("RGB")

    x = transform(crop_pil).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)
        conf, pred_idx = probs.max(dim=1)

    pred_idx = int(pred_idx.item())
    confidence = float(conf.item())
    pred_name = class_names[pred_idx]

    return pred_name, confidence


@st.cache_resource
def load_hand_landmarker():
    if not HAND_LANDMARKER_MODEL_PATH.is_file():
        urlretrieve(HAND_LANDMARKER_MODEL_URL, HAND_LANDMARKER_MODEL_PATH)

    base_options = mp.tasks.BaseOptions(model_asset_path=str(HAND_LANDMARKER_MODEL_PATH))
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.5,
    )
    return mp.tasks.vision.HandLandmarker.create_from_options(options)


def detect_hands_and_draw(image_pil: Image.Image, model, transform, class_names, device):
    image_rgb = np.array(image_pil.convert("RGB"))
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    output_bgr = image_bgr.copy()

    results_data = []
    hand_landmarker = load_hand_landmarker()
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image_rgb)
    detection_result = hand_landmarker.detect(mp_image)

    if not detection_result.hand_landmarks:
        return cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB), results_data

    h, w, _ = image_rgb.shape

    for hand_landmarks in detection_result.hand_landmarks:
        xs = [lm.x for lm in hand_landmarks]
        ys = [lm.y for lm in hand_landmarks]

        x_min = max(int(min(xs) * w) - 40, 0)
        y_min = max(int(min(ys) * h) - 40, 0)
        x_max = min(int(max(xs) * w) + 40, w)
        y_max = min(int(max(ys) * h) + 40, h)

        if x_max <= x_min or y_max <= y_min:
            continue

        crop_rgb = image_rgb[y_min:y_max, x_min:x_max]
        if crop_rgb.size == 0:
            continue

        crop_pil = Image.fromarray(crop_rgb)
        pred_name, confidence = classify_crop(
            crop_pil, model, transform, class_names, device
        )

        label_text = f"{pred_name} ({confidence * 100:.1f}%)"

        cv2.rectangle(output_bgr, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)

        text_y = y_min - 10 if y_min - 10 > 20 else y_min + 25
        cv2.putText(
            output_bgr,
            label_text,
            (x_min, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )

        results_data.append({
            "bbox": [x_min, y_min, x_max, y_max],
            "label": pred_name,
            "confidence": confidence,
        })

    output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)
    return output_rgb, results_data


def main():
    st.set_page_config(page_title="Gesture Detection + Classification Demo", layout="wide")

    st.title("Gesture Detection + Classification Demo")
    st.caption("Upload an image, detect the hand region, and classify the gesture.")

    model_key = st.sidebar.selectbox("Select Model", list(MODEL_CONFIGS.keys()))

    try:
        model, transform, class_names, device, ckpt = load_predictor(model_key)
    except Exception as e:
        st.error(f"Failed to load predictor: {e}")
        st.stop()

    st.sidebar.write("Checkpoint Path")
    st.sidebar.code(str(MODEL_CONFIGS[model_key]["checkpoint"]))

    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
    )

    if uploaded_file is None:
        st.info("Please upload an image first.")
        return

    image = Image.open(uploaded_file)

    if st.button("Start Detection and Prediction"):
        result_image, results_data = detect_hands_and_draw(
            image, model, transform, class_names, device
        )

        col1, col2 = st.columns([1.2, 1])

        with col1:
            st.subheader("Result Image")
            st.image(result_image, use_container_width=True)

        with col2:
            st.subheader("Detection Results")
            if not results_data:
                st.warning("No hand detected in the image.")
            else:
                for i, item in enumerate(results_data, start=1):
                    st.markdown(f"**Hand {i}**")
                    st.write(f"Predicted Class: {item['label']}")
                    st.write(f"Confidence: {item['confidence'] * 100:.2f}%")
                    st.write(f"BBox: {item['bbox']}")


if __name__ == "__main__":
    main()