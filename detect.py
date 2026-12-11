"""
Traffic Management - Vehicle Detection
Detects: car, truck, motorcycle, bus, bicycle (tricycle proxy)
Uses a pre-trained YOLOv8 model (COCO classes).
"""

import sys
import cv2
import torch
from pathlib import Path
from ultralytics import YOLO

# --- Configuration ---
MODEL_NAME = "yolov8n.pt"   # nano - fastest. Try "yolov8m.pt" for better accuracy.
CONFIDENCE = 0.25           # minimum confidence to show a box
DEVICE = "cuda"             # RTX 5090. Fall back to CPU if no GPU.
VEHICLES_OF_INTEREST = ["car", "truck", "motorcycle", "bus", "bicycle"]

def get_device() -> str:
    """Return 'cuda' if a GPU is available, else 'cpu'."""
    return DEVICE if torch.cuda.is_available() else "cpu"

def load_model() -> YOLO:
    """Load (and auto-download if needed) a pre-trained YOLOv8 model."""
    dev = get_device()
    print(f"[i] Loading model: {MODEL_NAME}  |  device: {dev}")
    model = YOLO(MODEL_NAME)  # downloads to ./yolov8n.pt on first use
    if dev == "cuda":
        print(f"[i] GPU: {torch.cuda.get_device_name(0)}")
    print("[i] Model loaded.")
    return model

def detect(image_path: str) -> None:
    """Run detection on a single image and display it."""
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    model = load_model()
    results = model(img, conf=CONFIDENCE, device=get_device(), verbose=False)

    # Filter results to vehicles of interest (optional)
    names = model.names  # {0: 'person', 2: 'car', ...}
    keep_ids = {v for v, k in names.items() if k in VEHICLES_OF_INTEREST}

    annotated = results[0].plot()

    # Print detected classes
    detected = set()
    for box in results[0].boxes:
        cls = int(box.cls[0])
        if cls in keep_ids:
            detected.add(names[cls])

    print(f"[i] Image: {image_path}")
    print(f"[i] Detected vehicle types: {sorted(detected) if detected else 'none'}")

    cv2.imshow("Traffic Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python detect.py <image_path>")
        sys.exit(1)
    detect(sys.argv[1])
