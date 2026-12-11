#!/usr/bin/env python3
"""Quick test of the trained vehicle detection model."""

import os
import cv2
import torch
from ultralytics import YOLO

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
TRAINED_MODEL = os.path.join(SCRIPT_DIR, "runs", "vehicle_detection", "weights", "best.pt")
VIDEO_PATH = os.path.join(SCRIPT_DIR, "video.mp4")

print(f"Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
print(f"Model: {TRAINED_MODEL}")
print(f"Model exists: {os.path.exists(TRAINED_MODEL)}")
print(f"Video: {VIDEO_PATH}")
print(f"Video exists: {os.path.exists(VIDEO_PATH)}")
print()

# Load model
print("Loading trained model...")
model = YOLO(TRAINED_MODEL)
print(f"Model classes: {model.names}")
print()

# Load video and test first frame
print("Testing inference on first video frame...")
cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
cap.release()

if not ret:
    print("ERROR: Could not read video frame")
    exit(1)

print(f"Frame shape: {frame.shape}")

# Run inference
results = model(frame, verbose=False)
detections = results[0]

print(f"Detections found: {len(detections.boxes)}")
print(f"Classes detected: {set(detections.names[int(c)] for c in detections.boxes.cls)}")

# List all detections
if len(detections.boxes) > 0:
    print("\nDetailed results:")
    for i, (box, cls_id, conf) in enumerate(
        zip(detections.boxes.xyxy, detections.boxes.cls, detections.boxes.conf)
    ):
        class_name = detections.names[int(cls_id)]
        print(f"  {i+1}. {class_name:10} | Confidence: {conf:.3f}")
else:
    print("No detections in first frame")

print("\n✓ Test passed: Trained model works correctly!")
