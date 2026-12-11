"""
YOLO v8 Training Script for Vehicle Detection
Trains on RTX 5090 GPU with the Vehicle Detection dataset

Dataset: Vehicle Detection.v3i.yolov8
Classes: Bike, Bus, Car, Ebike, Jeep, Motor, Tricycle, Truck (8 total)
"""

import os
import torch
from pathlib import Path
from ultralytics import YOLO

# ============================================================================
# Configuration
# ============================================================================
DATASET_ROOT = Path(r"C:\Users\Haz\Documents\projects\traffic management\Vehicle Detection.v3i.yolov8")
DATA_YAML = DATASET_ROOT / "data.yaml"

# Training hyperparameters
MODEL_SIZE = "m"  # nano=n, small=s, medium=m, large=l, xlarge=x
EPOCHS = 100
BATCH_SIZE = 16         # Adjust based on GPU memory (RTX 5090 = 32GB, can handle 32)
IMG_SIZE = 640
PATIENCE = 20           # Early stopping patience
DEVICE = 0              # GPU device index (0 = first GPU)

# Output directory
RUNS_DIR = Path(r"C:\Users\Haz\Documents\projects\traffic management\runs")
PROJECT_NAME = "vehicle_detection"

# ============================================================================
# Setup
# ============================================================================
def setup_dataset():
    """Verify dataset and fix data.yaml paths if needed."""
    print("[*] Verifying dataset structure...")
    
    required_paths = [
        DATASET_ROOT / "train" / "images",
        DATASET_ROOT / "train" / "labels",
        DATASET_ROOT / "valid" / "images",
        DATASET_ROOT / "valid" / "labels",
    ]
    
    for p in required_paths:
        if not p.exists():
            raise FileNotFoundError(f"Missing: {p}")
        count = len(list(p.glob("*")))
        print(f"  ✓ {p.relative_to(DATASET_ROOT)}: {count} files")
    
    # Fix data.yaml paths
    print("\n[*] Fixing data.yaml paths...")
    yaml_content = f"""train: {DATASET_ROOT / 'train' / 'images'}
val: {DATASET_ROOT / 'valid' / 'images'}
test: {DATASET_ROOT / 'test' / 'images'}

nc: 8
names: ['Bike', 'Bus', 'Car', 'Ebike', 'Jeep', 'Motor', 'Tricycle', 'Truck']
"""
    
    # Backup original
    if DATA_YAML.exists():
        backup = DATA_YAML.with_suffix(".yaml.bak")
        if not backup.exists():
            import shutil
            shutil.copy(DATA_YAML, backup)
            print(f"  ✓ Original saved to: {backup.name}")
    
    # Write fixed version
    DATA_YAML.write_text(yaml_content)
    print(f"  ✓ Fixed data.yaml written")
    
    return str(DATA_YAML)


def check_gpu():
    """Verify GPU availability and memory."""
    print("\n[*] GPU Status:")
    print(f"  CUDA available: {torch.cuda.is_available()}")
    print(f"  CUDA version: {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(DEVICE)}")
        mem_total = torch.cuda.get_device_properties(DEVICE).total_memory / 1e9
        print(f"  Memory: {mem_total:.1f} GB")


# ============================================================================
# Training
# ============================================================================
def train():
    """Train YOLOv8 model on vehicle detection dataset."""
    
    print("\n" + "="*70)
    print("YOLO v8 VEHICLE DETECTION TRAINING")
    print("="*70)
    
    # Setup
    data_yaml_path = setup_dataset()
    check_gpu()
    
    # Create output directory
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    
    print("\n[*] Training Parameters:")
    print(f"  Model: YOLOv8{MODEL_SIZE}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Image size: {IMG_SIZE}×{IMG_SIZE}")
    print(f"  Device: cuda:{DEVICE}")
    print(f"  Output: {RUNS_DIR / PROJECT_NAME}")
    
    # Load a pretrained model
    print(f"\n[*] Loading YOLOv8{MODEL_SIZE} pretrained weights...")
    model = YOLO(f"yolov8{MODEL_SIZE}.pt")
    
    # Train
    print("\n[*] Starting training...")
    print("-" * 70)
    
    results = model.train(
        data=data_yaml_path,
        epochs=EPOCHS,
        imgsz=IMG_SIZE,
        batch=BATCH_SIZE,
        patience=PATIENCE,
        device=DEVICE,
        project=str(RUNS_DIR),
        name=PROJECT_NAME,
        save=True,
        verbose=True,
        
        # Data augmentation
        augment=True,
        mosaic=1.0,
        fliplr=0.5,
        flipud=0.1,
        degrees=10,
        translate=0.1,
        scale=0.5,
        
        # Loss weights
        cls=0.5,
        
        # Optimization
        optimizer="SGD",
        lr0=0.01,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        
        # Validation
        val=True,
        save_period=10,
        cache=True,
    )
    
    print("-" * 70)
    print("\n[✓] Training complete!")
    
    # Results summary
    best_model = RUNS_DIR / PROJECT_NAME / "weights" / "best.pt"
    last_model = RUNS_DIR / PROJECT_NAME / "weights" / "last.pt"
    
    if best_model.exists():
        print(f"\n[✓] Best model saved: {best_model}")
    if last_model.exists():
        print(f"[✓] Last model saved: {last_model}")
    
    print("\n[*] Results directory:", RUNS_DIR / PROJECT_NAME)
    print("    - weights/best.pt  → Best performing model")
    print("    - weights/last.pt  → Last epoch")
    print("    - results.csv      → Training metrics")
    
    return results


# ============================================================================
# Validation & Testing
# ============================================================================
def validate_model(model_path: str = None):
    """Validate the trained model."""
    if model_path is None:
        model_path = RUNS_DIR / PROJECT_NAME / "weights" / "best.pt"
    
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return
    
    print(f"\n[*] Validating model: {model_path}")
    model = YOLO(str(model_path))
    metrics = model.val()
    
    print("\n[✓] Validation complete")
    print(f"  mAP@0.5: {metrics.box.map50:.3f}")
    print(f"  mAP@0.5:0.95: {metrics.box.map:.3f}")
    
    return metrics


def test_on_image(image_path: str, model_path: str = None):
    """Test model on a single image."""
    if model_path is None:
        model_path = RUNS_DIR / PROJECT_NAME / "weights" / "best.pt"
    
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return
    
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        return
    
    print(f"\n[*] Testing on: {image_path}")
    model = YOLO(str(model_path))
    results = model(image_path, conf=0.25)
    
    # Display results
    results[0].plot()
    print("[✓] Detection complete")
    
    return results


# ============================================================================
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        cmd = sys.argv[1].lower()
        if cmd == "validate":
            validate_model()
        elif cmd == "test":
            if len(sys.argv) > 2:
                test_on_image(sys.argv[2])
            else:
                print("Usage: python train_yolo.py test <image_path>")
        else:
            print(f"Unknown command: {cmd}")
    else:
        # Default: train
        train()
