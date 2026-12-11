# YOLOv8 Vehicle Detection Training Guide

## 📊 Dataset Info
- **Path**: `C:\Users\Haz\Documents\projects\traffic management\Vehicle Detection.v3i.yolov8`
- **Classes** (8): Bike, Bus, Car, Ebike, Jeep, Motor, **Tricycle**, Truck
- **Training images**: 188
- **Validation images**: 113
- **GPU**: RTX 5090 (32GB VRAM)

## 🚀 Quick Start

### 1. **Run Training** (takes ~30-60 minutes depending on model size)
```powershell
cd "C:\Users\Haz\Documents\projects\traffic management"
python train_yolo.py
```

### 2. **Validate the Trained Model**
```powershell
python train_yolo.py validate
```

### 3. **Test on an Image**
```powershell
python train_yolo.py test "path\to\image.jpg"
```

## ⚙️ Training Configuration

Edit `train_yolo.py` to adjust:

| Parameter | Default | Notes |
|-----------|---------|-------|
| `MODEL_SIZE` | `yolov8m` | Options: n (nano), s (small), **m (medium)**, l (large), x (xlarge) |
| `EPOCHS` | 100 | Number of training passes |
| `BATCH_SIZE` | 16 | Increase to 32 for faster training (RTX 5090 can handle 64+) |
| `IMG_SIZE` | 640 | Input resolution (640×640 pixels) |
| `PATIENCE` | 20 | Early stopping: stop if no improvement for N epochs |

### Model Size Trade-offs

| Size | Speed | Accuracy | VRAM |
|------|-------|----------|------|
| **nano (n)** | ⚡ Very fast | ⭐⭐⭐ | ~2 GB |
| **small (s)** | 🔥 Fast | ⭐⭐⭐⭐ | ~4 GB |
| **medium (m)** | ✓ Balanced | ⭐⭐⭐⭐⭐ | ~8 GB |
| **large (l)** | 🐢 Slower | ⭐⭐⭐⭐⭐⭐ | ~15 GB |
| **xlarge (x)** | 🐢🐢 Slowest | ⭐⭐⭐⭐⭐⭐ | ~25 GB |

**Recommendation**: Start with `yolov8m` (medium) for good balance. Your 5090 can handle `yolov8l` or even `yolov8x`.

## 📁 Output Structure

After training completes, outputs are saved to:
```
C:\Users\Haz\Documents\projects\traffic management\runs\vehicle_detection\
├── weights/
│   ├── best.pt       ← Best model (lowest validation loss)
│   └── last.pt       ← Last epoch model
├── results.csv       ← Training metrics (loss, accuracy, etc)
├── confusion_matrix.png
├── results.png       ← Training/validation curves
└── ...
```

## 🎯 Using the Trained Model

### In `traffic_viewer.py` (your existing app):
```python
# Replace this line:
model = YOLO("yolov8n.pt")

# With your trained model:
model = YOLO(r"C:\Users\Haz\Documents\projects\traffic management\runs\vehicle_detection\weights\best.pt")
```

The viewer will now detect your custom 8-class vehicles including **Tricycle**!

### Standalone Python:
```python
from ultralytics import YOLO

model = YOLO(r"C:\Users\Haz\Documents\projects\traffic management\runs\vehicle_detection\weights\best.pt")
results = model("image.jpg", conf=0.25)
results[0].plot()
```

## 📊 Expected Training Time

| Model | RTX 5090 | Notes |
|-------|----------|-------|
| yolov8n | ~5-10 min | Fastest, least accurate |
| yolov8s | ~10-20 min | Good speed/accuracy balance |
| yolov8m | ~20-40 min | **Recommended** |
| yolov8l | ~40-80 min | Better accuracy |
| yolov8x | ~80-120 min | Best accuracy |

## 💡 Tips

1. **First Training**: Start with `yolov8m` (50-80 epochs) to see results fast
2. **Monitor Progress**: Watch `runs/vehicle_detection/results.png` while training
3. **Early Stopping**: Training will auto-stop if validation loss plateaus (set by `PATIENCE=20`)
4. **GPU Memory**: If you run out of memory, reduce `BATCH_SIZE` to 8 or 4
5. **Fine-tuning**: If results aren't great, try:
   - Increase `EPOCHS` to 150-200
   - Use `yolov8l` (larger model)
   - Increase `BATCH_SIZE` to 32

## ❓ Troubleshooting

| Issue | Solution |
|-------|----------|
| **Out of CUDA memory** | Reduce `BATCH_SIZE` (16 → 8 → 4) |
| **Training too slow** | Use smaller model (yolov8s or yolov8n) |
| **Poor accuracy** | Train longer (increase `EPOCHS` to 150) or use larger model |
| **Dataset path error** | Script auto-fixes `data.yaml` on first run |

## 🔗 After Training

Once you have `best.pt`, you can:
1. Use it in `traffic_viewer.py` to detect tricycles + vehicles
2. Convert to ONNX for deployment: `model.export(format="onnx")`
3. Export to TensorRT for faster inference: `model.export(format="engine")`
4. Share the model with your team

Enjoy training! 🚀
