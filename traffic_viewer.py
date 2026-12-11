"""
Traffic Management - Real-Time Vehicle Detection Viewer (Tkinter + YOLO on GPU)
==============================================================================
Plays video.mp4 in a Tkinter window and runs a trained custom vehicle-detection
model on every frame, drawing bounding boxes live. Inference runs on your GPU (CUDA).

Trained model detects 8 vehicle classes:
  Bike, Bus, Car, Ebike, Jeep, Motor, Tricycle, Truck

Model modes:
  1) "Custom Trained (8 classes)" -> Your trained model (best.pt)
                                     Detects Bike, Bus, Car, Ebike, Jeep, Motor,
                                     Tricycle, Truck with high accuracy.
  2) "YOLOv8 COCO (pretrained)"   -> Standard pretrained model.
                                     Fallback option if trained model is missing.

Run:
    python traffic_viewer.py [path/to/video.mp4]
"""

import os
import sys
import time
import threading
import tkinter as tk
from tkinter import ttk

import cv2
import torch
import numpy as np
from PIL import Image, ImageTk
from ultralytics import YOLO

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
VIDEO_PATH = sys.argv[1] if len(sys.argv) > 1 else os.path.join(SCRIPT_DIR, "video.mp4")

# Trained model (custom 8-class vehicle detection)
TRAINED_MODEL = r"C:\Users\Haz\Documents\projects\traffic management\runs\vehicle_detection\weights\best.pt"
# Fallback pretrained model (COCO)
FALLBACK_MODEL = "yolov8n.pt"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Class names for both models
VEHICLE_NAMES = {
    "bike", "bus", "car", "ebike", "jeep", "motor", "tricycle", "truck",
    "motorcycle", "bicycle", "van", "jeepney", "motorbike", "pickup",
}

MODEL_OPTIONS = ["Custom Trained (8 classes)", "YOLOv8 COCO (pretrained)"]

# Dark theme colors
C_BG = "#1e1e2e"
C_PANEL = "#27273a"
C_ACCENT = "#4cc3ff"
C_TEXT = "#e6e6f0"
C_MUTED = "#9aa0b4"


# ----------------------------------------------------------------------------
# Detection engine (runs in a background thread)
# ----------------------------------------------------------------------------
class DetectionEngine:
    def __init__(self, video_path: str, device: str):
        self.video_path = video_path
        self.device = device

        self._model = None
        self._names = {}
        self._mode = "trained"
        self._conf = 0.35

        self._lock = threading.Lock()
        self._latest = None          # annotated BGR frame (numpy)
        self._summary = ""           # human readable detection summary
        self._frame_idx = 0
        self._total = max(1, 0)
        self._fps_proc = 0.0
        self._paused = True
        self._seek_to = None
        self._advance = False
        self._finished = False
        self._ready = False
        self._stop = threading.Event()
        self._status = "Idle"
        self._worker = None

    # -- public API ---------------------------------------------------------
    def status(self) -> str:
        with self._lock:
            return self._status

    def is_ready(self) -> bool:
        with self._lock:
            return self._ready

    def set_confidence(self, value: float):
        with self._lock:
            self._conf = value

    def set_model(self, option: str):
        """Load (or switch) model on a background thread."""
        mode = "trained" if option.startswith("Custom") else "coco"
        self._status = "Loading model..."

        def job():
            try:
                with self._lock:
                    if mode == "trained":
                        if os.path.exists(TRAINED_MODEL):
                            model = YOLO(TRAINED_MODEL)
                        else:
                            raise FileNotFoundError(f"Trained model not found: {TRAINED_MODEL}")
                    else:  # COCO fallback
                        model = YOLO(FALLBACK_MODEL)
                    
                    self._model = model
                    self._names = dict(model.names)
                    self._mode = mode
                    self._ready = True
                    dev = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "CPU"
                    self._status = f"Ready | {option} | {dev}"
            except Exception as e:  # noqa: BLE001
                with self._lock:
                    self._ready = False
                    self._status = f"Model load failed: {e}"

        threading.Thread(target=job, daemon=True).start()

    def play(self):
        with self._lock:
            if self._finished:
                self._seek_to = 0
                self._finished = False
            self._paused = False
            self._status = "Playing"

    def pause(self):
        with self._lock:
            self._paused = True
            self._status = "Paused"

    def stop(self):
        with self._lock:
            self._seek_to = 0
            self._paused = True
            self._finished = False
            self._status = "Stopped"

    def step(self, delta: int):
        with self._lock:
            base = self._seek_to if self._seek_to is not None else self._frame_idx
            self._advance = True
            self._seek_to = max(0, base + delta)

    def seek(self, frame_idx: int):
        with self._lock:
            self._seek_to = int(frame_idx)

    def total_frames(self) -> int:
        with self._lock:
            return self._total

    def snapshot(self):
        """Return a copy of the current display state (called by UI thread)."""
        with self._lock:
            return {
                "frame": self._latest,
                "idx": self._frame_idx,
                "total": self._total,
                "fps": self._fps_proc,
                "summary": self._summary,
                "paused": self._paused,
                "finished": self._finished,
                "ready": self._ready,
                "status": self._status,
            }

    # -- worker -------------------------------------------------------------
    def start_worker(self):
        if self._worker and self._worker.is_alive():
            return
        self._stop.clear()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()

    def shutdown(self):
        self._stop.set()

    def _infer(self, frame: np.ndarray):
        with self._lock:
            model = self._model
            conf = self._conf

        if model is None:
            return frame, ""

        # Inference with GPU acceleration
        kwargs = {"conf": conf, "verbose": False, "device": self.device}
        results = model(frame, **kwargs)
        annotated = results[0].plot()
        summary = self._summarize(results)
        return annotated, summary

    @staticmethod
    def _summarize(results) -> str:
        names = results[0].names
        counts = {}
        for box in results[0].boxes:
            label = names.get(int(box.cls[0]), str(int(box.cls[0])))
            counts[label] = counts.get(label, 0) + 1
        if not counts:
            return "No vehicles detected"
        parts = [f"{k} x{v}" for k, v in
                 sorted(counts.items(), key=lambda kv: -kv[1])]
        total = sum(counts.values())
        return f"{total} object(s): " + ", ".join(parts)

    def _run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            with self._lock:
                self._status = f"ERROR: cannot open video: {self.video_path}"
            return

        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_interval = 1.0 / fps

        with self._lock:
            self._total = total

        while not self._stop.is_set():
            # Wait until the model is available before doing any inference.
            if not self.is_ready():
                time.sleep(0.05)
                continue

            with self._lock:
                seek_to = self._seek_to
                self._seek_to = None
                advance = self._advance
                self._advance = False
                paused = self._paused

            one_shot = seek_to is not None or advance
            if paused and not one_shot:
                time.sleep(0.03)
                continue

            if seek_to is not None:
                cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, min(seek_to, total - 1)))

            ret, frame = cap.read()
            if not ret or frame is None:
                with self._lock:
                    self._finished = True
                    self._paused = True
                    self._status = "End of video"
                break

            t0 = time.time()
            annotated, summary = self._infer(frame)
            dt = max(1e-6, time.time() - t0)
            idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))

            with self._lock:
                self._latest = annotated
                self._summary = summary
                self._frame_idx = idx
                self._fps_proc = 1.0 / dt

            # Throttle to roughly real-time while continuously playing.
            if not one_shot:
                elapsed = time.time() - t0
                if elapsed < frame_interval:
                    time.sleep(frame_interval - elapsed)

        cap.release()


# ----------------------------------------------------------------------------
# Tkinter UI
# ----------------------------------------------------------------------------
class TrafficViewer:
    def __init__(self, video_path: str):
        self.video_path = video_path
        self.engine = DetectionEngine(video_path, DEVICE)

        self.root = tk.Tk()
        self.root.title("Traffic Management - Vehicle Detection (GPU)")
        self.root.configure(bg=C_BG)

        self.model_var = tk.StringVar(value=MODEL_OPTIONS[0])
        self.conf_var = tk.DoubleVar(value=0.35)
        self._photo = None
        self._scrubbing = False

        self._build_ui()

        # Load the ready-to-use local model and start the worker.
        self.engine.set_model(MODEL_OPTIONS[0])
        self.engine.start_worker()
        self._poll()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=(10, 4))

        ttk.Label(top, text="Model:", background=C_BG, foreground=C_TEXT).pack(side="left")
        combo = ttk.Combobox(top, textvariable=self.model_var,
                             values=MODEL_OPTIONS, state="readonly", width=26)
        combo.pack(side="left", padx=(6, 18))
        combo.bind("<<ComboboxSelected>>", self._on_model_change)

        ttk.Label(top, text="Confidence:", background=C_BG, foreground=C_TEXT).pack(side="left")
        conf = ttk.Scale(top, from_=0.05, to=0.9, variable=self.conf_var, length=160)
        conf.pack(side="left", padx=(6, 4))
        self.conf_label = ttk.Label(top, text="0.35", background=C_BG, foreground=C_ACCENT, width=5)
        self.conf_label.pack(side="left")
        conf.bind("<B1-Motion>", self._on_conf)
        conf.bind("<ButtonRelease-1>", self._on_conf)

        # Info row - display trained model classes
        info_row = ttk.Frame(self.root)
        info_row.pack(fill="x", padx=10, pady=2)
        ttk.Label(info_row, text="Trained: Bike, Bus, Car, Ebike, Jeep, Motor, Tricycle, Truck",
                  background=C_BG, foreground=C_ACCENT, font=("Segoe UI", 9)).pack(side="left")

        # Canvas
        canvas_wrap = ttk.Frame(self.root)
        canvas_wrap.pack(fill="both", expand=True, padx=10, pady=8)
        self.canvas = tk.Canvas(canvas_wrap, bg="#000000", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)

        # Seek slider
        slider_frame = ttk.Frame(self.root)
        slider_frame.pack(fill="x", padx=10)
        self.slider = ttk.Scale(slider_frame, from_=0, to=1, orient="horizontal")
        self.slider.pack(fill="x")
        self.slider.bind("<Button-1>", lambda e: setattr(self, "_scrubbing", True))
        self.slider.bind("<B1-Motion>", self._seek_slider)
        self.slider.bind("<ButtonRelease-1>", self._on_slider_release)

        # Controls
        ctl = ttk.Frame(self.root)
        ctl.pack(fill="x", padx=10, pady=(2, 10))

        self.btn_stop = ttk.Button(ctl, text="⏹ Stop", command=self._stop)
        self.btn_stop.pack(side="left", padx=3)
        self.btn_play = ttk.Button(ctl, text="▶ Play", command=self._toggle_play)
        self.btn_play.pack(side="left", padx=3)
        self.btn_prev = ttk.Button(ctl, text="◀ Frame", command=lambda: self._step(-1))
        self.btn_prev.pack(side="left", padx=3)
        self.btn_next = ttk.Button(ctl, text="Frame ▶", command=lambda: self._step(1))
        self.btn_next.pack(side="left", padx=3)

        # Status / info labels
        info = ttk.Frame(self.root)
        info.pack(fill="x", padx=10, pady=(0, 10))
        self.status_lbl = tk.Label(info, text=self.engine.status(), anchor="w",
                                   bg=C_BG, fg=C_ACCENT, font=("Segoe UI", 10))
        self.status_lbl.pack(fill="x")
        self.dets_lbl = tk.Label(info, text="Waiting for model...", anchor="w",
                                 bg=C_BG, fg=C_TEXT, font=("Segoe UI", 10))
        self.dets_lbl.pack(fill="x")

    # ----------------------------------------------------------- helpers
    def _on_model_change(self, _evt=None):
        self._load_selected_model()

    def _load_selected_model(self):
        option = self.model_var.get()
        self.engine.set_model(option)

    def _on_conf(self, _evt=None):
        v = round(self.conf_var.get(), 2)
        self.conf_label.configure(text=f"{v:.2f}")
        self.engine.set_confidence(v)

    def _toggle_play(self):
        snap = self.engine.snapshot()
        if snap["paused"] and not snap["finished"]:
            self.engine.play()
        else:
            self.engine.pause()
        self._sync_play_button()

    def _stop(self):
        self.engine.stop()
        self._sync_play_button()

    def _step(self, delta):
        self.engine.pause()
        self.engine.step(delta)
        self._sync_play_button()

    def _seek_slider(self, value):
        self.engine.seek(int(float(value)))

    def _on_slider_release(self, _evt=None):
        self._scrubbing = False

    def _sync_play_button(self):
        snap = self.engine.snapshot()
        self.btn_play.configure(text="▶ Play" if snap["paused"] else "⏸ Pause")

    # ----------------------------------------------------------- poll loop
    def _poll(self):
        snap = self.engine.snapshot()

        if snap["frame"] is not None:
            self._show_frame(snap["frame"])

        total = max(1, snap["total"])
        pos = min(snap["idx"], total - 1)
        if not self._scrubbing:
            try:
                self.slider.set(pos)
            except tk.TclError:
                pass

        self.status_lbl.configure(text=f"{snap['status']}   |   Frame {pos} / {total}")
        if snap["ready"]:
            extra = f"   |   {snap['fps']:.1f} fps (GPU)" if snap["fps"] else ""
            self.dets_lbl.configure(text=f"{snap['summary']}{extra}")
        else:
            self.dets_lbl.configure(text="Loading model...")

        self._sync_play_button()
        self.root.after(33, self._poll)

    def _show_frame(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        max_w, max_h = 1280, 720
        scale = min(max_w / w, max_h / h, 1.0)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((nw, nh), Image.BILINEAR)
        self._photo = ImageTk.PhotoImage(img)
        self.canvas.delete("all")
        self.canvas.create_image(self.canvas.winfo_width() // 2 or 640,
                                 self.canvas.winfo_height() // 2 or 360,
                                 image=self._photo, anchor="center")
        self.canvas.configure(width=nw, height=nh)

    # -------------------------------------------------------------- exit
    def run(self):
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.mainloop()

    def _on_close(self):
        self.engine.shutdown()
        self.root.destroy()


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    if not os.path.exists(VIDEO_PATH):
        print(f"Video not found: {VIDEO_PATH}")
        sys.exit(1)
    print(f"Device: {DEVICE}")
    print(f"Video : {VIDEO_PATH}")
    TrafficViewer(VIDEO_PATH).run()
