from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from ultralytics import YOLO
import cv2
import threading
import queue
import time

app = FastAPI()

# -------------------------------
# 🚀 Load YOLO model
# -------------------------------
MODEL_PATH = "best.pt"
model = YOLO(MODEL_PATH)
model.fuse()  # Fuse layers for faster inference
try:
    model.to("cuda").half()  # GPU if available
    print("✅ Using GPU (half precision)")
except Exception:
    model.to("cpu")
    print("⚙️ Running on CPU (fused)")

# -------------------------------
# 🎥 Camera setup
# -------------------------------
camera_index = 0
cap = cv2.VideoCapture(camera_index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 15)

if not cap.isOpened():
    raise RuntimeError(f"❌ Failed to open camera at index {camera_index}")
print(f"✅ Camera index {camera_index} opened successfully")

# -------------------------------
# 🧵 Thread-safe buffers
# -------------------------------
frame_queue = queue.Queue(maxsize=1)
output_frame = None
lock = threading.Lock()

# -------------------------------
# 📸 Capture Thread
# -------------------------------
def capture_frames():
    while True:
        ret, frame = cap.read()
        if not ret:
            continue

        # Keep only latest frame
        if not frame_queue.full():
            frame_queue.put(frame)
        else:
            try:
                frame_queue.get_nowait()
                frame_queue.put(frame)
            except queue.Empty:
                pass

# -------------------------------
# 🧠 YOLO Inference Thread
# -------------------------------
def yolo_inference():
    global output_frame
    frame_count = 0

    while True:
        frame = frame_queue.get()
        frame_count += 1

        # Skip frames to keep real-time pace
        if frame_count % 3 != 0:
            continue

        resized = cv2.resize(frame, (320, 240))
        results = model(resized, verbose=False)
        annotated = results[0].plot()

        with lock:
            output_frame = annotated

# -------------------------------
# 🌐 Stream generator
# -------------------------------
def generate_frames():
    global output_frame
    while True:
        with lock:
            if output_frame is None:
                continue
            frame_copy = output_frame.copy()

        ret, buffer = cv2.imencode(".jpg", frame_copy)
        if not ret:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            buffer.tobytes() +
            b"\r\n"
        )
        time.sleep(0.03)  # small sleep to control bandwidth

# -------------------------------
# 🚀 Start threads
# -------------------------------
capture_thread = threading.Thread(target=capture_frames, daemon=True)
inference_thread = threading.Thread(target=yolo_inference, daemon=True)
capture_thread.start()
inference_thread.start()

# -------------------------------
# 🌍 FastAPI Routes
# -------------------------------
@app.get("/stream")
def stream():
    return StreamingResponse(
        generate_frames(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

@app.get("/")
def root():
    return {"status": "ok", "stream": "/stream"}

# -------------------------------
# 🧹 Cleanup
# -------------------------------
import atexit
@atexit.register
def cleanup():
    print("🧹 Releasing camera...")
    cap.release()

