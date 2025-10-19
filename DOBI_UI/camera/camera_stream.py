from fastapi import FastAPI
from fastapi.responses import StreamingResponse
import cv2
import threading
import time
from ultralytics import YOLO

app = FastAPI()

# Load your trained YOLO model
model = YOLO("best.pt")  # your custom model
print("✅ Custom YOLO model loaded successfully")

# Set up camera
camera_index = 0
cap = cv2.VideoCapture(camera_index)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 320)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 240)
cap.set(cv2.CAP_PROP_FPS, 10)

if not cap.isOpened():
    raise RuntimeError(f"❌ Failed to open camera at index {camera_index}")
print(f"✅ Camera index {camera_index} opened successfully")

latest_frame = None
lock = threading.Lock()

# Frame capture thread (non-blocking)
def capture_frames():
    global latest_frame
    while True:
        success, frame = cap.read()
        if not success:
            continue
        with lock:
            latest_frame = frame
        time.sleep(0.03)  # small delay to reduce CPU load

thread = threading.Thread(target=capture_frames, daemon=True)
thread.start()

# Generator to stream frames
def generate_frames():
    frame_count = 0
    while True:
        with lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()

        frame_count += 1
        if frame_count % 4 != 0:
            continue  # skip frames for performance

        # Run YOLO inference
        results = model(frame, stream=False, verbose=False)

        # Convert label names if needed
        names = results[0].names
        boxes = results[0].boxes
        for box in boxes:
            cls_id = int(box.cls)
            name = names[cls_id].lower()
            if name == "api":
                name = "FIRE"
            elif name == "asap":
                name = "SMOKE"
            else:
                name = name.upper()

            # Replace label in results plot
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            label = f"{name} {conf:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

        # Encode to JPEG
        ret, buffer = cv2.imencode(".jpg", frame)
        if not ret:
            continue

        # Stream MJPEG
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")

        time.sleep(0.05)  # adjust for bandwidth/performance

@app.get("/stream")
def stream():
    return StreamingResponse(generate_frames(),
                             media_type="multipart/x-mixed-replace; boundary=frame")

@app.get("/")
def root():
    return {"status": "ok", "stream": "/stream"}

