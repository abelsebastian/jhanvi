import cv2
import json
import time
import numpy as np
import base64
from collections import deque
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO

app = Flask(__name__)
CORS(app)

# yolov8s = best balance of speed vs accuracy on CPU
model = YOLO("yolov8n.pt")
model.overrides["verbose"] = False

detection_log = deque(maxlen=200)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/process_frame", methods=["POST"])
def process_frame():
    file = request.files.get("frame")
    if not file:
        return jsonify({"error": "no frame"}), 400

    npimg = np.frombuffer(file.read(), np.uint8)
    frame = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

    # Resize to 416 for faster inference
    frame = cv2.resize(frame, (416, 416))

    results = model(frame, conf=0.3, iou=0.45, imgsz=416, verbose=False)
    annotated = results[0].plot(line_width=2)

    _, buffer = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])

    names = results[0].names
    boxes = results[0].boxes
    detected = []
    if boxes is not None and len(boxes):
        detected = list({names[int(c)] for c in boxes.cls})
        entry = {
            "time": time.strftime("%H:%M:%S"),
            "objects": detected,
            "count": len(boxes)
        }
        detection_log.appendleft(entry)

    encoded = base64.b64encode(buffer.tobytes()).decode("utf-8")
    return jsonify({"image": encoded, "objects": detected, "count": len(boxes) if boxes is not None else 0})


@app.route("/log")
def get_log():
    return json.dumps(list(detection_log))


@app.route("/stats")
def get_stats():
    total = sum(e["count"] for e in detection_log)
    all_objects = {}
    for e in detection_log:
        for o in e["objects"]:
            all_objects[o] = all_objects.get(o, 0) + 1
    top = sorted(all_objects.items(), key=lambda x: x[1], reverse=True)[:5]
    return jsonify({"total_detections": total, "top_objects": top})


if __name__ == "__main__":
    app.run(debug=False, threaded=True, host="0.0.0.0", port=5000, ssl_context="adhoc")
