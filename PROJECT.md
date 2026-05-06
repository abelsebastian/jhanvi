# ObjectVision — Real-Time Object Detection System

> A browser-based real-time object detection platform powered by YOLOv8, Flask, and WebRTC-style webcam streaming.

---

## What It Does

ObjectVision lets you point any webcam at the world and see AI-powered object detection running live in your browser. No app install, no desktop software — just open a URL, click Start, and the system identifies objects in real time with bounding boxes, labels, voice announcements, and a live detection log.

---

## How It Works

```
Browser Webcam
     │
     │  JPEG frame (every 50ms)
     ▼
Flask Server (AWS EC2 t3.large)
     │
     │  YOLOv8n inference (416×416)
     ▼
Annotated frame (base64 JPEG)
     │
     ▼
Browser displays result + updates log
```

The browser captures webcam frames using the `getUserMedia` API, encodes them as JPEG, and POSTs them to the Flask backend. The server runs YOLOv8 inference and returns the annotated image along with detected object names. The browser renders the result and updates the UI in real time.

---

## Features

- Live split-view: raw webcam feed alongside AI-annotated output
- Detects 80 object classes from the COCO dataset
- Real-time detection log with timestamps and object tags
- Top Objects leaderboard — ranked by detection frequency
- Live stats: FPS counter, total detections, current object count, log entries
- Voice announcements using browser Speech Synthesis API
- 3-second debounce on voice to avoid repetition
- Runs 24/7 on AWS EC2 via systemd service
- HTTPS via self-signed SSL (required for camera access)

---

## Tech Stack

| Layer | Technology |
|---|---|
| AI Model | YOLOv8n (Ultralytics) — COCO 80 classes |
| Backend | Python 3.10, Flask, Flask-CORS |
| Image Processing | OpenCV (headless), NumPy |
| Frontend | Vanilla HTML/CSS/JS, Inter font |
| Hosting | AWS EC2 t3.large, Ubuntu 22.04 |
| Process Manager | systemd (auto-restart, 24/7) |
| SSL | pyOpenSSL self-signed (adhoc) |

---

## Detected Object Classes (80 COCO)

**People & Animals**
person, bird, cat, dog, horse, sheep, cow, elephant, bear, zebra, giraffe

**Vehicles**
bicycle, car, motorcycle, airplane, bus, train, truck, boat

**Outdoor**
traffic light, fire hydrant, stop sign, parking meter, bench

**Sports & Recreation**
frisbee, skis, snowboard, sports ball, kite, baseball bat, baseball glove, skateboard, surfboard, tennis racket

**Kitchen & Food**
bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli, carrot, hot dog, pizza, donut, cake

**Furniture & Indoor**
chair, couch, potted plant, bed, dining table, toilet, TV, laptop, mouse, remote, keyboard, cell phone, microwave, oven, toaster, sink, refrigerator, book, clock, vase, scissors, teddy bear, hair drier, toothbrush

**Accessories**
backpack, umbrella, handbag, tie, suitcase

---

## Project Structure

```
object-detection/
├── app.py                  # Flask backend, YOLO inference, API routes
├── object_detection.py     # Standalone local webcam script (dev/testing)
├── templates/
│   └── index.html          # Full frontend UI
├── yolov8n.pt              # YOLOv8 nano model (fast, CPU-friendly)
├── yolov8x.pt              # YOLOv8 extra-large model (high accuracy)
└── venv/                   # Python virtual environment
```

---

## API Endpoints

| Method | Route | Description |
|---|---|---|
| GET | `/` | Serves the main UI |
| POST | `/process_frame` | Accepts JPEG frame, returns annotated image + detected objects |
| GET | `/log` | Returns last 200 detection entries as JSON |
| GET | `/stats` | Returns total detection count and top 5 most detected objects |

### POST `/process_frame`

Request: `multipart/form-data` with field `frame` (JPEG image)

Response:
```json
{
  "image": "<base64 encoded JPEG>",
  "objects": ["person", "chair", "laptop"],
  "count": 3
}
```

---

## Deployment (AWS EC2)

**Instance:** t3.large (2 vCPU, 8GB RAM), Ubuntu 22.04 LTS, 20GB gp3

**Setup:**
```bash
sudo apt install python3-pip python3-venv nginx libgl1 -y
python3 -m venv venv
source venv/bin/activate
pip install flask flask-cors ultralytics opencv-python-headless pyopenssl gunicorn
```

**Run as systemd service (24/7):**
```bash
sudo systemctl enable objdetect
sudo systemctl start objdetect
sudo systemctl status objdetect
```

**Access:** `https://<server-ip>:5000`
Accept the self-signed certificate warning in browser → camera access works.

---

## Performance

| Model | Inference Size | Approx FPS (t3.large CPU) |
|---|---|---|
| yolov8n | 416×416 | 5–8 FPS |
| yolov8s | 416×416 | 3–5 FPS |
| yolov8x | 416×416 | 1–2 FPS |

Currently using `yolov8n` for best real-time performance on CPU.

---

## Future Improvements

- **GPU instance** (g4dn.xlarge) — 10–30x faster inference, enables yolov8x at real-time FPS
- **Custom model training** — add domain-specific classes (PPE, retail products, faces, emotions)
- **Multi-camera support** — multiple webcam streams processed simultaneously
- **Alert system** — email/SMS notification when specific objects are detected
- **Recording** — save annotated video clips on detection events
- **Dashboard analytics** — historical charts, detection heatmaps, export to CSV
- **Authentication** — login page to restrict access
- **WebSocket streaming** — replace POST polling with WebSocket for lower latency
- **Mobile app** — React Native wrapper using the same backend API

---

## Known Limitations

- Self-signed SSL causes browser security warning (requires manual "Proceed" click)
- CPU inference limits FPS to 5–8 with yolov8n
- Detection log resets on server restart (no persistent storage)
- Single user optimized — multiple concurrent users will share inference queue
- Webcam access requires HTTPS (browser security requirement)

---

## Cost (AWS EC2 t3.large)

| Duration | Estimated Cost |
|---|---|
| Per hour | ~$0.083 |
| Per day | ~$2.00 |
| 5 days | ~$10.00 |
| Per month | ~$60.00 |

*Prices are approximate us-east-1 on-demand rates.*
