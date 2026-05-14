# Video Surveillance: Detection, Tracking & Event Recognition

A production-ready computer vision pipeline for security camera footage — detects people, tracks them across frames with persistent IDs, and fires timestamped events when persons enter restricted zones or loiter.

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run on a video
python run.py --video input.mp4 --zones configs/zones.json --output results/

# 3. With Docker
docker build -t surveillance .
docker run -v $(pwd)/data:/data surveillance \
    --video /data/input.mp4 --zones /data/zones.json --output /data/results/
```

---

## Pipeline Architecture

```
┌─────────────┐
│  Video File │
└──────┬──────┘
       │ frame-by-frame (with optional sampling)
       ▼
┌─────────────────┐
│  PersonDetector  │  YOLOv8n/s/m — detects persons, returns bboxes + confidence
└──────┬──────────┘
       │ List[Detection]
       ▼
┌─────────────────┐
│  PersonTracker   │  ByteTrack — assigns persistent track IDs, handles re-ID
└──────┬──────────┘
       │ List[Track]  (bbox, track_id, center_history)
       ▼
┌──────────────────────┐
│  ZoneEventDetector   │  Point-in-polygon checks, loitering timing, deduplication
└──────┬───────────────┘
       │ List[Event]
       ▼
┌──────────────────────────────┐
│  FrameAnnotator + VideoWriter │  Draws zones, bboxes, banners → .mp4
└──────┬───────────────────────┘
       │
       ▼
┌──────────────────┐
│  Event Log       │  events.json + events.csv
└──────────────────┘
```

Each component is a standalone module with no circular dependencies — swap out any layer independently (e.g. replace YOLOv8 with RT-DETR, or ByteTrack with StrongSORT).

---

## Model Choices

### Detection — YOLOv8 (ultralytics)

| Model | mAP50-95 | Speed (T4) | Use case |
|-------|----------|------------|----------|
| yolov8n | 37.3 | ~80 FPS | Default — fast, good accuracy |
| yolov8s | 44.9 | ~60 FPS | Better accuracy, still real-time |
| yolov8m | 50.2 | ~35 FPS | High accuracy, GPU recommended |

**Why YOLOv8 over alternatives:**
- **vs Faster R-CNN**: two-stage detector is 3–5× slower with marginal gains on surveillance resolution
- **vs YOLOv5**: YOLOv8 is the successor; better COCO mAP, cleaner API, active maintenance
- **vs RT-DETR**: transformer-based, heavier, better for edge cases but requires stronger GPU
- **vs SSD/MobileNet**: insufficient accuracy for person detection in varied conditions

Only the `person` class (COCO class 0) is requested from the model, reducing NMS overhead.

### Tracking — ByteTrack (via supervision)

**Why ByteTrack over alternatives:**
- **vs DeepSORT**: DeepSORT requires a separate ReID appearance model (extra latency + complexity). ByteTrack handles re-ID through motion only and achieves comparable MOTA
- **vs SORT**: ByteTrack's key innovation is using *low-confidence* detections in a second association pass, dramatically reducing ID switches under occlusion
- **vs StrongSORT**: better ReID but 2× heavier; ByteTrack is sufficient for fixed-camera surveillance

**Graceful fallback**: if `supervision` isn't installed, the pipeline falls back to a simple IoU-based tracker — less accurate but functional.

---

## Zone Configuration

Edit `configs/zones.json`:

```json
{
  "zones": [
    {
      "id": "zone_entrance",
      "name": "Restricted Entrance",
      "polygon": [[50, 300], [250, 300], [250, 480], [50, 480]],
      "color": [0, 0, 255],
      "restricted": true
    }
  ],
  "settings": {
    "loitering_threshold_seconds": 5.0,
    "loitering_motion_threshold_px": 20.0,
    "confidence_threshold": 0.4,
    "dedup_cooldown_seconds": 3.0
  }
}
```

- **polygon**: list of `[x, y]` pixel coordinates (any convex or concave polygon)
- **loitering_threshold_seconds**: how long a person must be in a zone *and stationary* before loitering fires
- **loitering_motion_threshold_px**: max cumulative pixel displacement over the check window to be considered stationary
- **dedup_cooldown_seconds**: after a person leaves a zone, this is how long before re-entry fires a new intrusion

### Getting polygon coordinates

Open the video in any viewer with pixel coordinates (VLC, CVAT, or a quick OpenCV snippet):
```python
import cv2
img = cv2.imread("frame.jpg")
cv2.imshow("zone", img)
cv2.setMouseCallback("zone", lambda e, x, y, *_: print(f"[{x}, {y}]") if e == 1 else None)
cv2.waitKey(0)
```

---

## Event Detection Logic

### Zone Intrusion

1. Per frame, each active track's **foot point** (bottom-center of bbox) is tested against every zone polygon using **ray casting** (robust to concave polygons)
2. On first entry (track_id, zone_id pair not seen before), an `INTRUSION` event fires
3. Event is deduplicated — one event per entry, not per frame
4. If the person leaves for ≥ `dedup_cooldown_seconds`, the next entry fires a fresh event

### Loitering

1. Track's entry frame into the zone is recorded
2. Once `loitering_threshold_seconds` have elapsed, the track's **displacement over the last N frames** is computed as the sum of per-frame Euclidean distances between center positions
3. If displacement ≤ `loitering_motion_threshold_px`, a `LOITERING` event fires (once per zone entry)
4. A moving person who re-enters and stops will trigger loitering again after the full threshold

**Why foot point instead of center?** The foot point is more stable across scale changes and is the actual ground contact location — more meaningful for zone boundary crossing (e.g. a person leaning through a doorway shouldn't trigger intrusion).

---

## Event Log Format

### JSON (`events.json`)
```json
{
  "video": "footage.mp4",
  "total_events": 3,
  "events": [
    {
      "event_id": "EVT_00001",
      "event_type": "zone_intrusion",
      "zone_id": "zone_entrance",
      "zone_name": "Restricted Entrance",
      "track_id": 4,
      "frame_number": 142,
      "timestamp_seconds": 4.733,
      "bbox": {"x1": 120.0, "y1": 85.0, "x2": 210.0, "y2": 310.0},
      "confidence": 0.871,
      "duration_seconds": null
    }
  ]
}
```

### CSV (`events.csv`)
Standard flat format with columns: `event_id, event_type, zone_id, zone_name, track_id, frame_number, timestamp_seconds, x1, y1, x2, y2, confidence, duration_seconds`

---

## CLI Reference

```
python run.py --video VIDEO [VIDEO ...] --zones ZONES [options]

Required:
  --video    Path(s) to input video(s)
  --zones    Path to zones JSON config

Detection:
  --model    yolov8n/s/m/l/x.pt  (default: yolov8n.pt)
  --conf     Detection confidence threshold  (default: 0.4)
  --iou      NMS IoU threshold  (default: 0.45)
  --device   cpu | cuda | mps  (auto-detected if not set)

Tracking:
  --track-threshold   ByteTrack activation threshold  (default: 0.25)
  --track-buffer      Frames to keep lost tracks  (default: 30)

Event detection:
  --loitering-threshold    Seconds to trigger loitering  (default: 5.0)
  --loitering-motion-px    Max displacement px  (default: 20.0)

Performance:
  --sample-rate   Process every Nth frame  (default: 1)
  --max-frames    Stop after N frames (testing)

Output:
  --output        Output directory  (default: results/)
  --no-video      Skip output video (events-only mode)
  --save-frames   Also save individual annotated JPEGs
  --verbose       Debug logging
```

---

## Recommended Dataset Setup

```
videos/
  mot17_01.mp4          # from MOT17 — clean, good for tracking eval
  mot17_02.mp4
  ucf_crime_01.mp4      # from UCF-Crime — real-world messiness
  ucf_crime_02.mp4
configs/
  zones_mot17.json      # provided
  zones.json            # provided
```

Download MOT17 sequences from [motchallenge.net/data/MOT17](https://motchallenge.net/data/MOT17) and convert to video:
```bash
ffmpeg -r 25 -i MOT17-02-FRCNN/img1/%06d.jpg -c:v libx264 mot17_02.mp4
```

---

## Performance Notes

| Hardware | Model | Resolution | FPS |
|----------|-------|------------|-----|
| RTX 3080 | yolov8n | 1080p | ~65 |
| RTX 3080 | yolov8s | 1080p | ~45 |
| M2 MacBook (MPS) | yolov8n | 720p | ~28 |
| CPU (i7) | yolov8n | 480p | ~12 |

**Memory management:**
- Track center history is capped at 300 frames (~10s at 30fps) to prevent unbounded growth on long videos
- Frame batching is supported (`detect_batch`) for GPU throughput optimization
- `--sample-rate 2` halves processing load with minimal accuracy loss for slow-moving scenes

---

## Known Limitations & What I'd Improve

| Limitation | Impact | Fix with more time |
|-----------|--------|-------------------|
| No ReID embeddings | ID switches when person fully occluded | Add OSNet/FastReID appearance model |
| Fixed camera assumed | Zone coords hardcoded in pixels | Homography mapping for PTZ cameras |
| Single-process | No parallelism across cameras | Multi-process or async pipeline |
| Loitering needs stationary check | Moving-but-slow persons may be missed | Velocity-based threshold instead of total displacement |
| No alert deduplication across videos | Same event may appear in batch runs | Global event dedup by appearance embedding |
| Low-res/heavily compressed video | Detection accuracy drops | ESRGAN super-resolution preprocessing |
| No calibration for zone scale | Loitering threshold is time-based, not area-based | Camera calibration for real-world coordinates |

---

## Running Tests

```bash
pytest tests/ -v
# 24 tests covering: zone math, IoU, track state, event firing logic, config loading
```

---

## Project Structure

```
video_surveillance/
├── run.py                    # CLI entry point
├── requirements.txt
├── Dockerfile
├── configs/
│   ├── zones.json            # Default zone config
│   └── zones_mot17.json      # MOT17-sized zones
├── src/
│   ├── __init__.py
│   ├── detector.py           # YOLOv8 person detector
│   ├── tracker.py            # ByteTrack multi-object tracker
│   ├── zones.py              # Zone definitions + event detection
│   ├── annotator.py          # Frame annotation + video writing
│   └── pipeline.py           # Orchestrator
└── tests/
    └── test_pipeline.py      # 24 unit tests
```
