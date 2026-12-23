"""Detect and track vehicles in a video, and count them.

The detection and counting are the original app.py's, unchanged: YOLOv8l finds cars, buses and trucks
(COCO classes 2, 5 and 7), DeepSORT (max_age=30) follows them from frame to frame, and each confirmed
track ID is counted once, under the class it was first confirmed with.

What's new is that the result is kept: every frame's tracks and running totals go into a JSON file, so
the overlay (overlay.py) can be drawn, and redrawn, without detecting again.
"""

import json
import subprocess
import time

import cv2
from deep_sort_realtime.deepsort_tracker import DeepSort
from ultralytics import YOLO

VEHICLE_CLASSES = {2: "car", 5: "bus", 7: "truck"}


def probe_fps(video_path, fallback):
    """The video's frame rate from ffprobe. OpenCV can misread rates like 30000/1001 as 30000, so without
    ffprobe an unlikely rate is measured from when the frames are shown."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate", "-of", "csv=p=0", video_path],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        num, den = out.split("/")
        fps = float(num) / float(den)
        if 1 <= fps <= 240:
            return fps
    except (OSError, ValueError, subprocess.CalledProcessError):
        pass
    if 1 <= fallback <= 240:
        return fallback
    cap, times = cv2.VideoCapture(video_path), []
    while len(times) < 600 and cap.grab():
        times.append(cap.get(cv2.CAP_PROP_POS_MSEC))
    cap.release()
    return (len(times) - 1) * 1000 / (times[-1] - times[0]) if len(times) > 1 and times[-1] > times[0] else 30.0


def track_video(video_path, tracks_path, model_name="yolov8l.pt", max_frames=None, log_every=50):
    model = YOLO(model_name)
    tracker = DeepSort(max_age=30)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video file: {video_path}")
    fps = probe_fps(video_path, cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    tracked_vehicles = set()
    vehicle_count = {"car": 0, "bus": 0, "truck": 0}
    frames = []
    started = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames is not None and len(frames) >= max_frames:
            break

        results = model(frame, verbose=False)
        detections = []
        for result in results:
            for box in result.boxes:
                cls_id = int(box.cls)
                if cls_id in VEHICLE_CLASSES:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    confidence = float(box.conf[0])
                    detections.append(([x1, y1, x2 - x1, y2 - y1], confidence, VEHICLE_CLASSES[cls_id]))

        tracked_objects = tracker.update_tracks(detections, frame=frame)

        shown = []
        for track in tracked_objects:
            if not track.is_confirmed():
                continue
            track_id = track.track_id
            x1, y1, x2, y2 = map(int, track.to_tlbr())
            vehicle_type = track.det_class
            if track_id not in tracked_vehicles:
                tracked_vehicles.add(track_id)
                vehicle_count[vehicle_type] += 1
            shown.append({"id": str(track_id), "cls": vehicle_type, "box": [x1, y1, x2, y2],
                          # False while the tracker is only predicting where a hidden vehicle would be.
                          "seen": track.time_since_update == 0})

        frames.append({"tracks": shown, "counts": dict(vehicle_count)})
        if log_every and len(frames) % log_every == 0:
            rate = len(frames) / (time.time() - started)
            print(f"frame {len(frames)}  {rate:.2f} frames/s  counts {vehicle_count}", flush=True)

    cap.release()
    data = {
        "source": video_path,
        "fps": fps,
        "width": width,
        "height": height,
        "model": model_name,
        "tracker": "DeepSORT max_age=30",
        "counting": "each confirmed track ID once",
        "frames": frames,
    }
    with open(tracks_path, "w") as f:
        json.dump(data, f)
    return data
