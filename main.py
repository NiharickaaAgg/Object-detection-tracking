import cv2
import numpy as np
from ultralytics import YOLO
from sort_tracker import Sort

# ─── CONFIG ────────────────────────────────────────────────
SOURCE = 0           # 0 = webcam | "video.mp4" = video file
CONFIDENCE = 0.4     # Detection confidence threshold
TARGET_CLASSES = None  # None = all classes
# ───────────────────────────────────────────────────────────

COLORS = np.random.randint(50, 255, size=(200, 3), dtype=np.uint8)

def get_color(track_id):
    return tuple(int(c) for c in COLORS[int(track_id) % 200])

def draw_box(frame, x1, y1, x2, y2, track_id, label):
    color = get_color(track_id)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = f"ID:{int(track_id)} {label}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, tag, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

def main():
    model = YOLO("yolov8n.pt")
    class_names = model.names

    tracker = Sort(max_age=10, min_hits=2, iou_threshold=0.3)
    cap = cv2.VideoCapture(SOURCE)

    if not cap.isOpened():
        print("Cannot open video source.")
        return

    print("Running — press Q to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Stream ended.")
            break

        results = model(frame, verbose=False)[0]
        detections = []
        det_labels = {}

        for box in results.boxes:
            cls_id = int(box.cls[0])
            if TARGET_CLASSES and cls_id not in TARGET_CLASSES:
                continue
            conf = float(box.conf[0])
            if conf < CONFIDENCE:
                continue
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            detections.append([x1, y1, x2, y2, conf])
            det_labels[(x1, y1, x2, y2)] = f"{class_names[cls_id]} {conf:.2f}"

        dets_np = np.array(detections) if detections else np.empty((0, 5))
        tracked = tracker.update(dets_np)

        for trk in tracked:
            x1, y1, x2, y2, track_id = map(int, trk)
            label = "object"
            best_iou = 0
            for (dx1, dy1, dx2, dy2), lbl in det_labels.items():
                inter_x1, inter_y1 = max(x1,dx1), max(y1,dy1)
                inter_x2, inter_y2 = min(x2,dx2), min(y2,dy2)
                inter = max(0, inter_x2-inter_x1) * max(0, inter_y2-inter_y1)
                area1 = (x2-x1)*(y2-y1)
                area2 = (dx2-dx1)*(dy2-dy1)
                u = area1 + area2 - inter
                score = inter/u if u > 0 else 0
                if score > best_iou:
                    best_iou = score
                    label = lbl
            draw_box(frame, x1, y1, x2, y2, track_id, label)

        cv2.putText(frame, f"Objects: {len(tracked)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("Object Detection & Tracking", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()