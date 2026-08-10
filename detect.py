from ultralytics import YOLO

model = YOLO("yolov8n.pt")

latest_counts = {}


def process_frame(frame):

    global latest_counts

    results = model.track(
        frame,
        persist=True,
        tracker="bytetrack.yaml",
        verbose=False
    )

    latest_counts = {}

    for box in results[0].boxes:

        class_id = int(box.cls[0])

        label = model.names[class_id]

        latest_counts[label] = latest_counts.get(label, 0) + 1

    return results[0].plot()