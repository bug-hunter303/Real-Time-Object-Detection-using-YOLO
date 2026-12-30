
import cv2
import torch
import time
import numpy as np

from ultralytics import YOLO
from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation

# ============================================================
# SETTINGS
# ============================================================

MODEL_NAME = "Intel/zoedepth-nyu-kitti"
YOLO_MODEL = "yolov8n.pt"

YOLO_CONFIDENCE = 0.10
YOLO_IMAGE_SIZE = 640

TRACKER_CONFIG = "bytetrack_blindassistant.yaml"

DEPTH_EVERY_N_FRAMES = 3
SMOOTHING_ALPHA = 0.25

smoothed_depths = {}

torch.backends.cudnn.benchmark = True

# ============================================================
# DEVICE
# ============================================================

device = "cuda" if torch.cuda.is_available() else "cpu"

print("=" * 55)
print("BLIND ASSISTANT - YOLO + BYTE TRACK + ZOEDEPTH")
print("=" * 55)

print("Device:", device)

if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

# ============================================================
# LOAD YOLO
# ============================================================

print("\nLoading YOLO model...")

yolo = YOLO(YOLO_MODEL)

print("YOLO loaded!")

# ============================================================
# LOAD ZOEDEPTH
# ============================================================

print("\nLoading ZoeDepth...")

processor = AutoImageProcessor.from_pretrained(MODEL_NAME)

depth_model = ZoeDepthForDepthEstimation.from_pretrained(
    MODEL_NAME
).to(device)

depth_model.eval()

print("ZoeDepth loaded!")

# ============================================================
# CAMERA
# ============================================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# ============================================================
# DEPTH ESTIMATION
# ============================================================

def estimate_depth(frame):

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    inputs = processor(
        images=rgb,
        return_tensors="pt"
    ).to(device)

    with torch.inference_mode():

        if device == "cuda":
            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                outputs = depth_model(**inputs)
        else:
            outputs = depth_model(**inputs)

    prediction = processor.post_process_depth_estimation(
        outputs,
        source_sizes=[(height, width)]
    )

    depth_map = prediction[0]["predicted_depth"]

    return depth_map.squeeze().float().cpu().numpy()

# ============================================================
# OBJECT DEPTH
# ============================================================

def get_object_depth(depth_map, box):

    x1, y1, x2, y2 = map(int, box)

    height, width = depth_map.shape

    x1 = max(0, min(x1, width - 1))
    x2 = max(0, min(x2, width))

    y1 = max(0, min(y1, height - 1))
    y2 = max(0, min(y2, height))

    if x2 <= x1 or y2 <= y1:
        return None

    # Use the central 60% of the object bounding box.
    box_width = x2 - x1
    box_height = y2 - y1

    cx1 = int(x1 + box_width * 0.20)
    cx2 = int(x2 - box_width * 0.20)

    cy1 = int(y1 + box_height * 0.20)
    cy2 = int(y2 - box_height * 0.20)

    roi = depth_map[cy1:cy2, cx1:cx2]

    if roi.size == 0:
        return None

    valid_values = roi[np.isfinite(roi)]

    if valid_values.size == 0:
        return None

    return float(np.median(valid_values))

# ============================================================
# DEPTH SMOOTHING
# ============================================================

def smooth_depth(object_key, current_depth):

    if object_key not in smoothed_depths:

        smoothed_depths[object_key] = current_depth

    else:

        previous = smoothed_depths[object_key]

        smoothed_depths[object_key] = (
            SMOOTHING_ALPHA * current_depth
            + (1 - SMOOTHING_ALPHA) * previous
        )

    return smoothed_depths[object_key]

# ============================================================
# MAIN LOOP
# ============================================================

frame_count = 0
previous_time = time.time()

depth_map = None

try:

    print("\nCamera started!")
    print("Custom ByteTrack enabled.")
    print("Press Q to exit.\n")

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        frame_count += 1

        # ----------------------------------------------------
        # YOLO DETECTION + TRACKING
        # ----------------------------------------------------

        results = yolo.track(
            frame,
            conf=YOLO_CONFIDENCE,
            persist=True,
            tracker=TRACKER_CONFIG,
            device=0 if device == "cuda" else "cpu",
            imgsz=YOLO_IMAGE_SIZE,
            half=(device == "cuda"),
            verbose=False
        )

        # ----------------------------------------------------
        # DEPTH UPDATE
        # ----------------------------------------------------

        if (
            depth_map is None
            or frame_count % DEPTH_EVERY_N_FRAMES == 0
        ):

            depth_map = estimate_depth(frame)

        display_frame = frame.copy()

        # ----------------------------------------------------
        # PROCESS DETECTIONS
        # ----------------------------------------------------

        if results and results[0].boxes is not None:

            boxes = results[0].boxes

            for index, box in enumerate(boxes):

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].cpu().numpy()
                )

                class_id = int(box.cls[0].item())

                object_name = yolo.names[class_id]

                confidence = float(box.conf[0].item())

                # Retrieve ByteTrack ID.
                if box.id is not None:

                    tracking_id = int(box.id[0].item())

                else:

                    tracking_id = None

                if tracking_id is not None:

                    object_key = (object_name, tracking_id)

                    distance = get_object_depth(
                        depth_map,
                        (x1, y1, x2, y2)
                    )

                    if distance is not None:

                        smoothed_distance = smooth_depth(
                            object_key,
                            distance
                        )

                        label = (
                            f"{object_name} "
                            f"ID:{tracking_id} "
                            f"{smoothed_distance:.2f}m"
                        )

                    else:

                        label = (
                            f"{object_name} "
                            f"ID:{tracking_id}"
                        )

                else:

                    label = (
                        f"{object_name} "
                        f"ID:--"
                    )

                # Draw bounding box.
                cv2.rectangle(
                    display_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    display_frame,
                    label,
                    (x1, max(25, y1 - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 0),
                    2
                )

        # ----------------------------------------------------
        # DEPTH MAP DISPLAY
        # ----------------------------------------------------

        normalized_depth = cv2.normalize(
            depth_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        ).astype(np.uint8)

        depth_colormap = cv2.applyColorMap(
            normalized_depth,
            cv2.COLORMAP_MAGMA
        )

        # ----------------------------------------------------
        # FPS
        # ----------------------------------------------------

        current_time = time.time()

        elapsed = current_time - previous_time

        fps = 1 / elapsed if elapsed > 0 else 0

        previous_time = current_time

        cv2.putText(
            display_frame,
            f"FPS: {fps:.1f}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 255),
            2
        )

        cv2.putText(
            display_frame,
            "YOLO 640 | Custom ByteTrack | ZoeDepth",
            (10, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            2
        )

        combined = np.hstack((
            display_frame,
            depth_colormap
        ))

        cv2.imshow(
            "Blind Assistant - Detection and Depth",
            combined
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nBlind Assistant test stopped.")