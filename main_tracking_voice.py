
import cv2
import torch
import time
import numpy as np

from collections import deque
from concurrent.futures import ThreadPoolExecutor

from ultralytics import YOLO
from transformers import AutoImageProcessor, ZoeDepthForDepthEstimation

from modules.voice import VoiceAssistant


# ============================================================
# SETTINGS
# ============================================================

YOLO_MODEL = "yolov8n.pt"
TRACKER_PATH = "bytetrack_blindassistant.yaml"
DEPTH_MODEL = "Intel/zoedepth-nyu-kitti"

CONFIDENCE = 0.10
IMAGE_SIZE = 640

MAX_MISSING_FRAMES = 12

# Person-only false-positive filter
MIN_PERSON_HEIGHT = 70
MIN_PERSON_HEIGHT_WIDTH_RATIO = 1.0

# Depth settings
DEPTH_EVERY_N_FRAMES = 3
DEPTH_SMOOTHING_ALPHA = 0.25

# Ignore depth measurements that are too old
MAX_DEPTH_AGE = 1.5

# ============================================================
# DEVICE
# ============================================================

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

if DEVICE == "cuda":
    torch.backends.cudnn.benchmark = True


# ============================================================
# COLORS (BGR FORMAT)
# ============================================================

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
CYAN = (255, 220, 50)

CLASS_COLORS = {
    "person": (255, 180, 50),
    "cell phone": (255, 220, 50),
    "cup": (80, 220, 255),
    "book": (200, 100, 255),
}


# ============================================================
# POSITION
# ============================================================

def get_position(center_x, frame_width):

    third = frame_width / 3

    if center_x < third:
        return "LEFT"

    elif center_x < third * 2:
        return "MIDDLE"

    return "RIGHT"


def get_voice_position(position):

    position_map = {
        "LEFT": "left",
        "MIDDLE": "center",
        "RIGHT": "right"
    }

    return position_map[position]


# ============================================================
# LABEL DRAWING
# ============================================================

def draw_label(frame, x, y, text, color):

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.48
    thickness = 1

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    y = max(y, text_height + 12)

    cv2.rectangle(
        frame,
        (x, y - text_height - 10),
        (x + text_width + 12, y + baseline - 4),
        BLACK,
        -1
    )

    cv2.rectangle(
        frame,
        (x, y - text_height - 10),
        (x + 4, y + baseline - 4),
        color,
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 8, y - 4),
        font,
        scale,
        WHITE,
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# PERSON FILTER
# ============================================================

def is_valid_person(x1, y1, x2, y2):

    width = x2 - x1
    height = y2 - y1

    if height < MIN_PERSON_HEIGHT:
        return False

    if height < width * MIN_PERSON_HEIGHT_WIDTH_RATIO:
        return False

    return True


# ============================================================
# DEPTH ESTIMATION
# ============================================================

def estimate_depth(frame, processor, depth_model):

    height, width = frame.shape[:2]

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    inputs = processor(
        images=rgb,
        return_tensors="pt"
    ).to(DEVICE)

    with torch.inference_mode():

        if DEVICE == "cuda":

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
# OBJECT DISTANCE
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

    box_width = x2 - x1
    box_height = y2 - y1

    # Central 60% of bounding box
    cx1 = int(x1 + box_width * 0.20)
    cx2 = int(x2 - box_width * 0.20)

    cy1 = int(y1 + box_height * 0.20)
    cy2 = int(y2 - box_height * 0.20)

    roi = depth_map[cy1:cy2, cx1:cx2]

    if roi.size == 0:
        return None

    valid_values = roi[
        np.isfinite(roi) & (roi > 0)
    ]

    if valid_values.size == 0:
        return None

    return float(np.median(valid_values))


# ============================================================
# DISTANCE SMOOTHING
# ============================================================

def smooth_distance(object_id, current_distance, smoothed_distances):

    if object_id not in smoothed_distances:

        smoothed_distances[object_id] = current_distance

    else:

        previous = smoothed_distances[object_id]

        smoothed_distances[object_id] = (
            DEPTH_SMOOTHING_ALPHA * current_distance
            + (1 - DEPTH_SMOOTHING_ALPHA) * previous
        )

    return smoothed_distances[object_id]


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("=" * 60)
    print("BLIND ASSISTANT - YOLO + TRACKING + VOICE + ZOEDEPTH")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    # --------------------------------------------------------
    # LOAD YOLO
    # --------------------------------------------------------

    print("\nLoading YOLO...")

    model = YOLO(YOLO_MODEL)

    print("YOLO loaded!")

    # --------------------------------------------------------
    # LOAD ZOEDEPTH
    # --------------------------------------------------------

    print("\nLoading ZoeDepth...")

    processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL)

    depth_model = ZoeDepthForDepthEstimation.from_pretrained(
        DEPTH_MODEL
    ).to(DEVICE)

    depth_model.eval()

    print("ZoeDepth loaded!")

    # --------------------------------------------------------
    # CAMERA
    # --------------------------------------------------------

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    camera.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    # --------------------------------------------------------
    # VOICE ASSISTANT
    # --------------------------------------------------------

    voice = VoiceAssistant(cooldown=1.2)

    voice.missing_frame_limit = MAX_MISSING_FRAMES + 1

    # --------------------------------------------------------
    # DEPTH WORKER
    # --------------------------------------------------------

    depth_executor = ThreadPoolExecutor(max_workers=1)

    depth_future = None
    depth_map = None

    depth_version = 0
    depth_timestamp = 0

    next_depth_frame = 1

    # --------------------------------------------------------
    # OBJECT TRACKING
    # --------------------------------------------------------

    active_objects = {}

    smoothed_distances = {}
    object_depth_versions = {}

    next_object_id = 1
    frame_count = 0

    fps_times = deque(maxlen=30)

    print("\nVisible-object tracking started.")
    print("Voice assistant connected.")
    print("Person filtering enabled.")
    print("Asynchronous ZoeDepth enabled.")
    print("Press Q to exit.\n")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                break

            frame_count += 1

            frame_height, frame_width = frame.shape[:2]

            # ====================================================
            # CHECK FOR COMPLETED DEPTH INFERENCE
            # ====================================================

            if depth_future is not None and depth_future.done():

                try:

                    depth_map = depth_future.result()

                    depth_version += 1
                    depth_timestamp = time.time()

                except Exception as error:

                    print("Depth estimation error:", error)

                depth_future = None

            # ====================================================
            # SUBMIT DEPTH INFERENCE WITHOUT BLOCKING CAMERA
            # ====================================================

            if (
                depth_future is None
                and frame_count >= next_depth_frame
            ):

                depth_frame = frame.copy()

                depth_future = depth_executor.submit(
                    estimate_depth,
                    depth_frame,
                    processor,
                    depth_model
                )

                next_depth_frame = (
                    frame_count + DEPTH_EVERY_N_FRAMES
                )

            # ====================================================
            # YOLO DETECTION AND TRACKING
            # ====================================================

            results = model.track(
                frame,
                conf=CONFIDENCE,
                persist=True,
                tracker=TRACKER_PATH,
                imgsz=IMAGE_SIZE,
                device=0 if DEVICE == "cuda" else "cpu",
                half=(DEVICE == "cuda"),
                verbose=False
            )

            display = frame.copy()

            voice_detections = []

            current_time = time.time()

            depth_age = (
                current_time - depth_timestamp
                if depth_timestamp > 0
                else None
            )

            depth_is_fresh = (
                depth_map is not None
                and depth_age <= MAX_DEPTH_AGE
            )

            # ====================================================
            # PROCESS DETECTIONS
            # ====================================================

            if results and results[0].boxes is not None:

                for box in results[0].boxes:

                    if box.id is None:
                        continue

                    tracker_id = int(box.id[0].item())
                    class_id = int(box.cls[0].item())

                    object_name = model.names[class_id]
                    confidence = float(box.conf[0].item())

                    x1, y1, x2, y2 = map(
                        int,
                        box.xyxy[0].cpu().numpy()
                    )

                    x1 = max(0, min(x1, frame_width - 1))
                    y1 = max(0, min(y1, frame_height - 1))
                    x2 = max(0, min(x2, frame_width - 1))
                    y2 = max(0, min(y2, frame_height - 1))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    # ------------------------------------------------
                    # PERSON FILTER
                    # ------------------------------------------------

                    if object_name == "person":

                        if not is_valid_person(x1, y1, x2, y2):
                            continue

                    tracker_key = (class_id, tracker_id)

                    # ------------------------------------------------
                    # VISIBLE OBJECT ID
                    # ------------------------------------------------

                    if tracker_key not in active_objects:

                        object_id = next_object_id
                        next_object_id += 1

                        active_objects[tracker_key] = {
                            "object_id": object_id,
                            "last_seen": frame_count
                        }

                        print(
                            f"NEW OBJECT: {object_name} "
                            f"| VISIBLE ID: {object_id}"
                        )

                    else:

                        object_id = active_objects[tracker_key]["object_id"]

                        active_objects[tracker_key]["last_seen"] = frame_count

                    # ------------------------------------------------
                    # POSITION
                    # ------------------------------------------------

                    center_x = (x1 + x2) // 2

                    position = get_position(
                        center_x,
                        frame_width
                    )

                    # ------------------------------------------------
                    # VOICE ASSISTANT
                    # ------------------------------------------------

                    voice_detections.append({
                        "name": object_name,
                        "tracking_id": object_id,
                        "position": get_voice_position(position),
                        "confidence": confidence
                    })

                    # ------------------------------------------------
                    # DISTANCE ESTIMATION
                    # ------------------------------------------------

                    distance_label = ""

                    if depth_is_fresh:

                        # Only process each newly generated depth map once
                        if object_depth_versions.get(object_id) != depth_version:

                            distance = get_object_depth(
                                depth_map,
                                (x1, y1, x2, y2)
                            )

                            if distance is not None:

                                smoothed_distance = smooth_distance(
                                    object_id,
                                    distance,
                                    smoothed_distances
                                )

                            object_depth_versions[object_id] = depth_version

                        if object_id in smoothed_distances:

                            distance_label = (
                                f"  ~{smoothed_distances[object_id]:.2f}m"
                            )

                    # ------------------------------------------------
                    # DRAW OBJECT
                    # ------------------------------------------------

                    box_color = CLASS_COLORS.get(
                        object_name,
                        CYAN
                    )

                    cv2.rectangle(
                        display,
                        (x1, y1),
                        (x2, y2),
                        box_color,
                        2,
                        cv2.LINE_AA
                    )

                    label = (
                        f"{object_name.upper()}  "
                        f"ID:{object_id}  "
                        f"{position}"
                        f"{distance_label}"
                    )

                    draw_label(
                        display,
                        x1,
                        y1 - 5,
                        label,
                        box_color
                    )

            # ====================================================
            # VOICE ANNOUNCEMENTS
            # ====================================================

            voice.announce(voice_detections)

            # ====================================================
            # EXPIRE MISSING OBJECTS
            # ====================================================

            expired_objects = []

            for tracker_key, data in list(active_objects.items()):

                missing_frames = frame_count - data["last_seen"]

                if missing_frames > MAX_MISSING_FRAMES:

                    object_id = data["object_id"]

                    expired_objects.append(tracker_key)

                    smoothed_distances.pop(object_id, None)
                    object_depth_versions.pop(object_id, None)

                    print(f"OBJECT EXPIRED: ID {object_id}")

            for tracker_key in expired_objects:
                del active_objects[tracker_key]

            # ====================================================
            # FPS CALCULATION
            # ====================================================

            fps_times.append(current_time)

            fps = 0.0

            if len(fps_times) >= 2:

                elapsed = fps_times[-1] - fps_times[0]

                if elapsed > 0:
                    fps = (len(fps_times) - 1) / elapsed

            # ====================================================
            # INFORMATION PANEL
            # ====================================================

            cv2.rectangle(
                display,
                (10, 10),
                (300, 78),
                BLACK,
                -1
            )

            cv2.putText(
                display,
                "BLIND ASSISTANT",
                (22, 31),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                CYAN,
                2,
                cv2.LINE_AA
            )

            cv2.putText(
                display,
                f"ACTIVE OBJECTS: {len(active_objects)}",
                (22, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                WHITE,
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                display,
                f"FPS: {fps:.1f}",
                (22, 68),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                WHITE,
                1,
                cv2.LINE_AA
            )

            cv2.imshow(
                "BlindAssistant - Tracking + Voice + Distance",
                display
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        print("\nStopping Blind Assistant...")

        camera.release()
        cv2.destroyAllWindows()

        # Allow the background depth task to finish before cleanup.
        depth_executor.shutdown(
            wait=True,
            cancel_futures=True
        )

        voice.stop()

        print("Blind Assistant stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
