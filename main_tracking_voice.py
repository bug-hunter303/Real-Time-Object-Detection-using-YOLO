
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

YOLO_MODEL_PATH = "yolov8n.pt"
DEPTH_MODEL_NAME = "Intel/zoedepth-nyu-kitti"
TRACKER_CONFIG = "bytetrack_blindassistant.yaml"

CAMERA_INDEX = 0
FRAME_WIDTH = 640
FRAME_HEIGHT = 480

YOLO_CONFIDENCE = 0.10
YOLO_IMAGE_SIZE = 640

MAX_MISSING_FRAMES = 12

# Person filtering
MIN_PERSON_HEIGHT = 70
MIN_PERSON_HEIGHT_WIDTH_RATIO = 1.35

# Depth estimation
DEPTH_EVERY_N_FRAMES = 3
DEPTH_SMOOTHING_ALPHA = 0.25

# Device
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE == "cuda"


# ============================================================
# VISUAL SETTINGS
# ============================================================

CLASS_COLORS = {
    "person": (255, 180, 50),
    "cell phone": (255, 220, 50),
    "cup": (80, 220, 255),
    "book": (200, 100, 255),
}

DEFAULT_COLOR = (255, 220, 50)


# ============================================================
# POSITION
# ============================================================

def get_position(x1, x2, frame_width):

    center_x = (x1 + x2) / 2
    relative_position = center_x / frame_width

    if relative_position < 0.33:
        return "LEFT"

    elif relative_position > 0.66:
        return "RIGHT"

    return "MIDDLE"


def get_voice_position(position):

    if position == "LEFT":
        return "left"

    elif position == "RIGHT":
        return "right"

    return "center"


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

    rgb_frame = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2RGB
    )

    inputs = processor(
        images=rgb_frame,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.inference_mode():

        if USE_HALF:

            with torch.autocast(
                device_type="cuda",
                dtype=torch.float16
            ):
                outputs = depth_model(**inputs)

        else:
            outputs = depth_model(**inputs)

    # FIX: Pass original image dimensions to post-processing.
    predicted_depth = processor.post_process_depth_estimation(
        outputs,
        source_sizes=[(height, width)]
    )[0]["predicted_depth"]

    depth_map = (
        predicted_depth
        .squeeze()
        .float()
        .cpu()
        .numpy()
    )

    return depth_map


# ============================================================
# OBJECT DISTANCE
# ============================================================

def get_object_distance(depth_map, box):

    if depth_map is None:
        return None

    x1, y1, x2, y2 = box

    height, width = depth_map.shape

    x1 = max(0, min(int(x1), width - 1))
    x2 = max(0, min(int(x2), width))

    y1 = max(0, min(int(y1), height - 1))
    y2 = max(0, min(int(y2), height))

    if x2 <= x1 or y2 <= y1:
        return None

    box_width = x2 - x1
    box_height = y2 - y1

    # Central 60% of the bounding box.
    crop_x1 = int(x1 + box_width * 0.20)
    crop_x2 = int(x2 - box_width * 0.20)

    crop_y1 = int(y1 + box_height * 0.20)
    crop_y2 = int(y2 - box_height * 0.20)

    depth_region = depth_map[
        crop_y1:crop_y2,
        crop_x1:crop_x2
    ]

    if depth_region.size == 0:
        return None

    valid_values = depth_region[
        np.isfinite(depth_region) &
        (depth_region > 0)
    ]

    if len(valid_values) == 0:
        return None

    return float(np.median(valid_values))


def smooth_distance(previous, current):

    if current is None:
        return previous

    if previous is None:
        return current

    alpha = DEPTH_SMOOTHING_ALPHA

    return (
        alpha * current +
        (1 - alpha) * previous
    )


# ============================================================
# DRAW LABEL
# ============================================================

def draw_label(frame, text, x, y, color):

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness = 1

    (text_width, text_height), baseline = cv2.getTextSize(
        text,
        font,
        font_scale,
        thickness
    )

    label_y = max(y - 8, text_height + 10)

    cv2.rectangle(
        frame,
        (x, label_y - text_height - 7),
        (x + text_width + 10, label_y + baseline),
        (20, 20, 20),
        -1
    )

    cv2.rectangle(
        frame,
        (x, label_y - text_height - 7),
        (x + 4, label_y + baseline),
        color,
        -1
    )

    cv2.putText(
        frame,
        text,
        (x + 8, label_y - 2),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )


# ============================================================
# MAIN APPLICATION
# ============================================================

def main():

    print("=" * 60)
    print("BLIND ASSISTANT - YOLO + VOICE + ZOEDEPTH")
    print("=" * 60)

    print("Device:", DEVICE)

    if DEVICE == "cuda":

        print(
            "GPU:",
            torch.cuda.get_device_name(0)
        )

        torch.backends.cudnn.benchmark = True

    # --------------------------------------------------------
    # Load YOLO
    # --------------------------------------------------------

    print("\nLoading YOLO model...")

    yolo_model = YOLO(YOLO_MODEL_PATH)

    print("YOLO loaded.")

    # --------------------------------------------------------
    # Load ZoeDepth
    # --------------------------------------------------------

    print("\nLoading ZoeDepth model...")

    depth_processor = AutoImageProcessor.from_pretrained(
        DEPTH_MODEL_NAME
    )

    depth_model = ZoeDepthForDepthEstimation.from_pretrained(
        DEPTH_MODEL_NAME
    )

    depth_model.to(DEVICE)
    depth_model.eval()

    print("ZoeDepth loaded.")

    # --------------------------------------------------------
    # Open camera
    # --------------------------------------------------------

    print("\nOpening webcam...")

    camera = cv2.VideoCapture(
        CAMERA_INDEX,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():

        camera.release()
        camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam.")

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT
    )

    print("Camera opened.")

    # --------------------------------------------------------
    # Voice assistant
    # --------------------------------------------------------

    voice = VoiceAssistant(cooldown=1.2)

    voice.missing_frame_limit = MAX_MISSING_FRAMES + 1

    # --------------------------------------------------------
    # Background depth worker
    # --------------------------------------------------------

    depth_executor = ThreadPoolExecutor(
        max_workers=1
    )

    depth_future = None
    latest_depth_map = None

    smoothed_distances = {}

    # --------------------------------------------------------
    # Object tracking state
    # --------------------------------------------------------

    active_objects = {}

    next_object_id = 1

    frame_count = 0

    fps_history = deque(maxlen=30)

    print("\nStarting detection...")
    print("Press Q to quit.\n")

    try:

        while True:

            loop_start = time.time()

            success, frame = camera.read()

            if not success:

                print("Camera frame could not be read.")
                break

            frame_count += 1

            frame_height, frame_width = frame.shape[:2]

            # ------------------------------------------------
            # 1. Collect completed depth estimation
            # ------------------------------------------------

            if (
                depth_future is not None
                and depth_future.done()
            ):

                try:

                    latest_depth_map = depth_future.result()

                except Exception as error:

                    print(
                        "Depth estimation error:",
                        error
                    )

                depth_future = None

            # ------------------------------------------------
            # 2. Submit new depth estimation
            # ------------------------------------------------

            if (
                frame_count % DEPTH_EVERY_N_FRAMES == 0
                and depth_future is None
            ):

                depth_frame = frame.copy()

                depth_future = depth_executor.submit(
                    estimate_depth,
                    depth_frame,
                    depth_processor,
                    depth_model
                )

            # ------------------------------------------------
            # 3. YOLO tracking
            # ------------------------------------------------

            results = yolo_model.track(
                frame,
                conf=YOLO_CONFIDENCE,
                imgsz=YOLO_IMAGE_SIZE,
                device=DEVICE,
                persist=True,
                tracker=TRACKER_CONFIG,
                verbose=False
            )

            voice_detections = []
            currently_visible = set()

            result = results[0]

            if (
                result.boxes is not None
                and result.boxes.id is not None
            ):

                boxes = result.boxes.xyxy.cpu().numpy()

                class_ids = (
                    result.boxes.cls
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                tracker_ids = (
                    result.boxes.id
                    .cpu()
                    .numpy()
                    .astype(int)
                )

                for box, class_id, tracker_id in zip(
                    boxes,
                    class_ids,
                    tracker_ids
                ):

                    x1, y1, x2, y2 = map(int, box)

                    # Clip coordinates to the frame.
                    x1 = max(0, min(x1, frame_width - 1))
                    x2 = max(0, min(x2, frame_width - 1))

                    y1 = max(0, min(y1, frame_height - 1))
                    y2 = max(0, min(y2, frame_height - 1))

                    if x2 <= x1 or y2 <= y1:
                        continue

                    object_name = yolo_model.names[class_id]

                    # ----------------------------------------
                    # Person filtering
                    # ----------------------------------------

                    if object_name == "person":

                        if not is_valid_person(
                            x1, y1, x2, y2
                        ):
                            continue

                    # ----------------------------------------
                    # Visible object ID
                    # ----------------------------------------

                    tracking_key = (
                        class_id,
                        tracker_id
                    )

                    if tracking_key not in active_objects:

                        active_objects[tracking_key] = {
                            "object_id": next_object_id,
                            "last_seen": frame_count
                        }

                        next_object_id += 1

                    object_data = active_objects[tracking_key]

                    object_id = object_data["object_id"]

                    object_data["last_seen"] = frame_count

                    currently_visible.add(tracking_key)

                    # ----------------------------------------
                    # Position
                    # ----------------------------------------

                    position = get_position(
                        x1,
                        x2,
                        frame_width
                    )

                    # ----------------------------------------
                    # Distance estimation
                    # ----------------------------------------

                    if latest_depth_map is not None:

                        current_distance = get_object_distance(
                            latest_depth_map,
                            (x1, y1, x2, y2)
                        )

                        if current_distance is not None:

                            previous_distance = (
                                smoothed_distances.get(object_id)
                            )

                            smoothed_distances[object_id] = (
                                smooth_distance(
                                    previous_distance,
                                    current_distance
                                )
                            )

                    # Keep the most recent valid estimate.
                    displayed_distance = smoothed_distances.get(
                        object_id
                    )

                    # ----------------------------------------
                    # Bounding box
                    # ----------------------------------------

                    color = CLASS_COLORS.get(
                        object_name,
                        DEFAULT_COLOR
                    )

                    cv2.rectangle(
                        frame,
                        (x1, y1),
                        (x2, y2),
                        color,
                        2
                    )

                    # ----------------------------------------
                    # Label
                    # ----------------------------------------

                    if displayed_distance is not None:

                        label = (
                            f"{object_name.upper()} "
                            f"ID:{object_id} "
                            f"{position} "
                            f"~{displayed_distance:.1f}m"
                        )

                    else:

                        label = (
                            f"{object_name.upper()} "
                            f"ID:{object_id} "
                            f"{position} "
                            "DIST: --"
                        )

                    draw_label(
                        frame,
                        label,
                        x1,
                        y1,
                        color
                    )

                    # ----------------------------------------
                    # Voice data
                    # ----------------------------------------

                    voice_detections.append({
                        "name": object_name,
                        "tracking_id": object_id,
                        "position": get_voice_position(position)
                    })

            # ------------------------------------------------
            # 4. Voice announcements
            # ------------------------------------------------

            voice.announce(voice_detections)

            # ------------------------------------------------
            # 5. Expire missing objects
            # ------------------------------------------------

            expired_keys = []

            for tracking_key, object_data in active_objects.items():

                missing_frames = (
                    frame_count - object_data["last_seen"]
                )

                if missing_frames > MAX_MISSING_FRAMES:

                    expired_keys.append(tracking_key)

            for tracking_key in expired_keys:

                object_id = active_objects[tracking_key]["object_id"]

                del active_objects[tracking_key]

                smoothed_distances.pop(
                    object_id,
                    None
                )

            # ------------------------------------------------
            # 6. FPS
            # ------------------------------------------------

            elapsed = time.time() - loop_start

            if elapsed > 0:

                fps_history.append(
                    1.0 / elapsed
                )

            fps = (
                sum(fps_history) / len(fps_history)
                if fps_history else 0
            )

            # ------------------------------------------------
            # 7. Information panel
            # ------------------------------------------------

            cv2.rectangle(
                frame,
                (10, 10),
                (250, 72),
                (20, 20, 20),
                -1
            )

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (22, 34),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            cv2.putText(
                frame,
                f"Objects: {len(currently_visible)}",
                (22, 59),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

            # ------------------------------------------------
            # 8. Display
            # ------------------------------------------------

            cv2.imshow(
                "Blind Assistant - Object Detection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        print("\nStopping Blind Assistant...")

        camera.release()

        cv2.destroyAllWindows()

        depth_executor.shutdown(
            wait=True,
            cancel_futures=True
        )

        voice.stop()

        print("Application stopped.")


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
