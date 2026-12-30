
import cv2
from ultralytics import YOLO

# ============================================================
# SETTINGS
# ============================================================

MODEL_PATH = "yolov8n.pt"
TRACKER_PATH = "bytetrack_blindassistant.yaml"

CONFIDENCE = 0.10
IMAGE_SIZE = 640
MAX_MISSING_FRAMES = 12

# ============================================================
# COLORS (BGR FORMAT)
# ============================================================

WHITE = (255, 255, 255)
BLACK = (20, 20, 20)
CYAN = (255, 220, 50)
BLUE = (255, 120, 40)
GREEN = (80, 220, 100)
ORANGE = (0, 150, 255)

CLASS_COLORS = {
    "person": (255, 180, 50),
    "cell phone": (255, 220, 50),
    "cup": (80, 220, 255),
    "book": (200, 100, 255),
}

# ============================================================
# INITIALIZATION
# ============================================================

print("Loading YOLO model...")
model = YOLO(MODEL_PATH)

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

active_objects = {}
next_object_id = 1
frame_count = 0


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


# ============================================================
# DRAW LABEL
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
# MAIN LOOP
# ============================================================

print("\nVisible-object tracking started.")
print("Press Q to exit.\n")

try:
    while True:

        success, frame = camera.read()

        if not success:
            break

        frame_count += 1

        frame_height, frame_width = frame.shape[:2]

        results = model.track(
            frame,
            conf=CONFIDENCE,
            persist=True,
            tracker=TRACKER_PATH,
            imgsz=IMAGE_SIZE,
            verbose=False
        )

        display = frame.copy()

        if results and results[0].boxes is not None:

            for box in results[0].boxes:

                if box.id is None:
                    continue

                tracker_id = int(box.id[0].item())
                class_id = int(box.cls[0].item())
                object_name = model.names[class_id]
                confidence = float(box.conf[0].item())

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].cpu().numpy()
                )

                x1 = max(0, min(x1, frame_width - 1))
                y1 = max(0, min(y1, frame_height - 1))
                x2 = max(0, min(x2, frame_width - 1))
                y2 = max(0, min(y2, frame_height - 1))

                if x2 <= x1 or y2 <= y1:
                    continue

                tracker_key = (class_id, tracker_id)

                if tracker_key not in active_objects:

                    object_id = next_object_id
                    next_object_id += 1

                    active_objects[tracker_key] = {
                        "object_id": object_id,
                        "last_seen": frame_count
                    }

                else:
                    object_id = active_objects[tracker_key]["object_id"]
                    active_objects[tracker_key]["last_seen"] = frame_count

                center_x = (x1 + x2) // 2

                position = get_position(center_x, frame_width)

                box_color = CLASS_COLORS.get(
                    object_name, CYAN
                )

                # Bounding box
                cv2.rectangle(
                    display,
                    (x1, y1),
                    (x2, y2),
                    box_color,
                    2,
                    cv2.LINE_AA
                )

                # Object label
                label = (
                    f"{object_name.upper()}  "
                    f"ID:{object_id}  "
                    f"{position}"
                )

                draw_label(
                    display,
                    x1,
                    y1 - 5,
                    label,
                    box_color
                )

        # ====================================================
        # EXPIRE MISSING OBJECTS
        # ====================================================

        expired_objects = []

        for tracker_key, data in active_objects.items():

            missing_frames = frame_count - data["last_seen"]

            if missing_frames > MAX_MISSING_FRAMES:
                expired_objects.append(tracker_key)

                print(
                    f"Object ID {data['object_id']} expired."
                )

        for tracker_key in expired_objects:
            del active_objects[tracker_key]

        # ====================================================
        # TOP INFORMATION PANEL
        # ====================================================

        cv2.rectangle(
            display,
            (10, 10),
            (260, 55),
            BLACK,
            -1
        )

        cv2.putText(
            display,
            "BLIND ASSISTANT",
            (22, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            CYAN,
            2,
            cv2.LINE_AA
        )

        cv2.putText(
            display,
            f"ACTIVE OBJECTS: {len(active_objects)}",
            (22, 47),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            WHITE,
            1,
            cv2.LINE_AA
        )

        cv2.imshow(
            "BlindAssistant - Object Tracking",
            display
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    print("\nTracking stopped.")
