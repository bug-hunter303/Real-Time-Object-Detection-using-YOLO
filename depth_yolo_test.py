
import cv2
import torch
import time
import numpy as np

from ultralytics import YOLO


print("\n========================================")
print(" BLIND ASSISTANT - SMOOTHED DEPTH TEST")
print("========================================")

# ==========================================
# DEVICE
# ==========================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Processing device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))


# ==========================================
# DEPTH SMOOTHING SETTINGS
# ==========================================

ALPHA = 0.25

# Stores smoothed depth for each tracked object.
smoothed_depths = {}


def smooth_depth(object_key, current_depth):

    if object_key not in smoothed_depths:

        smoothed_depths[object_key] = current_depth

    else:

        previous_depth = smoothed_depths[object_key]

        smoothed_depths[object_key] = (
            ALPHA * current_depth
            + (1 - ALPHA) * previous_depth
        )

    return smoothed_depths[object_key]


# ==========================================
# LOAD YOLO
# ==========================================

print("\nLoading YOLO model...")

yolo = YOLO("yolov8n.pt")

print("YOLO loaded successfully!")


# ==========================================
# LOAD MiDaS
# ==========================================

print("\nLoading MiDaS Small...")

midas = torch.hub.load(
    "intel-isl/MiDaS",
    "MiDaS_small"
)

midas.to(device)
midas.eval()

midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.small_transform

print("MiDaS loaded successfully!")


# ==========================================
# START WEBCAM
# ==========================================

camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nWebcam started!")
print("Depth smoothing enabled!")
print("Press Q to exit.")


try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        start_time = time.time()

        # ==================================
        # YOLO TRACKING
        # ==================================

        results = yolo.track(
            source=frame,
            device=0 if device.type == "cuda" else "cpu",
            conf=0.35,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        annotated_frame = frame.copy()

        # ==================================
        # MiDaS DEPTH ESTIMATION
        # ==================================

        rgb_frame = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        input_batch = transform(rgb_frame).to(device)

        with torch.inference_mode():

            prediction = midas(input_batch)

            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        depth_map = prediction.cpu().numpy()

        # ==================================
        # OBJECT DEPTH + EMA SMOOTHING
        # ==================================

        for result in results:

            if result.boxes is None:
                continue

            for index, box in enumerate(result.boxes):

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                object_name = yolo.names[class_id]

                # Obtain tracking ID.
                if box.id is not None:

                    tracking_id = int(box.id[0])

                    object_key = (
                        object_name,
                        tracking_id
                    )

                else:

                    tracking_id = None

                    # Fallback if tracking ID is unavailable.
                    object_key = (
                        object_name,
                        "untracked",
                        index
                    )

                # Keep coordinates inside the image.
                x1 = max(0, min(x1, frame.shape[1] - 1))
                x2 = max(0, min(x2, frame.shape[1]))

                y1 = max(0, min(y1, frame.shape[0] - 1))
                y2 = max(0, min(y2, frame.shape[0]))

                box_width = x2 - x1
                box_height = y2 - y1

                if box_width < 2 or box_height < 2:
                    continue

                # Sample the central 60% of the box.
                inner_x1 = x1 + int(box_width * 0.20)
                inner_x2 = x2 - int(box_width * 0.20)

                inner_y1 = y1 + int(box_height * 0.20)
                inner_y2 = y2 - int(box_height * 0.20)

                object_depth = depth_map[
                    inner_y1:inner_y2,
                    inner_x1:inner_x2
                ]

                if object_depth.size == 0:
                    continue

                # Median raw relative depth.
                raw_depth = float(
                    np.median(object_depth)
                )

                # Apply temporal smoothing.
                stable_depth = smooth_depth(
                    object_key,
                    raw_depth
                )

                # Display label.
                label = (
                    f"{object_name} "
                    f"{confidence:.2f} "
                    f"Depth:{stable_depth:.2f}"
                )

                if tracking_id is not None:
                    label += f" ID:{tracking_id}"

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    label,
                    (x1, max(y1 - 10, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2
                )

                # Mark sampled object center.
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2

                cv2.circle(
                    annotated_frame,
                    (center_x, center_y),
                    4,
                    (0, 0, 255),
                    -1
                )

                print(
                    f"{object_name} | "
                    f"ID: {tracking_id} | "
                    f"Raw: {raw_depth:.2f} | "
                    f"Smoothed: {stable_depth:.2f}"
                )

        # ==================================
        # FPS
        # ==================================

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start_time

        fps = 1 / elapsed if elapsed > 0 else 0

        cv2.putText(
            annotated_frame,
            f"Device: {device}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            f"FPS: {fps:.1f}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            annotated_frame,
            "EMA Smoothing: ON",
            (10, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # ==================================
        # DISPLAY
        # ==================================

        combined = np.hstack((
            annotated_frame,
            depth_colored
        )) if False else np.hstack((
            annotated_frame,
            cv2.applyColorMap(
                cv2.normalize(
                    depth_map,
                    None,
                    0,
                    255,
                    cv2.NORM_MINMAX
                ).astype(np.uint8),
                cv2.COLORMAP_MAGMA
            )
        ))

        cv2.imshow(
            "Blind Assistant - Smoothed Depth",
            combined
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nSmoothed depth test stopped.")
