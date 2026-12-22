import cv2
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolov8n.pt"):

        print("Loading YOLO model...")

        self.model = YOLO(model_path)

        # Minimum confidence for each important object.
        # Objects not listed here use the default threshold.
        self.confidence_thresholds = {
            "cell phone": 0.20,
            "person": 0.30
        }

        self.default_confidence = 0.40

        print("YOLO model loaded successfully!")
        print("ByteTrack object tracking enabled!")
        print("Class-specific confidence filtering enabled!")

    def detect(self, frame):

        results = self.model.track(
            frame,
            conf=0.20,
            persist=True,
            tracker="bytetrack.yaml",
            verbose=False
        )

        detections = []

        frame_width = frame.shape[1]

        # Start with a clean frame.
        annotated_frame = frame.copy()

        for result in results:

            if result.boxes is None:
                continue

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                object_name = self.model.names[class_id]

                # Apply class-specific confidence threshold.
                required_confidence = self.confidence_thresholds.get(
                    object_name,
                    self.default_confidence
                )

                if confidence < required_confidence:
                    continue

                x1, y1, x2, y2 = map(
                    int,
                    box.xyxy[0].tolist()
                )

                # Get tracking ID.
                if box.id is not None:
                    tracking_id = int(box.id[0])
                else:
                    tracking_id = None

                # Calculate horizontal position.
                object_center = (x1 + x2) / 2
                relative_position = object_center / frame_width

                if relative_position < 0.40:
                    position = "left"

                elif relative_position > 0.60:
                    position = "right"

                else:
                    position = "center"

                print(
                    f"DETECTED: {object_name} | "
                    f"ID: {tracking_id} | "
                    f"Confidence: {confidence:.2f} | "
                    f"Position: {position}"
                )

                if object_name == "cell phone":

                    print(
                        f"PHONE POSITION: {position} | "
                        f"TRACKING ID: {tracking_id}"
                    )

                detections.append({

                    "name": object_name,
                    "confidence": confidence,
                    "position": position,
                    "box": (x1, y1, x2, y2),
                    "tracking_id": tracking_id

                })

                # Draw only detections that passed filtering.
                label = f"{object_name} {confidence:.2f}"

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

        return annotated_frame, detections
