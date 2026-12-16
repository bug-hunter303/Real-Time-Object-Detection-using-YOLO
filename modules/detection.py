
from ultralytics import YOLO


class ObjectDetector:

    def __init__(self, model_path="yolov8n.pt"):
        print("Loading YOLO model...")
        self.model = YOLO(model_path)
        print("YOLO model loaded successfully!")

    def detect(self, frame):

        results = self.model(
            frame,
            conf=0.20,
            verbose=False
        )

        detections = []

        frame_width = frame.shape[1]

        for result in results:

            for box in result.boxes:

                class_id = int(box.cls[0])
                confidence = float(box.conf[0])

                x1, y1, x2, y2 = map(
                    int, box.xyxy[0].tolist()
                )

                object_name = self.model.names[class_id]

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
                    f"Confidence: {confidence:.2f}"
                )

                if object_name == "cell phone":

                    print(
                        f"PHONE POSITION: {position} | "
                        f"X CENTER: {object_center:.0f}"
                    )

                detections.append({
                    "name": object_name,
                    "confidence": confidence,
                    "position": position,
                    "box": (x1, y1, x2, y2)
                })

        annotated_frame = results[0].plot()

        return annotated_frame, detections
