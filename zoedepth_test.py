import cv2
import torch
import numpy as np

from PIL import Image
from transformers import (
    AutoImageProcessor,
    ZoeDepthForDepthEstimation
)


MODEL_NAME = "Intel/zoedepth-nyu-kitti"


def main():

    print("\n==============================")
    print("       ZOEDEPTH TEST")
    print("==============================")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("\nLoading ZoeDepth...")
    print("Device:", device)

    if device == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    print("\nLoading image processor...")

    processor = AutoImageProcessor.from_pretrained(
        MODEL_NAME
    )

    print("Loading depth model...")

    model = ZoeDepthForDepthEstimation.from_pretrained(
        MODEL_NAME
    )

    model.to(device)
    model.eval()

    print("\nZoeDepth loaded successfully!")

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        camera.release()
        camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Unable to access webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    print("\nCamera started!")
    print("Press Q to exit.\n")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read camera frame.")
                break

            height, width = frame.shape[:2]

            rgb_frame = cv2.cvtColor(
                frame,
                cv2.COLOR_BGR2RGB
            )

            pil_image = Image.fromarray(rgb_frame)

            inputs = processor(
                images=pil_image,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            with torch.inference_mode():

                outputs = model(**inputs)

                predictions = processor.post_process_depth_estimation(
                    outputs,
                    source_sizes=[(height, width)]
                )

            depth_map = predictions[0][
                "predicted_depth"
            ].cpu().numpy()

            # Display depth map
            depth_normalized = cv2.normalize(
                depth_map,
                None,
                0,
                255,
                cv2.NORM_MINMAX
            ).astype(np.uint8)

            depth_colored = cv2.applyColorMap(
                depth_normalized,
                cv2.COLORMAP_MAGMA
            )

            # Sample the center of the image
            center_y = height // 2
            center_x = width // 2

            center_depth = float(
                depth_map[center_y, center_x]
            )

            # Display estimated center depth
            cv2.putText(
                frame,
                f"Center estimate: {center_depth:.2f} m",
                (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (0, 255, 0),
                2
            )

            cv2.circle(
                frame,
                (center_x, center_y),
                5,
                (0, 0, 255),
                -1
            )

            cv2.imshow(
                "ZoeDepth - Camera",
                frame
            )

            cv2.imshow(
                "ZoeDepth - Depth Map",
                depth_colored
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        cv2.destroyAllWindows()

        print("\nZoeDepth test stopped.")


if __name__ == "__main__":
    main()
