import cv2
import torch
import time
import numpy as np

print("\n================================")
print("   BLIND ASSISTANT - DEPTH TEST")
print("================================")

# Select GPU when available.
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Processing device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("\nLoading MiDaS Small model...")

# Load pretrained MiDaS Small model.
model_type = "MiDaS_small"

midas = torch.hub.load(
    "intel-isl/MiDaS",
    model_type
)

midas.to(device)
midas.eval()

# Load the matching image transformation.
midas_transforms = torch.hub.load(
    "intel-isl/MiDaS",
    "transforms"
)

transform = midas_transforms.small_transform

print("MiDaS Small loaded successfully!")

# Start webcam.
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

if not camera.isOpened():
    camera.release()
    camera = cv2.VideoCapture(0)

if not camera.isOpened():
    raise RuntimeError("Unable to access webcam.")

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("\nWebcam started!")
print("Press Q to exit.")

try:

    while True:

        success, frame = camera.read()

        if not success:
            print("Unable to read webcam frame.")
            break

        start_time = time.time()

        # Convert BGR to RGB.
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Prepare input for MiDaS.
        input_batch = transform(img).to(device)

        # Run depth estimation.
        with torch.inference_mode():

            prediction = midas(input_batch)

            prediction = torch.nn.functional.interpolate(
                prediction.unsqueeze(1),
                size=frame.shape[:2],
                mode="bicubic",
                align_corners=False
            ).squeeze()

        # Move depth map to CPU.
        depth_map = prediction.cpu().numpy()

        # Normalize for visualization.
        depth_normalized = cv2.normalize(
            depth_map,
            None,
            0,
            255,
            cv2.NORM_MINMAX
        )

        depth_normalized = depth_normalized.astype(np.uint8)

        # Apply color map.
        depth_colored = cv2.applyColorMap(
            depth_normalized,
            cv2.COLORMAP_MAGMA
        )

        # Calculate FPS.
        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.time() - start_time
        fps = 1 / elapsed if elapsed > 0 else 0

        cv2.putText(
            frame,
            f"Device: {device}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"FPS: {fps:.1f}",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2
        )

        # Display both views.
        combined = np.hstack((frame, depth_colored))

        cv2.imshow(
            "Blind Assistant - RGB | MiDaS Depth",
            combined
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

finally:

    camera.release()
    cv2.destroyAllWindows()

    print("\nDepth test stopped.")
