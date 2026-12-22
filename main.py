import cv2

from modules.camera import Camera
from modules.detection import ObjectDetector
from modules.voice import VoiceAssistant


def main():

    print("\n================================")
    print("       BLIND ASSISTANT")
    print("================================")

    camera = Camera()
    detector = ObjectDetector()
    voice = VoiceAssistant(cooldown=1.2)


    print("\nCamera started!")
    print("Voice assistant activated!")
    print("Press Q to exit.\n")

    try:

        while True:

            frame = camera.get_frame()

            if frame is None:
                print("Unable to read camera frame.")
                break

            detected_frame, detections = detector.detect(frame)

            # Send detections to voice assistant
            voice.announce(detections)

            cv2.imshow(
                "Blind Assistant - YOLO Detection",
                detected_frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        voice.stop()
        cv2.destroyAllWindows()

        print("\nBlind Assistant stopped.")


if __name__ == "__main__":
    main()
