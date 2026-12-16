
import time
from modules.voice import VoiceAssistant


def main():

    voice = VoiceAssistant(cooldown=1.0)

    test_positions = [
        "left",
        "center",
        "right",
        "left",
        "right"
    ]

    try:

        time.sleep(2)

        for position in test_positions:

            print("\nTesting position:", position)

            fake_detection = [{
                "name": "cell phone",
                "confidence": 0.95,
                "position": position,
                "box": (100, 100, 200, 200)
            }]

            # Send repeated frames to satisfy tracking
            for _ in range(5):
                voice.announce(fake_detection)
                time.sleep(0.2)

            # Simulate phone disappearing
            for _ in range(10):
                voice.announce([])
                time.sleep(0.2)

        time.sleep(5)

    finally:
        voice.stop()


if __name__ == "__main__":
    main()
