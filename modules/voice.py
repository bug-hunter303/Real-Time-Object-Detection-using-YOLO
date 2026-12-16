import multiprocessing
import queue
import time


def speech_worker(speech_queue):

    import pythoncom
    import win32com.client

    pythoncom.CoInitialize()

    try:
        speaker = win32com.client.Dispatch("SAPI.SpVoice")
        speaker.Volume = 100
        speaker.Rate = 0

        print("WINDOWS SAPI VOICE READY!")

        while True:

            message = speech_queue.get()

            if message is None:
                break

            try:
                print("SPEAKING:", message)
                speaker.Speak(message, 0)
                print("SPEECH FINISHED:", message)

            except Exception as error:
                print("SPEECH ERROR:", error)

    except Exception as error:
        print("VOICE PROCESS ERROR:", error)

    finally:
        pythoncom.CoUninitialize()


class VoiceAssistant:

    def __init__(self, cooldown=1.0):

        self.cooldown = cooldown

        self.confirmation_frames = 3
        self.missing_frame_limit = 8

        # Independent tracking for each object
        self.trackers = {
            "cell phone": self.create_tracker(),
            "person": self.create_tracker()
        }

        self.speech_queue = multiprocessing.Queue(maxsize=10)

        self.process = multiprocessing.Process(
            target=speech_worker,
            args=(self.speech_queue,),
            daemon=True
        )

        self.process.start()

        print("MULTI-OBJECT VOICE ASSISTANT STARTED!")

    @staticmethod
    def create_tracker():

        return {
            "count": 0,
            "missing": 0,
            "visible": False,
            "last_position": None,
            "pending_position": None,
            "last_spoken": 0
        }

    def announce(self, detections):

        if not self.process.is_alive():
            print("WARNING: Voice process is not running!")
            return

        current_time = time.time()

        supported_objects = {
            "cell phone": "Cell phone",
            "person": "Person"
        }

        for object_name, spoken_name in supported_objects.items():

            tracker = self.trackers[object_name]

            objects = [
                item for item in detections
                if item["name"] == object_name
            ]

            # Object missing
            if not objects:

                tracker["count"] = 0
                tracker["missing"] += 1

                if tracker["missing"] >= self.missing_frame_limit:

                    if tracker["visible"]:
                        print(
                            object_name.upper(),
                            "NO LONGER VISIBLE"
                        )

                    tracker["visible"] = False
                    tracker["last_position"] = None
                    tracker["pending_position"] = None

                continue

            # Object detected
            tracker["missing"] = 0
            tracker["count"] += 1

            if tracker["count"] < self.confirmation_frames:
                continue

            detected_object = max(
                objects,
                key=lambda item: item["confidence"]
            )

            position = detected_object["position"]

            if not tracker["visible"]:

                tracker["visible"] = True
                tracker["last_position"] = None
                tracker["pending_position"] = None

            if position == tracker["last_position"]:
                continue

            if position != tracker["pending_position"]:

                tracker["pending_position"] = position
                continue

            if current_time - tracker["last_spoken"] < self.cooldown:
                continue

            if position == "center":
                message = f"{spoken_name} detected in front of you"
            else:
                message = f"{spoken_name} detected on your {position}"

            try:

                self.speech_queue.put_nowait(message)

                tracker["last_position"] = position
                tracker["last_spoken"] = current_time
                tracker["pending_position"] = None

                print("ANNOUNCEMENT QUEUED:", message)

            except queue.Full:
                print("SPEECH QUEUE FULL!")

    def stop(self):

        print("Stopping voice assistant...")

        try:
            self.speech_queue.put(None, timeout=3)
            self.process.join(timeout=10)

        except Exception as error:
            print("VOICE SHUTDOWN ERROR:", error)

        if self.process.is_alive():

            self.process.terminate()
            self.process.join()

        self.speech_queue.close()

        print("VOICE ASSISTANT STOPPED!")
