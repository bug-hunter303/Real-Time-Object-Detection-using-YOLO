
import multiprocessing
import queue
import time


# ==========================================
# SPEECH WORKER
# ==========================================

def speech_worker(speech_queue, speech_busy):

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

            speech_busy.set()

            try:
                print("SPEAKING:", message)
                speaker.Speak(message, 0)
                print("SPEECH FINISHED:", message)

            except Exception as error:
                print("SPEECH ERROR:", error)

            finally:
                speech_busy.clear()

    except Exception as error:
        print("VOICE PROCESS ERROR:", error)

    finally:
        speech_busy.clear()
        pythoncom.CoUninitialize()


# ==========================================
# VOICE ASSISTANT
# ==========================================

class VoiceAssistant:

    def __init__(self, cooldown=1.2):

        self.cooldown = cooldown

        self.confirmation_frames = 3
        self.missing_frame_limit = 8

        self.person_priority_delay = 2.0

        # ==================================
        # SUPPORTED OBJECTS
        # Lower number = higher priority
        # ==================================

        self.supported_objects = {

            "cell phone": {"label": "Cell phone", "priority": 0},
            "person": {"label": "Person", "priority": 1},

            "car": {"label": "Car", "priority": 1},
            "motorcycle": {"label": "Motorcycle", "priority": 1},
            "bus": {"label": "Bus", "priority": 1},
            "truck": {"label": "Truck", "priority": 1},
            "train": {"label": "Train", "priority": 1},

            "bicycle": {"label": "Bicycle", "priority": 2},
            "airplane": {"label": "Airplane", "priority": 2},
            "boat": {"label": "Boat", "priority": 2},
            "traffic light": {"label": "Traffic light", "priority": 2},
            "stop sign": {"label": "Stop sign", "priority": 2},
            "bear": {"label": "Bear", "priority": 2},

            "chair": {"label": "Chair", "priority": 3},
            "dining table": {"label": "Dining table", "priority": 3},
            "bench": {"label": "Bench", "priority": 3},
            "dog": {"label": "Dog", "priority": 3},
            "cat": {"label": "Cat", "priority": 3},
            "horse": {"label": "Horse", "priority": 3},
            "cow": {"label": "Cow", "priority": 3},
            "elephant": {"label": "Elephant", "priority": 3},

            "bottle": {"label": "Bottle", "priority": 4},
            "cup": {"label": "Cup", "priority": 4},
            "bowl": {"label": "Bowl", "priority": 4},
            "couch": {"label": "Couch", "priority": 4},
            "bed": {"label": "Bed", "priority": 4},
            "bird": {"label": "Bird", "priority": 4},
            "sheep": {"label": "Sheep", "priority": 4},
            "zebra": {"label": "Zebra", "priority": 4},
            "giraffe": {"label": "Giraffe", "priority": 4},
            "fire hydrant": {"label": "Fire hydrant", "priority": 4},

            "backpack": {"label": "Backpack", "priority": 5},
            "handbag": {"label": "Handbag", "priority": 5},
            "suitcase": {"label": "Suitcase", "priority": 5},
            "umbrella": {"label": "Umbrella", "priority": 5},
            "book": {"label": "Book", "priority": 5},
            "laptop": {"label": "Laptop", "priority": 5},
            "microwave": {"label": "Microwave", "priority": 5},
            "oven": {"label": "Oven", "priority": 5},
            "refrigerator": {"label": "Refrigerator", "priority": 5},
            "wine glass": {"label": "Glass", "priority": 5},
            "parking meter": {"label": "Parking meter", "priority": 5},

            "keyboard": {"label": "Keyboard", "priority": 6},
            "mouse": {"label": "Computer mouse", "priority": 6},
            "remote": {"label": "Remote control", "priority": 6},
            "tv": {"label": "Television", "priority": 6},
            "potted plant": {"label": "Potted plant", "priority": 6},
            "toaster": {"label": "Toaster", "priority": 6},
            "fork": {"label": "Fork", "priority": 6},
            "spoon": {"label": "Spoon", "priority": 6},
            "knife": {"label": "Knife", "priority": 3}
        }

        # ==================================
        # INDIVIDUAL OBJECT TRACKERS
        # ==================================

        self.trackers = {}

        self.pending_announcements = {}

        self.last_announcement_time = 0
        self.last_phone_announcement = 0

        # ==================================
        # SPEECH QUEUE AND WORKER
        # ==================================

        self.speech_queue = multiprocessing.Queue(maxsize=1)
        self.speech_busy = multiprocessing.Event()

        self.process = multiprocessing.Process(
            target=speech_worker,
            args=(self.speech_queue, self.speech_busy),
            daemon=True
        )

        self.process.start()

        print("PRIORITY-BASED VOICE ASSISTANT STARTED!")
        print("SUPPORTED OBJECT CATEGORIES:", len(self.supported_objects))
        print("SMART ANNOUNCEMENT QUEUE ENABLED!")

    # ======================================
    # CREATE TRACKER
    # ======================================

    @staticmethod
    def create_tracker(name):

        return {
            "name": name,
            "count": 0,
            "missing": 0,
            "visible": False,
            "last_position": None,
            "pending_position": None,
            "last_seen": time.time()
        }

    # ======================================
    # CREATE SPEECH MESSAGE
    # ======================================

    @staticmethod
    def create_message(label, position):

        if position == "center":
            return f"{label} detected in front of you"

        return f"{label} detected on your {position}"

    # ======================================
    # SEND HIGHEST PRIORITY MESSAGE
    # ======================================

    def flush_pending_announcements(self):

        if not self.pending_announcements:
            return

        if not self.process.is_alive():
            return

        # Do not add another message while speech
        # is playing or another message is waiting.
        if self.speech_busy.is_set():
            return

        if not self.speech_queue.empty():
            return

        current_time = time.time()

        if (
            current_time - self.last_announcement_time
            < self.cooldown
        ):
            return

        # Select the highest-priority pending message.
        candidates = sorted(
            self.pending_announcements.items(),
            key=lambda entry: (
                entry[1]["priority"],
                entry[1]["created_at"]
            )
        )

        for key, candidate in candidates:

            object_name = candidate["name"]

            # Preserve cellphone priority over person.
            if object_name == "person":

                if (
                    current_time - self.last_phone_announcement
                    < self.person_priority_delay
                ):
                    continue

            try:

                self.speech_queue.put_nowait(
                    candidate["message"]
                )

                self.pending_announcements.pop(key)

                tracker = candidate["tracker"]

                tracker["last_position"] = candidate["position"]
                tracker["pending_position"] = None

                self.last_announcement_time = current_time

                if object_name == "cell phone":
                    self.last_phone_announcement = current_time

                print(
                    f"ANNOUNCEMENT QUEUED: "
                    f"{candidate['message']} "
                    f"| ID: {candidate['tracking_id']} "
                    f"| PRIORITY: {candidate['priority']}"
                )

                break

            except queue.Full:

                print("SPEECH QUEUE FULL!")
                break

    # ======================================
    # PROCESS OBJECT DETECTIONS
    # ======================================

    def announce(self, detections):

        if not self.process.is_alive():

            print("WARNING: Voice process is not running!")
            return

        current_time = time.time()

        active_ids = set()

        # ==================================
        # PROCESS EACH DETECTED OBJECT
        # ==================================

        for item in detections:

            object_name = item["name"]
            tracking_id = item.get("tracking_id")

            if object_name not in self.supported_objects:
                continue

            if tracking_id is None:
                continue

            key = (object_name, tracking_id)

            active_ids.add(key)

            if key not in self.trackers:

                self.trackers[key] = self.create_tracker(object_name)

                print(
                    f"NEW TRACKED OBJECT: {object_name} "
                    f"| ID: {tracking_id}"
                )

            tracker = self.trackers[key]

            details = self.supported_objects[object_name]

            tracker["missing"] = 0
            tracker["last_seen"] = current_time
            tracker["count"] += 1

            # Require consecutive-frame confirmation.
            if tracker["count"] < self.confirmation_frames:
                continue

            tracker["visible"] = True

            position = item["position"]

            # No need to announce an unchanged position.
            if position == tracker["last_position"]:

                tracker["pending_position"] = None
                self.pending_announcements.pop(key, None)
                continue

            # Confirm a new position over multiple frames.
            if position != tracker["pending_position"]:

                tracker["pending_position"] = position
                continue

            message = self.create_message(
                details["label"],
                position
            )

            # Keep only the latest pending position for
            # this particular tracked object.
            self.pending_announcements[key] = {

                "name": object_name,
                "tracking_id": tracking_id,
                "priority": details["priority"],
                "position": position,
                "message": message,
                "tracker": tracker,
                "created_at": current_time

            }

        # ==================================
        # HANDLE MISSING OBJECTS
        # ==================================

        for key, tracker in list(self.trackers.items()):

            if key not in active_ids:

                tracker["missing"] += 1
                tracker["count"] = 0

                if tracker["missing"] >= self.missing_frame_limit:

                    if tracker["visible"]:

                        print(
                            f"OBJECT NO LONGER VISIBLE: "
                            f"{tracker['name']} | ID: {key[1]}"
                        )

                    self.pending_announcements.pop(key, None)
                    del self.trackers[key]

        # ==================================
        # SEND HIGHEST PRIORITY MESSAGE
        # ==================================

        self.flush_pending_announcements()

    # ======================================
    # STOP VOICE ASSISTANT
    # ======================================

    def stop(self):

        print("Stopping voice assistant...")

        try:

            # Wait for the worker to finish its current
            # announcement before sending shutdown.
            self.process.join(timeout=0.1)

            if self.process.is_alive():

                while True:

                    try:
                        self.speech_queue.put(None, timeout=1)
                        break

                    except queue.Full:
                        continue

                self.process.join(timeout=10)

        except Exception as error:

            print("VOICE SHUTDOWN ERROR:", error)

        if self.process.is_alive():

            self.process.terminate()
            self.process.join()

        self.speech_queue.close()

        print("VOICE ASSISTANT STOPPED!")
