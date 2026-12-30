
import cv2
import numpy as np


class ObjectReID:

    def __init__(
        self,
        similarity_threshold=0.75,
        max_missing_frames=300,
        max_samples=8
    ):
        self.similarity_threshold = similarity_threshold
        self.max_missing_frames = max_missing_frames
        self.max_samples = max_samples

        self.object_database = {}
        self.next_object_id = 1
        self.frame_count = 0
        self.assigned_this_frame = set()

    def begin_frame(self):
        self.frame_count += 1
        self.assigned_this_frame.clear()
        self.remove_expired_objects()

    def extract_features(self, image):
        if image is None or image.size == 0:
            return None

        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

        histogram = cv2.calcHist(
            [hsv],
            [0, 1],
            None,
            [32, 32],
            [0, 180, 0, 256]
        )

        cv2.normalize(
            histogram,
            histogram,
            0,
            1,
            cv2.NORM_MINMAX
        )

        return histogram

    def compare_features(self, feature1, feature2):
        if feature1 is None or feature2 is None:
            return 0.0

        similarity = cv2.compareHist(
            feature1,
            feature2,
            cv2.HISTCMP_CORREL
        )

        return float(np.clip(similarity, -1.0, 1.0))

    def remove_expired_objects(self):
        expired_ids = []

        for object_id, data in self.object_database.items():
            missing = self.frame_count - data["last_seen"]

            if missing > self.max_missing_frames:
                expired_ids.append(object_id)

        for object_id in expired_ids:
            del self.object_database[object_id]

    def save_sample(self, data, features):
        samples = data["samples"]

        for existing in samples:
            similarity = self.compare_features(
                features,
                existing
            )

            if similarity >= 0.95:
                return

        samples.append(features)

        if len(samples) > self.max_samples:
            samples.pop(0)

    def update_identity(self, object_id, image):
        if object_id not in self.object_database:
            return False

        features = self.extract_features(image)

        if features is None:
            return False

        data = self.object_database[object_id]

        self.save_sample(data, features)
        data["last_seen"] = self.frame_count

        return True

    def find_best_match(self, object_name, features):
        best_id = None
        best_similarity = -1.0

        for object_id, data in self.object_database.items():

            if data["class"] != object_name:
                continue

            if object_id in self.assigned_this_frame:
                continue

            for stored in data["samples"]:
                similarity = self.compare_features(
                    features,
                    stored
                )

                if similarity > best_similarity:
                    best_similarity = similarity
                    best_id = object_id

        return best_id, best_similarity

    def register_object(self, object_name, features):
        object_id = self.next_object_id
        self.next_object_id += 1

        self.object_database[object_id] = {
            "class": object_name,
            "samples": [features],
            "last_seen": self.frame_count
        }

        self.assigned_this_frame.add(object_id)

        return object_id

    def identify(self, object_name, image):
        features = self.extract_features(image)

        if features is None:
            return None, 0.0, "invalid"

        best_id, similarity = self.find_best_match(
            object_name,
            features
        )

        if (
            best_id is not None
            and similarity >= self.similarity_threshold
        ):
            data = self.object_database[best_id]

            data["last_seen"] = self.frame_count

            self.save_sample(data, features)

            self.assigned_this_frame.add(best_id)

            return best_id, similarity, "matched"

        new_id = self.register_object(
            object_name,
            features
        )

        return new_id, similarity, "new"
