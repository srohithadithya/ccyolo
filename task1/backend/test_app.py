import time
import unittest
from types import SimpleNamespace

import cv2
import numpy as np

from backend.app import _analyze_frame, _estimate_belt_speed


class TensorValue:
    def __init__(self, value):
        self.value = np.asarray(value)

    def cpu(self):
        return self

    def numpy(self):
        return self.value

    def int(self):
        return TensorValue(self.value.astype(int))

    def tolist(self):
        return self.value.tolist()


class FakeBoxes:
    def __init__(self, center):
        self.xyxy = TensorValue([[center - 20, 100, center + 20, 150]])
        self.cls = TensorValue([0])
        self.conf = TensorValue([0.95])
        self.id = TensorValue([7])

    def __len__(self):
        return 1


class FakeModel:
    def __init__(self, centers):
        self.centers = iter(centers)

    def track(self, frame, **kwargs):
        return [SimpleNamespace(names={0: "parcel"}, boxes=FakeBoxes(next(self.centers)))]


class ConveyorVisionTests(unittest.TestCase):
    def test_optical_flow_recovers_calibrated_belt_speed(self):
        random = np.random.default_rng(42)
        previous = np.zeros((330, 900), dtype=np.uint8)
        previous[231:310, 45:855] = random.integers(
            0, 256, (79, 810), dtype=np.uint8
        )
        transform = np.float32([[1, 0, 5], [0, 1, 0]])
        current = cv2.warpAffine(previous, transform, (900, 330))

        speed, _ = _estimate_belt_speed(previous, current, 0.1)

        self.assertAlmostEqual(speed, 0.25, delta=0.05)

    def test_tracked_parcel_crossing_counts_once_and_has_speed(self):
        frame = np.zeros((330, 900, 3), dtype=np.uint8)
        image_bytes = cv2.imencode(".jpg", frame)[1].tobytes()
        model = FakeModel([680, 700, 700])
        tracks = {}
        counted_ids = set()
        previous_gray = None
        previous_time = time.perf_counter() - 0.1
        belt_speed = 0.0
        total_count = 0
        latest_object_speed = 0.0

        results = []
        for index in range(3):
            if index:
                time.sleep(0.1)
            result = _analyze_frame(
                image_bytes,
                model,
                tracks,
                counted_ids,
                total_count,
                previous_gray,
                previous_time,
                belt_speed,
                latest_object_speed,
            )
            payload, previous_gray, previous_time, belt_speed, total_count, latest_object_speed = result
            results.append(payload)

        self.assertEqual(results[-1]["count"], 1)
        self.assertGreater(results[1]["objectSpeedMps"], 0.2)


if __name__ == "__main__":
    unittest.main()