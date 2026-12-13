import unittest

import cv2
import numpy as np

from backend.classical_cv import create_synthetic_fruit_scene, detect_classical_instances


class ClassicalVisionTests(unittest.TestCase):
    def test_color_and_watershed_finds_four_apples_and_four_oranges(self):
        image = create_synthetic_fruit_scene()

        detections = detect_classical_instances(image)

        self.assertEqual(sum(item["label"] == "Apple" for item in detections), 4)
        self.assertEqual(sum(item["label"] == "Orange" for item in detections), 4)
        self.assertEqual([item["id"] for item in detections], list(range(1, 9)))

    def test_detector_accepts_a_jpeg_round_trip(self):
        image = create_synthetic_fruit_scene()
        encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92])[1]
        decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

        detections = detect_classical_instances(decoded)

        self.assertEqual(len(detections), 8)

    def test_watershed_splits_overlapping_same_color_oranges(self):
        image = np.full((420, 560, 3), (205, 215, 222), dtype=np.uint8)
        cv2.circle(image, (205, 210), 66, (24, 132, 235), -1)
        cv2.circle(image, (315, 210), 66, (24, 132, 235), -1)

        detections = detect_classical_instances(image)

        self.assertEqual(sum(item["label"] == "Orange" for item in detections), 2)


if __name__ == "__main__":
    unittest.main()