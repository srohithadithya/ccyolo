from __future__ import annotations

import cv2
import numpy as np


def create_synthetic_fruit_scene() -> np.ndarray:
    height, width = 720, 1120
    y = np.linspace(0, 1, height, dtype=np.float32)[:, None, None]
    base = np.array([202, 211, 218], dtype=np.float32)[None, None, :]
    image = np.broadcast_to(base - y * 12, (height, width, 3)).copy()
    random = np.random.default_rng(23)
    grain = random.normal(0, 1.8, (height, width, 1)).astype(np.float32)
    image = np.clip(image + grain, 0, 255).astype(np.uint8)

    centers = [145, 420, 695, 970]
    for index, center_x in enumerate(centers):
        center_y = 195 + (index % 2) * 12
        shadow = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(shadow, (center_x, center_y + 74), (73, 16), 0, 0, 360, 255, -1)
        image[shadow > 0] = (image[shadow > 0] * 0.66).astype(np.uint8)

        apple_mask = np.zeros((height, width), dtype=np.uint8)
        cv2.ellipse(apple_mask, (center_x, center_y + 4), (65, 66), 0, 0, 360, 255, -1)
        cv2.circle(apple_mask, (center_x - 30, center_y - 19), 43, 255, -1)
        cv2.circle(apple_mask, (center_x + 30, center_y - 19), 43, 255, -1)
        cv2.ellipse(image, (center_x, center_y + 5), (65, 66), 0, 0, 360, (34, 48, 177), -1)
        cv2.circle(image, (center_x - 30, center_y - 19), 43, (38, 53, 190), -1)
        cv2.circle(image, (center_x + 30, center_y - 19), 43, (31, 44, 166), -1)
        cv2.ellipse(image, (center_x - 16, center_y + 17), (25, 40), -18, 0, 360, (42, 59, 205), -1)
        cv2.ellipse(image, (center_x - 21, center_y - 25), (9, 15), -24, 0, 360, (183, 199, 230), -1)
        cv2.line(image, (center_x, center_y - 75), (center_x + 5, center_y - 91), (41, 67, 83), 7)

        orange_x = center_x + 72
        orange_y = 505 + ((index + 1) % 2) * 10
        cv2.ellipse(shadow, (orange_x, orange_y + 69), (68, 15), 0, 0, 360, 255, -1)
        image[shadow > 0] = (image[shadow > 0] * 0.83).astype(np.uint8)
        cv2.circle(image, (orange_x, orange_y), 61, (23, 121, 233), -1)
        cv2.circle(image, (orange_x - 9, orange_y - 11), 48, (25, 142, 247), -1)
        cv2.circle(image, (orange_x - 21, orange_y - 26), 12, (105, 181, 250), -1)
        for speckle_index in range(24):
            angle = speckle_index * 2.399
            radius = 19 + (speckle_index % 5) * 6
            point = (
                int(orange_x + np.cos(angle) * radius),
                int(orange_y + np.sin(angle) * radius),
            )
            cv2.circle(image, point, 1, (12, 103, 207), -1)
        cv2.ellipse(image, (orange_x, orange_y - 61), (9, 4), -15, 0, 360, (34, 102, 47), -1)

    return image


def _mask_for_hsv(hsv: np.ndarray, label: str) -> np.ndarray:
    saturation = hsv[:, :, 1]
    value = hsv[:, :, 2]
    hue = hsv[:, :, 0]
    if label == "Orange":
        selected = (hue >= 7) & (hue <= 27) & (saturation >= 105) & (value >= 70)
    else:
        red = ((hue <= 10) | (hue >= 170)) & (saturation >= 75) & (value >= 45)
        green = (hue >= 34) & (hue <= 88) & (saturation >= 65) & (value >= 45)
        selected = red | green
    return selected.astype(np.uint8) * 255


def _regions_from_mask(image: np.ndarray, mask: np.ndarray, label: str) -> list[dict[str, object]]:
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    large_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, large_kernel)

    distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    peak_threshold = max(8.0, float(distance.max()) * 0.42)
    peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
    local_maximum = cv2.dilate(distance, peak_kernel)
    peak_candidates = (
        (distance >= local_maximum - 1e-3) & (distance >= peak_threshold)
    ).astype(np.uint8)
    peak_count, peak_labels = cv2.connectedComponents(peak_candidates)
    peaks = []
    for peak_id in range(1, peak_count):
        ys, xs = np.where(peak_labels == peak_id)
        if len(xs):
            peaks.append((float(distance[ys, xs].max()), float(xs.mean()), float(ys.mean())))

    peaks.sort(reverse=True)
    selected_peaks: list[tuple[float, float, float]] = []
    for radius, center_x, center_y in peaks:
        if any(
            np.hypot(center_x - other_x, center_y - other_y)
            < 0.75 * min(radius, other_radius)
            for other_radius, other_x, other_y in selected_peaks
        ):
            continue
        selected_peaks.append((radius, center_x, center_y))

    sure_foreground = np.zeros(mask.shape, dtype=np.uint8)
    for radius, center_x, center_y in selected_peaks:
        cv2.circle(
            sure_foreground,
            (round(center_x), round(center_y)),
            max(3, round(radius * 0.28)),
            255,
            -1,
        )
    seed_count, seeds = cv2.connectedComponents(sure_foreground)
    if seed_count <= 1:
        return []

    markers = seeds + 1
    markers[mask == 0] = 1
    unknown = cv2.subtract(mask, sure_foreground)
    markers[unknown > 0] = 0
    markers = cv2.watershed(image.copy(), markers)

    image_area = image.shape[0] * image.shape[1]
    minimum_area = max(850, image_area * 0.001)
    regions: list[dict[str, object]] = []
    for marker_id in range(2, seed_count + 1):
        region = ((markers == marker_id) & (mask > 0)).astype(np.uint8) * 255
        contours, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            continue
        contour = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(contour)
        if area < minimum_area:
            continue
        x, y, width, height = cv2.boundingRect(contour)
        aspect = width / max(height, 1)
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * np.pi * area / max(perimeter * perimeter, 1)
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / max(hull_area, 1)
        if not 0.58 <= aspect <= 1.48 or circularity < 0.48 or solidity < 0.72:
            continue
        shape_score = max(0.0, 1 - abs(1 - aspect))
        score = min(0.99, 0.45 + circularity * 0.25 + solidity * 0.2 + shape_score * 0.1)
        regions.append(
            {
                "label": label,
                "description": f"{label.lower()} color, compact rounded region",
                "x": int(x),
                "y": int(y),
                "width": int(width),
                "height": int(height),
                "score": round(float(score), 2),
            }
        )
    return regions


def detect_classical_instances(image: np.ndarray) -> list[dict[str, object]]:
    if image is None or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected a decoded color image.")
    height, width = image.shape[:2]
    if height < 80 or width < 80:
        raise ValueError("Image is too small; use an image at least 80 by 80 pixels.")

    scale = min(1.0, 1280 / max(height, width))
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(cv2.GaussianBlur(image, (5, 5), 0), cv2.COLOR_BGR2HSV)
    detections = []
    for label in ("Apple", "Orange"):
        mask = _mask_for_hsv(hsv, label)
        detections.extend(_regions_from_mask(image, mask, label))

    if scale < 1:
        for detection in detections:
            for key in ("x", "y", "width", "height"):
                detection[key] = int(round(int(detection[key]) / scale))
    detections.sort(key=lambda item: (int(item["y"]), int(item["x"])))
    for index, detection in enumerate(detections, start=1):
        detection["id"] = index
    return detections