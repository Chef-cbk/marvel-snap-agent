from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def glyph(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    white = np.clip(hsv[:, :, 2] - 0.85 * hsv[:, :, 1] - 85, 0, 170)
    return cv2.resize(white, (32, 32), interpolation=cv2.INTER_LINEAR)


def cost_glyph(image: np.ndarray) -> np.ndarray:
    # Discounts turn digits green, increases turn them red. Even dimmed digits
    # retain a channel difference against the blue badge and dark outline.
    blue, green, red = cv2.split(image.astype(np.float32))
    height, width = blue.shape
    y, x = np.ogrid[:height, :width]
    distance = np.hypot(y - height // 2, x - width // 2) / min(height, width)
    for ink, other in ((green, red), (red, green)):
        colored = (ink > 90) & (ink - np.maximum(blue, other) > 12)
        if np.count_nonzero(colored & (distance <= 0.25)) >= 7:
            # Exclude artwork and neighboring badges outside the digit.
            contrast = np.maximum(ink - (blue + other) / 2, 0)
            contrast[distance > 0.34] = 0
            return cv2.resize(contrast, (32, 32), interpolation=cv2.INTER_LINEAR)
    return glyph(image)


def cost_loop_candidate(features: np.ndarray) -> int | None:
    """Disambiguate similar 0, 5, 6 and 8 shapes. A template match is still required."""
    center = features[4:-4, 4:-4]
    mask = (center > 0.52 * center.max()).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    heights = [
        cv2.boundingRect(contour)[3]
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0])
        if parent >= 0 and cv2.contourArea(contour) >= 5
    ]
    if not heights:
        return 5
    if len(heights) == 1:
        return 0 if heights[0] >= 10 else 6
    if len(heights) == 2:
        return 8
    return None


def lane_glyphs(image: np.ndarray) -> tuple[bool, list[np.ndarray]] | None:
    if image.size == 0:
        return None
    height, width = image.shape[:2]
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Keep pale text and exclude the orange or gold shield around it.
    mask = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] - 0.85 * hsv[:, :, 1] > 142)).astype(np.uint8)
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    digits = []
    signs = []
    for component, ((x, y, size_x, size_y, area), (cx, cy)) in enumerate(zip(stats[1:], centroids[1:]), start=1):
        if not (0.08 * width <= cx <= 0.92 * width and 0.24 * height < cy < 0.76 * height):
            continue
        if 0.27 * height <= size_y <= 0.60 * height and area >= 0.016 * height * width:
            if x <= 1 or x + size_x >= width - 1 or size_x > size_y:
                return None
            patch = (labels[y:y + size_y, x:x + size_x] == component).astype(np.float32)
            digits.append((x, cv2.resize(patch, (16, 20), interpolation=cv2.INTER_AREA)))
        elif 0.05 * height <= size_y <= 0.12 * height and size_x >= 2 * size_y and area >= 8:
            signs.append(x + size_x)

    if not 1 <= len(digits) <= 3:
        return None
    digits.sort(key=lambda item: item[0])
    negative = any(right <= digits[0][0] for right in signs)
    return negative, [patch for _, patch in digits]


def digit_holes(digit: np.ndarray) -> tuple[str, ...]:
    _, components, stats, centers = cv2.connectedComponentsWithStats((digit < 0.5).astype(np.uint8), connectivity=4)
    border = set(np.concatenate((components[0], components[-1], components[:, 0], components[:, -1])))
    holes = []
    for index, (stat, center) in enumerate(zip(stats[1:], centers[1:]), start=1):
        if index in border or stat[4] < 3:
            continue
        y = center[1] / digit.shape[0]
        if y < 0.36:
            holes.append("upper")
        elif y > 0.59:
            holes.append("lower")
        else:
            holes.append("large_center" if stat[4] >= 0.15 * digit.size else "small_center")
    return tuple(sorted(holes))


class BadgeTemplates:
    """Recognize calibrated numbers using contrast-normalized local features."""

    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as saved:
            self.samples = {
                name: list(zip(saved[f"{name}_labels"], saved[f"{name}_glyphs"]))
                for name in ("cost", "power", "energy", "lane")
            }
            self.lane_digits = (
                (saved["lane_digit_labels"], saved["lane_digit_glyphs"]) if "lane_digit_labels" in saved else None
            )
        self.lane_digit_holes = [] if self.lane_digits is None else [digit_holes(digit) for digit in self.lane_digits[1]]

    def read_lane_score(self, image: np.ndarray) -> int | None:
        glyphs = lane_glyphs(image)
        if self.lane_digits is None or glyphs is None:
            return None
        labels, samples = self.lane_digits
        negative, digits = glyphs
        result = 0
        for digit in digits:
            errors = np.abs(samples - digit).mean(axis=(1, 2))
            # Location of enclosed holes separates otherwise similar glyphs such as 0, 6 and 9.
            holes = digit_holes(digit)
            errors[np.array([sample_holes != holes for sample_holes in self.lane_digit_holes])] = np.inf
            closest = int(errors.argmin())
            value = int(labels[closest])
            alternatives = errors[labels != value]
            if not len(alternatives) or errors[closest] > 0.18 or alternatives.min() - errors[closest] < 0.045:
                return None
            result = 10 * result + value
        return -result if negative else result

    def read(self, image: np.ndarray, name: str) -> int | None:
        if image.size == 0:
            return None
        features = cost_glyph(image) if name == "cost" else glyph(image)
        loop_candidate = cost_loop_candidate(features) if name == "cost" else None
        scores: dict[int, float] = {}
        for value, template in self.samples[name]:
            if name == "cost" and value in (0, 5, 6, 8) and value != loop_candidate:
                continue
            correlation = cv2.matchTemplate(features, template[5:-5, 5:-5], cv2.TM_CCOEFF_NORMED)
            label = int(value)
            scores[label] = max(scores.get(label, 0), float(correlation.max()))
        if len(scores) < 2:
            return None
        best, runner_up, *_ = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if best[1] >= 0.87 and best[1] - runner_up[1] >= 0.055:
            return best[0]
        return None
