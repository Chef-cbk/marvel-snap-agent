from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


MIN_DIGIT_AREA_FRACTION = 0.016
MIN_WHITE_BRIGHTNESS = 180
MIN_GREEN_CONTRAST = 60
MIN_HIGHLIGHT_CONTRAST = 20


def glyph(image: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    white = np.clip(hsv[:, :, 2] - 0.85 * hsv[:, :, 1] - 85, 0, 170)
    return cv2.resize(white, (32, 32), interpolation=cv2.INTER_LINEAR)


def gold_power_ink(image: np.ndarray, *, allow_partial: bool = False) -> np.ndarray | None:
    """Distinguish warm yellow lettering from white text and the orange border."""
    ink = cv2.inRange(image, (140, 185, 220), (255, 255, 255))
    # A clipped badge may retain just one narrow stroke. Only use the lower
    # area limit from number_glyphs when deciding whether to skip cropped OCR.
    min_area = MIN_DIGIT_AREA_FRACTION if allow_partial else 0.04
    if cv2.countNonZero(ink) < min_area * ink.size:
        return None
    blue, green, red, _ = cv2.mean(image, mask=ink)
    return ink if green >= 225 and green - blue >= 40 and red - blue >= 48 else None


def green_power_ink(image: np.ndarray) -> np.ndarray | None:
    """Require at least one digit's worth of green contrast before blocking a cropped retry."""
    blue, green, red = cv2.split(image)
    ink = cv2.subtract(green, cv2.max(red, blue))
    return ink if np.count_nonzero(ink > MIN_GREEN_CONTRAST) >= MIN_DIGIT_AREA_FRACTION * ink.size else None


def white_power_ink(image: np.ndarray) -> np.ndarray:
    return cv2.inRange(image, (MIN_WHITE_BRIGHTNESS + 1,) * 3, (255, 255, 255))


def has_white_power_ink(image: np.ndarray) -> bool:
    ink = white_power_ink(image)
    return cv2.countNonZero(ink) >= MIN_DIGIT_AREA_FRACTION * ink.size


def center_gold_ink(image: np.ndarray) -> np.ndarray:
    """Keep potential signs beside a white numeral, excluding art above and below it."""
    mid, margin = len(image) // 2, image.shape[1] // 5
    ink = cv2.inRange(image, (140, 185, 220), (255, 255, 255))
    ink[:mid - margin] = 0
    ink[mid + margin + 1:] = 0
    return ink


def has_flat_side(image: np.ndarray) -> bool:
    """A solid cover can mimic the orange background of a single digit."""
    dx = image.shape[1] // 4
    return dx > 0 and any(np.ptp(side, axis=(0, 1)).max() < 20 for side in (image[:, :dx], image[:, -dx:]))


def centered_on_shield(
    image: np.ndarray, ink: np.ndarray, *, x_tolerance: float = 0.1, allow_pink: bool = False,
) -> bool:
    """A lone numeral must have visible shield background on both sides."""
    y, x = (round(float(axis.mean())) for axis in np.nonzero(ink))
    width = image.shape[1]
    dx, dy = min(width // 3, x, width - 1 - x), width // 5
    if abs(x - width / 2) > width * x_tolerance or y < dy or y + dy >= image.shape[0]:
        return False
    area = image[y - dy:y + dy + 1, x - dx:x + dx + 1]
    hsv = cv2.cvtColor(area, cv2.COLOR_BGR2HSV)
    shield = cv2.inRange(hsv, (5, 96, 70), (34, 255, 255))
    if allow_pink:
        # A purple overlay can tint the shield pink. Require some actual
        # orange on both sides before counting the tinted background.
        if any(cv2.countNonZero(side) < 0.10 * side.size for side in (shield[:, :dx], shield[:, dx + 1:])):
            return False
        shield |= cv2.inRange(hsv, (135, 96, 70), (179, 255, 255))
        shield |= cv2.inRange(hsv, (0, 96, 70), (4, 255, 255))
    return all(cv2.countNonZero(side) >= 0.55 * side.size for side in (shield[:, :dx], shield[:, dx + 1:]))


def centered_between_rims(shield: np.ndarray, mask: np.ndarray, *, white: bool = False) -> bool:
    """Check a possible fragment of a pair against the actual shield edges."""
    count, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count < 2:
        return False
    component = 1 + stats[1:, cv2.CC_STAT_AREA].argmax()
    x, y = centers[component]
    width = shield.shape[1]
    dy = width // 6
    if round(y) < dy or round(y) + dy >= shield.shape[0]:
        return False
    band = shield[round(y) - dy:round(y) + dy + 1]
    # The pale gold rim stays visible on both sides of a lone numeral.
    edges = np.nonzero(cv2.inRange(band, (75, 155, 210), (225, 255, 255)))[1]
    # The outline of a white 1 can also be pale gold. Look beyond the
    # outline and require a full shield's span between the two rims.
    if white:
        edges = edges[np.abs(edges - x) >= width / 5]
    elif np.any(np.abs(edges - x) < width / 5):
        # A highlight touching a green numeral may cover the adjacent digit.
        return False
    left, right = edges[edges < x], edges[edges > x]
    if not left.size or not right.size:
        return False
    left_edge, right_edge = np.median(left), np.median(right)
    if white and right_edge - left_edge < width / 2:
        return False
    # A solid cover over part of a 3 can leave a stroke shaped like a 1.
    # A rim cannot fill most of either side of the band.
    if left.size > len(band) * x / 2 or right.size > len(band) * (width - x) / 2:
        return False
    # The 1 in a pair is narrower than a standalone 1. Cap the allowance for a broad 0.
    tolerance = min(stats[component, cv2.CC_STAT_WIDTH] / 3, 0.07 * width)
    return abs(x - (left_edge + right_edge) / 2) <= tolerance


def ally_power_ink(image: np.ndarray) -> np.ndarray:
    """Keep white, buffed green and reduced red lettering on an orange shield."""
    blue, green, red = cv2.split(image.astype(np.float32))
    white = (np.minimum(np.minimum(blue, green), red) - 115) * 2.2
    buffed = (green - red - 15) * 2.3
    reduced = (red - 2 * green - 38) * 2.8
    return np.clip(np.maximum.reduce([white, buffed, reduced]), 0, 255).astype(np.uint8)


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


def loop_candidate(features: np.ndarray) -> int | None:
    """Disambiguate similar 0, 5, 6 and 8 shapes. A template match is still required."""
    center = features[4:-4, 4:-4]
    mask = (center > 0.52 * center.max()).astype(np.uint8)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return None
    holes = [
        (parent, cv2.boundingRect(contour)[3])
        for contour, (_, _, _, parent) in zip(contours, hierarchy[0])
        if parent >= 0 and cv2.contourArea(contour) >= 5
    ]
    if not holes:
        return 5
    if len(holes) == 1:
        return 0 if holes[0][1] >= 10 else 6
    # Both holes must belong to the same digit, with no other tall digit alongside it.
    if len(holes) == 2 and holes[0][0] == holes[1][0] and not any(
        i != holes[0][0] and parent < 0 and cv2.boundingRect(contour)[3] >= 10
        for i, (contour, (_, _, _, parent)) in enumerate(zip(contours, hierarchy[0]))
    ):
        return 8
    return None


def lane_glyphs(image: np.ndarray, *, strict: bool = False) -> tuple[bool, list[np.ndarray]] | None:
    if image.size == 0:
        return None
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    # Keep pale text and exclude the orange or gold shield around it.
    saturation, brightness = (55, 180) if strict else (70, 142)
    mask = ((hsv[:, :, 1] < saturation) & (hsv[:, :, 2] - 0.85 * hsv[:, :, 1] > brightness)).astype(np.uint8)
    return number_glyphs(mask)


def number_glyphs(
    mask: np.ndarray, *, power_shield: np.ndarray | None = None,
) -> tuple[bool, list[np.ndarray]] | None:
    height, width = mask.shape
    _, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    digits = []
    signs = []
    for component, ((x, y, size_x, size_y, area), (cx, cy)) in enumerate(zip(stats[1:], centroids[1:]), start=1):
        if not (0.08 * width <= cx <= 0.92 * width and 0.24 * height < cy < 0.76 * height):
            continue
        if 0.27 * height <= size_y <= 0.60 * height and area >= MIN_DIGIT_AREA_FRACTION * height * width:
            if x <= 1 or x + size_x >= width - 1 or size_x > size_y:
                return None
            patch = (labels[y:y + size_y, x:x + size_x] == component).astype(np.float32)
            digits.append((x, cv2.resize(patch, (16, 20), interpolation=cv2.INTER_AREA), component))
        elif 0.05 * height <= size_y <= 0.12 * height and size_x >= 2 * size_y and area >= 8:
            signs.append((x + size_x, cy))

    if not 1 <= len(digits) <= 3:
        return None
    digits.sort(key=lambda item: item[0])
    left, _, first = digits[0]
    if power_shield is not None and len(digits) == 1:
        # Glowing art can form a short line above or below the numeral.
        # A minus sits beside the middle half of the digit.
        _, top, _, digit_height, _ = stats[first]
        middle = top + digit_height / 2
        negative = any(right <= left and abs(cy - middle) <= digit_height / 4 for right, cy in signs)
        # Check the digit itself, excluding unrelated bright pixels in the crop.
        # A tilted card can shift it by up to a quarter of the badge width.
        if not negative and not centered_on_shield(power_shield, labels == first, x_tolerance=0.25):
            return None
    else:
        negative = any(right <= left for right, _ in signs)
    return negative, [patch for _, patch, _ in digits]


def energy_pair(image: np.ndarray) -> list[np.ndarray] | None:
    """Separate the two slanted digits before matching a single Energy glyph."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
    mask = (hsv[:, :, 2] - 0.85 * hsv[:, :, 1] > 145).astype(np.uint8)
    # A standalone 39 px crop can leave only one blank column beside the 0.
    parts = number_glyphs(np.pad(mask, ((0, 0), (2, 2))))
    return parts[1] if parts and not parts[0] and len(parts[1]) == 2 else None


def isolated_white_digit(image: np.ndarray, *, gold_ink: np.ndarray | None = None) -> bool:
    """Check the full badge at native resolution so a faint edge stroke survives."""
    height, width = image.shape[:2]
    if height < width or has_flat_side(image):
        return False
    ink = white_power_ink(image)
    if gold_ink is not None:
        # Keep a gold minus or leading 1 even if it disappears in the white mask.
        ink |= gold_ink
    count, labels, stats, centers = cv2.connectedComponentsWithStats(ink, connectivity=8)
    if count < 2:
        return False
    # Include components touching the left edge, where a minus or thin 1 may sit.
    # Ignore highlights in the extra vertical padding around the square badge.
    in_band = np.abs(centers[1:, 1] - height / 2) < width / 4
    large = stats[1:, cv2.CC_STAT_AREA] >= MIN_DIGIT_AREA_FRACTION * width**2
    dash = (
        (centers[1:, 0] < width / 2)
        & (stats[1:, cv2.CC_STAT_WIDTH] >= 3)
        & (stats[1:, cv2.CC_STAT_HEIGHT] <= 0.12 * width)
    )
    if gold_ink is not None:
        # A bright rim can add separate arcs above and below the numeral.
        # A second digit or minus sits alongside its middle half.
        main = 1 + (stats[1:, cv2.CC_STAT_AREA] * in_band).argmax()
        in_band &= np.abs(centers[1:, 1] - centers[main, 1]) <= stats[main, cv2.CC_STAT_HEIGHT] / 4
        # The right rim can form a narrow vertical gold stroke. Preserve the
        # left edge (a possible sign) and any white or wider second digit.
        rim = (stats[1:, cv2.CC_STAT_LEFT] >= width - 2) & (stats[1:, cv2.CC_STAT_WIDTH] <= 2)
        if rim.any() and not np.any(white_power_ink(image[:, -2:])):
            in_band &= ~rim
    strokes = np.flatnonzero(in_band & (large | dash)) + 1
    if len(strokes) != 1:
        return False
    x, _, w, h, _ = stats[strokes[0]]
    if x <= 1 or x + w >= width - 1 or w > h or not 0.27 * width <= h <= 0.60 * width:
        return False
    digit = labels == strokes[0]
    # Reject warm pixels on the stroke itself, even if its outline matches.
    if gold_ink is not None and np.any(np.ptp(image[digit], axis=1) > 20):
        return False
    return centered_on_shield(image, digit, x_tolerance=0.25, allow_pink=gold_ink is None)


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
            self.energy_digits = (
                (saved["energy_digit_labels"], saved["energy_digit_glyphs"]) if "energy_digit_labels" in saved else None
            )
            self.ally_power = (
                list(zip(saved["ally_power_labels"], saved["ally_power_glyphs"], strict=True))
                if "ally_power_labels" in saved else []
            )
        self.lane_digit_holes = [] if self.lane_digits is None else [digit_holes(digit) for digit in self.lane_digits[1]]
        self.energy_digit_holes = [] if self.energy_digits is None else [digit_holes(d) for d in self.energy_digits[1]]

    def read_ally_shield(self, image: np.ndarray, hsv: np.ndarray, x: int, y: int) -> int | None:
        # Overlapping nameplates can split a digit or connect it to the card art.
        # Compare the whole number and verify the shield at the matched position.
        region = image[y - 15:y + 15, x - 18:x + 18]
        if not self.ally_power or region.shape[:2] != (30, 36):
            return None
        ink = ally_power_ink(region)
        scores: dict[int, tuple[float, tuple[int, int]]] = {}
        for label, template in self.ally_power:
            label = int(label)
            result = cv2.matchTemplate(ink, template, cv2.TM_CCOEFF_NORMED)
            _, score, _, position = cv2.minMaxLoc(result)
            if label not in scores or score > scores[label][0]:
                scores[label] = score, position
        if len(scores) < 2:
            return None
        best, second, *_ = sorted(scores, key=lambda label: scores[label][0], reverse=True)
        score, (dx, dy) = scores[best]
        if score < 0.88 or score - scores[second][0] < 0.06:
            return None
        # The 20 x 14 template can move eight pixels from the expected center.
        cx, cy = x + dx - 8, y + dy - 8
        shield = cv2.inRange(hsv[cy - 8:cy + 9, cx - 9:cx + 10], (6, 104, 112), (28, 255, 255))
        return best if cv2.countNonZero(shield) / shield.size >= 0.40 else None

    def read_lane_score(self, image: np.ndarray, *, wider: np.ndarray | None = None) -> int | None:
        if self.lane_digits is None:
            return None
        glyphs = lane_glyphs(image)
        value = self._lane_value(*glyphs) if glyphs else None
        if value is not None or wider is None:
            return value
        # Recover clipped numerals and remove bright shield edges. A retry
        # must preserve the sign and digit count when both were visible.
        retry = lane_glyphs(wider, strict=True)
        if retry is None or (glyphs and (retry[0] != glyphs[0] or len(retry[1]) != len(glyphs[1]))):
            return None
        return self._lane_value(*retry)

    def _lane_value(self, negative: bool, digits: list[np.ndarray]) -> int | None:
        assert self.lane_digits is not None
        return self._digit_value(negative, digits, self.lane_digits, self.lane_digit_holes)

    @staticmethod
    def _digit_value(negative: bool, digits: list[np.ndarray], references: tuple[np.ndarray, np.ndarray],
                     reference_holes: list[tuple[str, ...]]) -> int | None:
        labels, samples = references
        result = 0
        for digit in digits:
            errors = np.abs(samples - digit).mean(axis=(1, 2))
            # Location of enclosed holes separates otherwise similar glyphs such as 0, 6 and 9.
            holes = digit_holes(digit)
            errors[np.array([sample_holes != holes for sample_holes in reference_holes])] = np.inf
            closest = int(errors.argmin())
            value = int(labels[closest])
            alternatives = errors[labels != value]
            if not len(alternatives) or errors[closest] > 0.18 or alternatives.min() - errors[closest] < 0.045:
                return None
            result = 10 * result + value
        return -result if negative else result

    def _gold_power(self, image: np.ndarray, ink: np.ndarray, *, full_badge: bool) -> int | None:
        """Read the warm yellow digits on a glowing or dimmed Power shield."""
        # The smallest digits are only eight pixels high. Separate their strokes
        # before thresholding and reuse the calibrated lane digit shapes.
        enlarged = cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)

        def read_at(threshold: int) -> tuple[int, int | None]:
            mask = cv2.inRange(enlarged, (threshold, 185, 220), (255, 255, 255))
            parts = number_glyphs(mask)
            if not parts or parts[0] or len(parts[1]) > 2:
                return 0, None
            return len(parts[1]), self._lane_value(*parts)

        pairs = []
        singles = []
        saw_pair = False
        for threshold in range(140, 181, 10):
            count, value = read_at(threshold)
            if count == 2:
                saw_pair = True
                if value is not None:
                    pairs.append((threshold, value))
            elif count == 1 and value is not None:
                singles.append(value)

        # A thin leading 1 can disappear at higher thresholds. Never treat a
        # surviving units digit as the whole number when a pair was visible.
        if saw_pair:
            if not pairs:
                return None
            anchor, expected = pairs[0]
            # The rim can merge with the units digit just before the tens digit
            # fades. Check both half steps around an isolated reading.
            if len(pairs) == 1:
                for threshold in (anchor - 5, anchor + 5):
                    if 140 < threshold < 180:
                        count, value = read_at(threshold)
                        if count == 2 and value is not None:
                            pairs.append((threshold, value))
            if len(pairs) < 2 or any(value != expected for _, value in pairs):
                return None
            return expected if 10 <= expected <= 40 else None
        if not full_badge or len(singles) < 4 or len(set(singles)) != 1:
            return None
        # A fragment of the hidden tens digit can pull the ink's center
        # toward the middle of the shield while the units digit stays intact.
        if centered_on_shield(image, ink):
            _, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
            if stats[1:, cv2.CC_STAT_AREA].max() >= 0.90 * cv2.countNonZero(ink):
                return singles[0]
        # A bright rim can skew the center of an otherwise clear white digit.
        # Require agreement with the independent brightness thresholds.
        if (green_power_ink(image) is None and isolated_white_digit(image, gold_ink=ink)
                and self._retry_power(image) == singles[0]):
            return singles[0]
        return None

    def _retry_power(self, wider: np.ndarray, *, green_only: bool = False) -> int | None:
        # Keep the extra horizontal padding for tilted cards. A square crop
        # preserves the expected digit height even for an eight-pixel numeral.
        height, width = wider.shape[:2]
        if height < width or not width:
            return None
        top = (height - width) // 2
        shield = cv2.resize(wider[top:top + width], None, fx=4, fy=4, interpolation=cv2.INTER_CUBIC)
        blue, green, red = cv2.split(shield)
        white = cv2.min(blue, cv2.min(green, red))
        buffed = cv2.subtract(green, cv2.max(red, blue))
        singles = []
        pairs = []
        pair_ink = None
        unreadable_green = False
        required = 3
        # Strong green strokes can separate from the artwork only at high contrast.
        for ink, levels in (
            (white, range(MIN_WHITE_BRIGHTNESS, 240, 10)),
            (buffed, range(MIN_GREEN_CONTRAST, 130, 10)),
            (green, range(190, 231, 5)),
        ):
            if (green_only and ink is white) or ink.max() <= levels.start:
                continue
            if ink is green:
                # Glare can turn part of a bright green stroke yellow.
                if not unreadable_green or pair_ink is not None or len(singles) >= required:
                    break
                highlighted = (green > 230) & (buffed > MIN_HIGHLIGHT_CONTRAST) & (buffed <= MIN_GREEN_CONTRAST)
                if not highlighted.any():
                    break
                # Earlier votes can veto this retry, but the brightness pass
                # must produce three matching readings on its own.
                required += len(singles)
            for threshold in levels:
                mask = (ink > threshold).astype(np.uint8)
                if ink is green:
                    mask &= buffed > MIN_HIGHLIGHT_CONTRAST
                parts = number_glyphs(mask, power_shield=shield)
                if not parts:
                    continue
                # A second digit or sign can disappear as the threshold rises.
                pair = len(parts[1]) == 2
                if parts[0] or len(parts[1]) > 2:
                    return None
                # Never combine white and green votes to complete a pair.
                if pair:
                    if ink is green or (pair_ink is not None and pair_ink is not ink):
                        return None
                    pair_ink = ink
                elif pair_ink is not None:
                    continue
                value = self._lane_value(*parts)
                if value is None:
                    unreadable_green |= ink is buffed
                    continue
                if pair:
                    if not 10 <= value <= 40:
                        return None
                    pairs.append(value)
                    continue
                if value == 1 or (value == 0 and ink is not white):
                    if not centered_between_rims(shield, mask, white=ink is white):
                        continue
                if ink is buffed and value == 8:
                    # Faint green pixels can close the upper gap of a small 6.
                    # Discard that vote without counting the retry as another 6.
                    bright = number_glyphs(mask & (green >= 190))
                    if bright and not bright[0] and len(bright[1]) == 1 and self._lane_value(*bright) == 6:
                        continue
                singles.append(value)
        readings = pairs if pair_ink is not None else singles
        return readings[0] if len(readings) >= required and len(set(readings)) == 1 else None

    def read(self, image: np.ndarray, name: str, *, wider: np.ndarray | None = None) -> int | None:
        if image.size == 0:
            return None
        shield = image if wider is None else wider
        if name == "energy":
            pair = energy_pair(shield)
            if pair:
                # A 10 can match a translated 0. Never retry a pair as a single digit.
                if self.energy_digits is None:
                    return None
                value = self._digit_value(False, pair, self.energy_digits, self.energy_digit_holes)
                return value if value is not None and 10 <= value <= 30 else None
        if name == "power" and self.lane_digits is not None:
            # A buff can turn both digits green. The white template then sees only the frame.
            buffed = green_power_ink(shield)
            if wider is None and buffed is not None:
                pair = number_glyphs((buffed > 90).astype(np.uint8))
                if pair and not pair[0] and len(pair[1]) == 2:
                    value = self._lane_value(*pair)
                    if value is not None and 10 <= value <= 40:
                        return value
            # Don't fall back to a single white digit on a partially hidden gold number.
            ink = gold_power_ink(shield)
            if ink is not None:
                value = self._gold_power(shield, ink, full_badge=wider is not None)
                if value is not None or wider is None:
                    return value
                if buffed is None:
                    # Bright art below the shield can tint the padded crop gold.
                    # Keep possible signs and leading digits beside the numeral.
                    if gold_power_ink(image, allow_partial=True) is not None:
                        return None
                    if not isolated_white_digit(wider, gold_ink=center_gold_ink(wider)):
                        return None
                    white = self._retry_power(wider)
                    return white if white is not None and 0 <= white <= 9 else None
                # Bright shield edges can look gold even when the numeral is green.
                # A yellow highlight can still have a stronger green channel.
                # Keep the veto for actual gold in the central third.
                dy, dx = ink.shape[0] // 3, ink.shape[1] // 3
                center = np.s_[dy:-dy, dx:-dx]
                strokes = np.count_nonzero(buffed[center] > MIN_GREEN_CONTRAST)
                gold = (ink[center] > 0) & (buffed[center] <= MIN_HIGHLIGHT_CONTRAST)
                if gold.any() or strokes < MIN_DIGIT_AREA_FRACTION * ink.size:
                    return None
                return self._retry_power(wider, green_only=True)
            if wider is not None and buffed is not None:
                return self._retry_power(wider)
            if wider is None and buffed is None and has_white_power_ink(image):
                value = self._retry_power(image)
                if value is not None and value >= 10:
                    return value
                # At the frame edge there is no wider view to check for a
                # hidden tens digit. A flat strip can mimic the orange shield.
                if has_flat_side(image):
                    return None
        features = cost_glyph(image) if name == "cost" else glyph(image)
        loops = loop_candidate(features) if name in ("cost", "power") else None
        scores: dict[int, float] = {}
        for value, template in self.samples[name]:
            if name == "cost" and value in (0, 5, 6, 8) and value != loops:
                continue
            correlation = cv2.matchTemplate(features, template[5:-5, 5:-5], cv2.TM_CCOEFF_NORMED)
            label = int(value)
            scores[label] = max(scores.get(label, 0), float(correlation.max()))
        # A tilted 8 can match the outline of 0 even with both loops intact.
        # Check for a sign or second digit before trusting either reading.
        bright_power = name == "power" and features.max() >= 150
        if bright_power and loops == 8:
            # A tight crop may not include both sides of the shield.
            if scores.get(8, 0) >= 0.75:
                return 8 if wider is None or isolated_white_digit(wider) else None
            # A weak template needs confirmation at multiple brightness levels.
            if self.lane_digits is not None and isolated_white_digit(shield) and self._retry_power(shield) == 8:
                return 8
            return None
        if len(scores) < 2:
            return None
        best, runner_up, *_ = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        if best[1] >= 0.87 and best[1] - runner_up[1] >= 0.055:
            # A second tall stroke makes the loop count ambiguous.
            if bright_power and best[0] == 0 and loops is None and not isolated_white_digit(shield):
                return None
            # A central template alone cannot rule out -1, 11, -6 or 16.
            if name == "power" and best[0] in (1, 6) and self.lane_digits is not None:
                gold = center_gold_ink(shield) if best[0] == 1 else None
                return best[0] if isolated_white_digit(shield, gold_ink=gold) else None
            # A partially hidden white 12 can match a whole 2. Require the
            # same shield and digit checks as the enlarged reading.
            if (name == "power" and best[0] == 2 and wider is not None
                    and self.lane_digits is not None and has_white_power_ink(wider)):
                return self._retry_power(wider)
            return best[0]
        if name == "power" and wider is not None and self.lane_digits is not None:
            return self._retry_power(wider)
        return None
