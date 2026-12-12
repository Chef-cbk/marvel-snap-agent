from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from src.core.state import RevealedCard
from src.vision.card_identity import CardIdentity, read_card_name


MIN_SHIELD_FRACTION = 0.39
BADGE_Y_OFFSETS = (-10, 10)
BRIGHT_DIGIT_LEVELS = (215, 220, 225, 230)


@dataclass(frozen=True)
class BoardBadge:
    x: int
    y: int
    digits: tuple[np.ndarray, ...]
    negative: bool

    def same_single_digit(self, other: BoardBadge) -> bool:
        return (
            len(self.digits) == len(other.digits) == 1 and self.negative == other.negative
            and abs(self.x - other.x) <= 2 and abs(self.y - other.y) <= 2
        )


def board_badge(
    hsv: np.ndarray, x: int, y: int, *, strict: bool = False, bright_floor: int | None = None,
) -> BoardBadge | None:
    # At the fixed board scale the badge digit is about 10 pixels tall. Face-down
    # cards have no Power shield with a digit inside it.
    left, top = x - 17, y - 19
    patch = hsv[top:y + 20, left:x + 18]
    hue, saturation, value = cv2.split(patch)
    if bright_floor is None:
        white = (saturation < (56 if strict else 78)) & (value >= (190 if strict else 165))
    else:
        # Keep tinted highlights while removing the dim pixels bridging adjacent strokes.
        white = (saturation < 90) & (value >= bright_floor)
    green = (hue >= 43) & (hue <= 84) & (saturation >= 90) & (value >= 158)
    red = ((hue <= 5) | (hue >= 175)) & (saturation >= 170) & (value >= 140)
    # Purple effects tint the shield pink across the HSV hue boundary.
    # Exclude saturated red ink from the shield coverage.
    surround = hsv[y - 25:y + 26, x - 28:x + 29]
    shield_mask = cv2.inRange(surround, (6, 104, 112), (28, 255, 255))
    shield_mask |= cv2.inRange(surround, (0, 104, 112), (5, 169, 255))
    shield_mask |= cv2.inRange(surround, (176, 104, 112), (179, 169, 255))
    # The stricter pass separates a light digit from diagonally touching card effects.
    connectivity = 4 if strict else 8
    mask = (white | green | red).astype(np.uint8)
    _, labels, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=connectivity)
    digits = []
    signs = []
    for index, ((dx, dy, width, height, area), (cx, cy)) in enumerate(zip(stats[1:], centers[1:]), 1):
        mx, my = round(cx) + left, round(cy) + top
        if abs(mx - x) > 14 or abs(my - y) > 12:
            continue
        if 3 <= width <= 9 and 1 <= height <= 3 and width >= 2 * height and area >= 4:
            signs.append((left + dx, my, width))
        if not (3 <= width <= 13 and 6 <= height <= 15 and area >= 8):
            continue
        if dx == 0 or dy == 0 or dx + width >= patch.shape[1] or dy + height >= patch.shape[0]:
            continue
        ox, oy = mx - x + 28, my - y + 25
        shield = shield_mask[oy - 7:oy + 8, ox - 8:ox + 9]
        fraction = cv2.countNonZero(shield) / shield.size
        if fraction < 0.30:
            continue
        ink = (labels[dy:dy + height, dx:dx + width] == index).astype(np.float32)
        digits.append((mx, my, left + dx, fraction, cv2.resize(ink, (16, 20), interpolation=cv2.INTER_AREA)))
    if not digits:
        return None
    anchor = max(digits, key=lambda d: d[3])
    # Keep the full shield requirement for a standalone digit. In a pair the
    # neighboring digit covers part of the shield, especially under a nameplate.
    if anchor[3] < MIN_SHIELD_FRACTION:
        return None
    group = sorted(
        (d for d in digits if abs(d[1] - anchor[1]) <= 2
         and abs(d[0] - anchor[0]) <= (17 if d[3] >= MIN_SHIELD_FRACTION else 9)),
        key=lambda d: d[0],
    )
    if len(group) > 3:
        return None
    negative = any(0 <= group[0][2] - left_edge - width <= 4 and abs(sy - anchor[1]) <= 2
                   for left_edge, sy, width in signs)
    center = round((group[0][0] + group[-1][0]) / 2)
    return BoardBadge(center, anchor[1], tuple(d[4] for d in group), negative)


def board_art_signature(image: np.ndarray, x: int, y: int) -> np.ndarray:
    patch = image[y + 12:y + 50, x - 47:x - 12]
    signature = cv2.resize(patch, (12, 14), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    signature -= signature.mean()
    norm = np.linalg.norm(signature)
    return signature / norm if norm > 0 else signature


def has_tall_hole(digit: np.ndarray) -> bool:
    # A slanted 0 has a single tall opening. The smaller holes in 6 and 8
    # can otherwise give those templates a better pixel match.
    _, _, stats, _ = cv2.connectedComponentsWithStats((digit < 0.5).astype(np.uint8), connectivity=4)
    h, w = digit.shape
    return any(
        x > 0 and y > 0 and x + width < w and y + height < h
        and height >= h * 0.5 and area >= digit.size * 0.1
        for x, y, width, height, area in stats[1:]
    )


class OpponentBoardReader:
    def __init__(self, path: Path) -> None:
        self.identities = CardIdentity(path)
        with np.load(path, allow_pickle=False) as saved:
            self.digit_labels = saved["digit_labels"]
            self.digit_samples = saved["digit_samples"]
        self.tall_holes = np.array([has_tall_hole(sample) for sample in self.digit_samples])

    def power(self, badge: BoardBadge, *, min_margin: float = 0.04) -> int | None:
        value = 0
        for digit in badge.digits:
            errors = np.abs(self.digit_samples - digit).mean(axis=(1, 2))
            errors[self.tall_holes != has_tall_hole(digit)] = np.inf
            best = int(np.argmin(errors))
            label = int(self.digit_labels[best])
            other = errors[self.digit_labels != label]
            if errors[best] > 0.25 or (len(other) and other.min() - errors[best] < min_margin):
                return None
            value = value * 10 + label
        return -value if badge.negative else value

    def read_badge(self, hsv: np.ndarray, x: int, y: int) -> tuple[BoardBadge | None, int | None]:
        badge = board_badge(hsv, x, y)
        power = self.power(badge) if badge is not None else None
        if power is not None:
            return badge, power

        strict_badge = board_badge(hsv, x, y, strict=True)
        if strict_badge is None:
            return badge, None
        strict_power = self.power(strict_badge, min_margin=0.075)
        if badge is None or strict_power is not None:
            return strict_badge, strict_power
        if badge.same_single_digit(strict_badge):
            power = self._read_bright_digit(hsv, x, y, badge)
        return badge, power

    def _read_bright_digit(self, hsv: np.ndarray, x: int, y: int, badge: BoardBadge) -> int | None:
        # Only refine an existing digit. Keep the original artwork anchor and sign.
        readings = {}
        for level in BRIGHT_DIGIT_LEVELS:
            candidate = board_badge(hsv, x, y, strict=True, bright_floor=level)
            if candidate is None or not badge.same_single_digit(candidate):
                continue
            value = self.power(candidate)
            if value is not None:
                # Several thresholds can yield exactly the same mask. Count it once.
                readings[candidate.digits[0].tobytes()] = value
        if len(readings) >= 2 and len(set(readings.values())) == 1:
            return next(iter(readings.values()))
        return None

    def read_lane(
        self, image: np.ndarray, hsv: np.ndarray, slots: list[list[float]],
        read_text: Callable[[np.ndarray, int], list[str]],
    ) -> tuple[RevealedCard, ...]:
        height, width = image.shape[:2]
        cards = []
        for slot, (nx, ny) in enumerate(slots):
            for offset in (0, *BADGE_Y_OFFSETS):
                badge, power = self.read_badge(hsv, round(nx * width), round(ny * height) + offset)
                if badge is None:
                    continue
                x, y = badge.x, badge.y
                signatures = np.stack([
                    board_art_signature(image, x + dx, y + dy)
                    for dx in (0, -4, 4) for dy in (0, -3, 3)
                ])
                # Stacked cards can shift a shield vertically. Outside the normal
                # slot, require a strong art match to reject nearby card effects.
                card_id = self.identities.match_signatures(
                    signatures, min_score=0.90 if offset else 0.80, min_margin=0.20 if offset else 0.11,
                )
                if card_id is None:
                    if offset:
                        continue
                    nameplate = image[y + 54:y + 73, x - 54:x + 6]
                    card_id = read_card_name(read_text(nameplate, 4))
                cards.append(RevealedCard(slot, card_id, power, rechecked_badge=bool(offset)))
                break
        return tuple(cards)
