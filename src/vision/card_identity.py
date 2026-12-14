from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.core.effects import CARD_NAMES, name_key
from src.core.state import HandCard


CARD_NAME_KEYS = {name_key(name): card_id for card_id, name in CARD_NAMES.items()}
NEAR_OFFSETS = (0, -0.009, 0.009), (0, -0.008, 0.008)
WIDE_OFFSETS = (0, -0.006, 0.006, -0.012, 0.012, -0.018, 0.018), (0, -0.006, 0.006, -0.012, 0.012)
FINE_OFFSETS = (0, -0.003, 0.003), (0, -0.003, 0.003, -0.009, 0.009, -0.012, 0.012)
COMPACT_OFFSETS = (0, -0.003, 0.003, -0.006, 0.006), (0, -0.003, -0.006, -0.0075, -0.009, -0.012, -0.015)


def card_art_signature(
    image: np.ndarray, card: HandCard, offset_x: float = 0, offset_y: float = 0, padding_y: float = 0,
) -> np.ndarray | None:
    height, width = image.shape[:2]
    left, top, right, _ = card.bbox_norm
    center, _ = card.center_norm
    span = right - left - 0.028
    # Use the interior artwork. Cost, Power, nameplate and borders change during play.
    region = image[
        round((top + 0.029 + offset_y - padding_y) * height):round((top + 0.072 + offset_y + padding_y) * height),
        round((center - 0.29 * span + offset_x) * width):round((center + 0.29 * span + offset_x) * width),
    ]
    if region.size == 0:
        return None
    pixels = cv2.resize(region, (12, 14), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    pixels -= pixels.mean()
    length = np.linalg.norm(pixels)
    return pixels / length if length > 0 else None


class CardIdentity:
    def __init__(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as saved:
            self.ids = saved["ids"].tolist()
            self.signatures = saved["signatures"]
        self.labels = tuple(dict.fromkeys(self.ids))
        self.indices = {card_id: np.flatnonzero(np.asarray(self.ids) == card_id) for card_id in self.labels}

    def read(self, image: np.ndarray, card: HandCard) -> str | None:
        match = self.match_art(image, card, NEAR_OFFSETS, min_score=0.78, min_margin=0.085)
        if match is not None:
            return match
        # A wider search helps when the badge estimate shifts the artwork crop.
        # Require a clearer lead over other cards when accepting a lower match score.
        match = self.match_art(image, card, WIDE_OFFSETS, min_score=0.74, min_margin=0.22)
        if match is not None:
            return match
        # A smaller hand enlarges the artwork. Check finer alignment at both
        # heights with a higher confidence threshold before relying on name OCR.
        match = self.match_art(image, card, FINE_OFFSETS, min_score=0.85, min_margin=0.22, padding=(0, 0.0055))
        if match is not None:
            return match
        # In crowded hands the artwork shrinks and its center moves up.
        # Trim both edges vertically to keep the nameplate out of the crop.
        return self.match_art(
            image, card, COMPACT_OFFSETS, min_score=0.85, min_margin=0.22, padding=(-0.0055, -0.003, -0.0065),
        )

    def match_art(
        self, image: np.ndarray, card: HandCard,
        offsets: tuple[tuple[float, ...], tuple[float, ...]], *, min_score: float, min_margin: float,
        padding: tuple[float, ...] = (0,),
    ) -> str | None:
        signatures = [
            signature for x in offsets[0] for y in offsets[1] for pad in padding
            if (signature := card_art_signature(image, card, x, y, pad)) is not None
        ]
        if not signatures:
            return None
        return self.match_signatures(np.stack(signatures), min_score=min_score, min_margin=min_margin)

    def match_signatures(self, signatures: np.ndarray, *, min_score: float, min_margin: float) -> str | None:
        scores = (self.signatures @ signatures.T).max(axis=1)
        ranked = sorted(
            ((float(scores[self.indices[card_id]].max()), card_id) for card_id in self.labels),
            reverse=True,
        )
        score, winner = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else 0
        return winner if score >= min_score and score - runner_up >= min_margin else None


def read_card_name(lines: list[str]) -> str | None:
    # Matching the entire name prevents a shorter name from claiming a different card.
    return CARD_NAME_KEYS.get(name_key(" ".join(lines)))
