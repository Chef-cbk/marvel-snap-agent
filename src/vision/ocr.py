from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
import logging
from pathlib import Path
from time import monotonic

import cv2
import numpy as np
import objc
import Vision
from Foundation import NSData

from src.core.effects import LOCATIONS


class VisionUnavailable(RuntimeError):
    pass


def _vision_text(image: np.ndarray, scale: int) -> list[str]:
    if scale != 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    image = cv2.copyMakeBorder(image, 14, 14, 16, 16, cv2.BORDER_CONSTANT)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        return []
    with objc.autorelease_pool():
        data = NSData.dataWithBytes_length_(encoded.tobytes(), encoded.size)
        request = Vision.VNRecognizeTextRequest.alloc().init()
        request.setRecognitionLanguages_(["en-US"])
        request.setUsesLanguageCorrection_(False)
        handler = Vision.VNImageRequestHandler.alloc().initWithData_options_(data, {})
        succeeded, error = handler.performRequests_error_([request], None)
        if not succeeded:
            reason = error if error is not None else "request returned false without an error description"
            raise VisionUnavailable(f"macOS Vision OCR failed: {reason}")
        lines = []
        for observation in request.results():
            candidates = observation.topCandidates_(1)
            if candidates:
                lines.append(str(candidates[0].string()).strip().upper())
        return lines


_native_only = ContextVar("native_only", default=False)
_retry_at = 0.0


@contextmanager
def require_vision() -> Iterator[None]:
    """Keep live input dependent on a working native OCR service."""
    token = _native_only.set(True)
    try:
        yield
    finally:
        _native_only.reset(token)


def read_text(image: np.ndarray, scale: int = 2, *,
              fallback: Callable[[np.ndarray], list[str]] | None = None) -> list[str]:
    global _retry_at
    if image.size == 0:
        return []
    if _native_only.get():
        return _vision_text(image, scale)
    if monotonic() >= _retry_at:
        try:
            return _vision_text(image, scale)
        except VisionUnavailable as exc:
            # Avoid a failing native request for every card and badge in a replay.
            _retry_at = monotonic() + 30
            logging.getLogger(__name__).warning("%s. Using limited offline label recognition.", exc)
    return fallback(image) if fallback is not None else []


@cache
def _labels() -> dict[str, np.ndarray]:
    with np.load(Path(__file__).resolve().parents[2] / "config/ocr_labels.npz", allow_pickle=False) as saved:
        return dict(saved)


def _ink(image: np.ndarray) -> np.ndarray:
    # White lettering stays bright in all channels even over the colored button glow.
    light = image[:, :, :3].min(axis=2).astype(np.float32)
    return np.clip((light - 95) * 1.65, 0, 255).astype(np.uint8)


def _score(ink: np.ndarray, label: str) -> float:
    template = _labels()[label]
    if ink.shape[0] < template.shape[0] or ink.shape[1] < template.shape[1]:
        return 0.0
    return float(cv2.matchTemplate(ink, template, cv2.TM_CCOEFF_NORMED).max())


def _match(ink: np.ndarray, prefix: str, threshold: float, margin: float) -> str | None:
    ranked = sorted(
        ((_score(ink, key), key.removeprefix(prefix)) for key in _labels() if key.startswith(prefix)),
        reverse=True,
    )
    score, label = ranked[0]
    return label if score >= threshold and score - ranked[1][0] >= margin else None


def end_turn_text(image: np.ndarray) -> list[str]:
    ink = _ink(cv2.resize(image, (143, 76), interpolation=cv2.INTER_AREA))
    if _score(ink[:37], "end_turn") < 0.90:
        return []
    if _score(ink[30:], "final_turn") >= 0.90:
        return ["END TURN", "FINAL TURN"]
    # A resampled fraction can lose contrast. Check the small denominator
    # separately so the larger first digit cannot decide the whole fraction.
    denominator = ink[33:63, 72:96]
    six = max(_score(denominator, key) for key in ("six_narrow", "six_wide"))
    seven = max(_score(denominator, key) for key in ("seven_1", "seven_3"))
    if max(six, seven) < 0.88 or abs(six - seven) < 0.04:
        return ["END TURN"]
    total = 7 if seven > six else 6
    turn = _match(ink[30:], "turn7_" if total == 7 else "turn_", 0.91, 0.04)
    return ["END TURN", f"{turn}/{total}"] if turn else ["END TURN"]


def retreat_text(image: np.ndarray) -> list[str]:
    ink = _ink(cv2.resize(image, (133, 69), interpolation=cv2.INTER_AREA))
    return ["RETREAT"] if max(_score(ink, key) for key in ("retreat", "retreat_round")) >= 0.90 else []


def location_text(image: np.ndarray) -> list[str]:
    # ScreenReader normalizes panels to the 631 px capture width before cropping.
    ink = _ink(image)
    location = _match(ink[14:46], "name_", 0.88, 0.10)
    if not location:
        return []
    lines = [LOCATIONS[location].name.upper()]
    # Only report a lock when its printed rule is also visible.
    if location == "kyln" and _score(ink[50:], "rule_kyln") >= 0.88:
        lines.append("YOU CAN'T PLAY CARDS HERE AFTER TURN 4.")
    if location == "flooded" and _score(ink[50:], "rule_flooded") >= 0.88:
        lines.append("CARDS CAN'T BE PLAYED HERE.")
    return lines
