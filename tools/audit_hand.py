"""Compare hand readings with visual labels, independently of the decision log."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

import cv2
import numpy as np
import yaml

from src.core.state import HandCard
from src.vision.badges import BadgeTemplates
from src.vision.card_identity import CardIdentity
from src.vision.screen_reader import ScreenReader, board_image, crop, read_hand


ROOT = Path(__file__).resolve().parents[1]
LABELS = "hand-labels.jsonl"
ARCHIVE = ROOT / "tests/fixtures" / LABELS


def rows(path: Path) -> list[dict]:
    records = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Expected an object at {path} line {number}")
            records.append(row)
    return records


def known_frames(top: float) -> set[str]:
    hashes = {row["sha256"] for row in rows(ARCHIVE)}
    # The single-frame board replay uses the bundled inspection screenshot.
    sample = board_image(cv2.imread(str(ROOT / "assets/debug_captures/snap_raw.png")))
    hashes.add(hashlib.sha256(crop(sample, (0, top, 1, 1)).tobytes()).hexdigest())
    return hashes


def trace_images(trace: Path) -> list[str]:
    images = sorted(p.name for p in trace.glob("decision-*.png") if re.fullmatch(r"decision-\d+\.png", p.name))
    if not images:
        raise ValueError(f"No hand captures in {trace}")
    log = trace / "decisions.jsonl"
    if log.exists() and sorted(row["evidence"] for row in rows(log)) != images:
        raise ValueError("Hand captures do not match the evidence list in decisions.jsonl")
    return images


def load_frame(path: Path, height: int, top: float, seen: set[str]) -> tuple[np.ndarray, str]:
    hand = cv2.imread(str(path))
    if hand is None or len(hand) != height - round(height * top):
        raise ValueError(f"Missing or incorrectly sized hand capture for height {height} at {path}")
    digest = hashlib.sha256(hand.tobytes()).hexdigest()
    if digest in seen:
        raise ValueError(f"Duplicate or previously used frame at {path}")
    seen.add(digest)
    return cv2.copyMakeBorder(hand, height - len(hand), 0, 0, 0, cv2.BORDER_CONSTANT), digest


def prepare(trace: Path, config: dict, height: int) -> None:
    top = max(0, config["hand"]["band"][1] - 0.04)
    seen = known_frames(top)
    labels = []
    for image in trace_images(trace):
        frame, digest = load_frame(trace / image, height, top, seen)
        hand = read_hand(frame, config, read_numbers=False)
        cards = {str(c.slot_index + 1): ["", None] for c in hand if c.playable}
        labels.append(json.dumps(dict(image=image, sha256=digest, cards=cards)))
    with (trace / LABELS).open("x", encoding="utf-8") as output:
        output.write("\n".join(labels) + "\n")
    print(f"Review all slots and fill in card IDs and Power in {trace / LABELS}")


def compare(expected: dict, hand: tuple[HandCard, ...], image: str) -> Counter:
    if not isinstance(expected, dict):
        raise ValueError(f"Expected a mapping of playable slots at {image}")
    actual = {str(c.slot_index + 1): c for c in hand if c.playable}
    counts = Counter()
    for slot, pair in expected.items():
        if (not re.fullmatch(r"[1-7]", slot) or not isinstance(pair, list) or len(pair) != 2
                or not isinstance(pair[0], str) or not re.fullmatch(r"[a-z0-9_]+", pair[0])
                or type(pair[1]) is not int):
            raise ValueError(f"Expected a card ID and integer Power at {image} slot {slot}")
        card = actual.pop(slot, None)
        values = (card.card_id, card.power) if card else (None, None)
        for field, label, value in zip(("name", "power"), pair, values, strict=True):
            outcome = "correct" if value == label else "wrong"
            if value is None:
                outcome = "unread"
            counts[field, outcome] += 1
            if outcome != "correct":
                print(f"{image} slot {slot} {field} expected {label}, got {value}")
    for slot in actual:
        print(f"{image} slot {slot} unexpected playable badge")
    counts["extra"] = len(actual)
    return counts


def audit(trace: Path | None, reader: ScreenReader, height: int) -> Counter:
    top = max(0, reader.config["hand"]["band"][1] - 0.04)
    if trace is None:
        labels = rows(ARCHIVE)
        trace = ROOT
        seen = set()
        print("Development archive, includes calibration images")
    else:
        labels = rows(trace / LABELS)
        if sorted(row["image"] for row in labels) != trace_images(trace):
            raise ValueError("Expected one label row for every hand capture")
        seen = known_frames(top)
    totals = Counter()
    for row in labels:
        image = row["image"]
        frame, digest = load_frame(trace / image, height, top, seen)
        if digest != row["sha256"]:
            raise ValueError(f"Capture changed after labeling at {image}")
        hand = read_hand(frame, reader.config, read_numbers=True, templates=reader.templates)
        reader.identify_hand(frame, hand)
        totals.update(compare(row["cards"], hand, image))
    print(f"{len(labels)} frames, {totals['extra']} unexpected playable badges")
    for field in ("name", "power"):
        correct, wrong, unread = (totals[field, key] for key in ("correct", "wrong", "unread"))
        total = correct + wrong + unread
        if not total:
            raise ValueError("No labeled cards to evaluate")
        print(f"{field} {correct}/{total} correct ({correct / total:.2%}), {wrong} wrong, {unread} unread")
    return totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--prepare", type=Path, metavar="TRACE", help="Create a blank label file in a new trace")
    mode.add_argument("--trace", type=Path, help="Score a labeled trace, excluding known images")
    mode.add_argument("--archive", action="store_true", help="Score the local development archive")
    parser.add_argument("--height", type=int, default=936, help="Original window height in pixels")
    args = parser.parse_args()
    config = yaml.safe_load((ROOT / "config/rois.yaml").read_text(encoding="utf-8"))
    try:
        if args.prepare:
            prepare(args.prepare, config, args.height)
            return
        reader = ScreenReader(config, BadgeTemplates(ROOT / "config/badges.npz"),
                              CardIdentity(ROOT / "config/deck_signatures.npz"))
        audit(args.trace, reader, args.height)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
