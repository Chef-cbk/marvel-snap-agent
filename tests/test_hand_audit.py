import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import yaml

from src.core.state import HandCard
from src.vision.badges import BadgeTemplates
from src.vision.card_identity import CardIdentity
from src.vision.screen_reader import ScreenReader
from tools.audit_hand import ARCHIVE, LABELS, ROOT, audit, compare, prepare, rows


class HandAuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.trace = Path(directory.name)
        self.config = yaml.safe_load((ROOT / "config/rois.yaml").read_text())
        self.image = self.trace / "decision-001.png"
        strip = cv2.imread(str(ARCHIVE.parent / "shang-chi-seven-card-hand.png"))
        self.hand = np.zeros((276, 631, 3), np.uint8)
        self.hand[37:37 + len(strip)] = strip
        self.assertTrue(cv2.imwrite(str(self.image), self.hand))
        output = patch("tools.audit_hand.print")
        output.start()
        self.addCleanup(output.stop)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_prepare_and_score_from_pixels_ignores_predictions_in_log(self):
        record = {"evidence": self.image.name, "detected_cards": [{"slot": 1, "card_id": "morph", "power": 0}]}
        (self.trace / "decisions.jsonl").write_text(json.dumps(record))
        prepare(self.trace, self.config, 936)
        label_file = self.trace / LABELS
        row, = rows(label_file)
        self.assertEqual(row["cards"], {str(i): ["", None] for i in range(1, 8)})
        reader = ScreenReader(self.config, BadgeTemplates(ROOT / "config/badges.npz"),
                              CardIdentity(ROOT / "config/deck_signatures.npz"))
        with self.assertRaisesRegex(ValueError, "card ID"):
            audit(self.trace, reader, 936)
        names = ("shang_chi", "spider_woman", "scarlet_witch", "uatu", "shang_chi", "spider_woman", "scarlet_witch")
        row["cards"] = dict(enumerate(zip(names, (3, 8, 7, 3, 3, 8, 4), strict=True), 1))
        label_file.write_text(json.dumps(row))
        with self.assertRaises(FileExistsError):
            prepare(self.trace, self.config, 936)
        result = audit(self.trace, reader, 936)
        self.assertEqual((result["name", "correct"], result["power", "correct"], result["extra"]), (7, 7, 0))
        self.hand[0, 0] = 255
        cv2.imwrite(str(self.image), self.hand)
        with self.assertRaisesRegex(ValueError, "changed"):
            audit(self.trace, reader, 936)

    def test_duplicate_capture_or_archived_replay_cannot_be_scored_as_new(self):
        duplicate = self.trace / "decision-002.png"
        cv2.imwrite(str(duplicate), self.hand, [cv2.IMWRITE_PNG_COMPRESSION, 9])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(self.trace, self.config, 936)
        self.assertFalse((self.trace / LABELS).exists())
        sample = cv2.imread(str(ROOT / "assets/debug_captures/snap_raw.png"))
        cv2.imwrite(str(self.image), sample[-276:])
        with self.assertRaisesRegex(ValueError, "previously used"):
            prepare(self.trace, self.config, 936)

    def test_missing_evidence_is_not_silently_omitted(self):
        (self.trace / "decisions.jsonl").write_text('{"evidence":"decision-002.png"}')
        with self.assertRaisesRegex(ValueError, "evidence"):
            prepare(self.trace, self.config, 936)

    def test_missing_slots_wrong_values_and_zero_are_distinct(self):
        hand = (
            HandCard(0, (0, 0), (0, 0, 1, 1), True, card_id=None, power=0),
            HandCard(1, (0, 0), (0, 0, 1, 1), True, card_id="morph", power=0),
            HandCard(2, (0, 0), (0, 0, 1, 1), False, card_id="uatu", power=2),
            HandCard(3, (0, 0), (0, 0, 1, 1), True, card_id="uatu", power=2),
        )
        expected = {"1": ["ironheart", 0], "2": ["spider_woman", 8], "3": ["uatu", 2], "5": ["cable", 4]}
        result = compare(expected, hand, "test")
        self.assertEqual(result["name", "wrong"], 1)
        self.assertEqual(result["name", "unread"], 3)
        self.assertEqual(result["power", "correct"], 1)
        self.assertEqual(result["power", "wrong"], 1)
        self.assertEqual(result["power", "unread"], 2)
        self.assertEqual(result["extra"], 1)
