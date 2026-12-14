import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np

from src.control.live import save_match_result
from tools.match_report import summary


class MatchReportTests(unittest.TestCase):
    def test_save_evidence_without_guessing_stake(self):
        with TemporaryDirectory() as folder:
            frame = np.full((20, 30, 3), 73, np.uint8)
            trace = Path(folder)
            save_match_result(trace, frame, "VICTORY")
            record = json.loads((trace / "result.json").read_text())
            np.testing.assert_array_equal(cv2.imread(str(trace / record["evidence"])), frame)
            self.assertEqual(record["result"], "VICTORY")
            self.assertIsNone(record["cube_delta"])
            self.assertIn("pending", summary([("VICTORY", None), ("DEFEAT", -4)]))

    def test_signed_stakes_and_draws(self):
        report = summary([("VICTORY", 1), ("DRAW", 0), ("DEFEATED", -4)])
        self.assertEqual(report, "1W 1L 1D | wins 33.3% | cubes -3 (-1.00/match)")

    def test_reject_invalid_results(self):
        for record in (("ROUND WON", 1), ("VICTORY", -2), ("DEFEAT", True), ("DRAW", 2)):
            with self.subTest(record=record), self.assertRaises(ValueError):
                summary([record])
