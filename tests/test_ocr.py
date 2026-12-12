from pathlib import Path
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from src.vision import ocr
from src.vision.screen_reader import location_identity, location_restrictions


class OfflineOCRTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Each row pairs a captured turn button with a separate location crop.
        atlas = cv2.imread(str(Path(__file__).with_name("fixtures") / "ocr-labels.png"))
        rows = np.split(atlas, 6)
        cls.buttons = [row[:76, :143] for row in rows]
        cls.panels = [row[:, 143:] for row in rows]

    def test_failed_request_without_error_uses_pixels_until_native_recovers(self):
        button = self.buttons[0]
        with (
            patch.object(ocr, "_retry_at", 0.0),
            patch.object(ocr, "monotonic", return_value=10.0) as clock,
            patch.object(ocr, "Vision") as vision,
        ):
            handler = vision.VNImageRequestHandler.alloc().initWithData_options_.return_value
            handler.performRequests_error_.side_effect = [(False, None), (True, None)]
            vision.VNRecognizeTextRequest.alloc().init().results.return_value = []
            with self.assertLogs(ocr.__name__, level="WARNING") as logs:
                self.assertEqual(ocr.read_text(button, 3, fallback=ocr.end_turn_text), ["END TURN", "1/6"])
                self.assertEqual(ocr.read_text(self.buttons[1], fallback=ocr.end_turn_text), ["END TURN", "2/6"])
                self.assertEqual(ocr.read_text(button), [])
            self.assertEqual(len(logs.output), 1)
            self.assertEqual(handler.performRequests_error_.call_count, 1)
            clock.return_value += 31
            # A successful but empty Vision response must stay empty.
            self.assertEqual(ocr.read_text(button, fallback=ocr.end_turn_text), [])
            self.assertEqual(handler.performRequests_error_.call_count, 2)

    def test_live_mode_propagates_failure_even_during_offline_cooldown(self):
        with (
            patch.object(ocr, "_retry_at", float("inf")),
            patch.object(ocr, "_vision_text", side_effect=ocr.VisionUnavailable("failed")),
        ):
            with self.assertRaises(ocr.VisionUnavailable), ocr.require_vision():
                ocr.read_text(self.buttons[0], fallback=ocr.end_turn_text)
            self.assertEqual(ocr.read_text(self.buttons[0], fallback=ocr.end_turn_text), ["END TURN", "1/6"])

    def test_turn_fractions_and_final_turn_at_multiple_resolutions(self):
        for button, label in zip(self.buttons, ("1/6", "2/6", "3/6", "4/6", "5/6", "FINAL TURN"), strict=True):
            for scale in (1, 1.5, 2):
                with self.subTest(label=label, scale=scale):
                    resized = cv2.resize(button, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
                    self.assertEqual(ocr.end_turn_text(resized), ["END TURN", label])

    def test_incomplete_controls_do_not_invent_a_turn(self):
        button = self.buttons[3].copy()
        button[34:, 79:] = 0
        self.assertEqual(ocr.end_turn_text(button), ["END TURN"])
        button = self.buttons[3].copy()
        button[:34] = 0
        self.assertEqual(ocr.end_turn_text(button), [])
        self.assertEqual(ocr.retreat_text(np.zeros_like(button)), [])

    def test_flooding_is_not_flooded_and_a_lock_requires_its_rule(self):
        expected = ("sewer_system", "cloning_vats", "elysium", "the_triskelion", None, "flooded")
        for panel, location in zip(self.panels, expected, strict=True):
            with self.subTest(location=location):
                lines = ocr.location_text(panel)
                self.assertEqual(location_identity(lines)[0], location)
                self.assertEqual(location_restrictions(lines, 5), (4, location == "flooded"))
        panel = self.panels[-1].copy()
        panel[50:] = 0
        self.assertEqual(ocr.location_text(panel), ["FLOODED"])
        self.assertEqual(location_restrictions(ocr.location_text(panel), 5), (4, False))
