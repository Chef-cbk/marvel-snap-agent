from contextlib import redirect_stdout
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src.control.live import queue_match, queue_screen
from src.vision.screen_reader import crop

ROOT = Path(__file__).resolve().parents[1]
UI = yaml.safe_load((ROOT / 'config/rois.yaml').read_text())['ui']


class QueueTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((936, 631, 3), dtype=np.uint8)
        self.window = Mock()
        self.capturer = Mock()
        self.capturer.grab_window.return_value = self.image
        self.time = 0.0
        self.clicks = []

    def detect(self, labels, areas):
        def ocr(region, scale):
            if region is self.image:
                return labels
            for key, choices in areas.items():
                if np.shares_memory(region, crop(self.image, UI[key])):
                    return choices.get(scale, [])
            return []
        with patch("src.control.live.read_text", side_effect=ocr):
            return queue_screen(self.image, UI)

    def test_local_menu_and_second_scale_when_full_screen_ocr_misses(self):
        areas = {"main_tab_label": {3: ["MAIN"]}, "main_play_button": {3: ["PLAY!"]}}
        self.assertEqual(self.detect(["MISSIONS"], areas), "play")
        self.assertEqual(self.detect(["MAIN", "PLAY"], {}), "main")
        self.assertEqual(self.detect(["MAIN", "CANCEL"], areas), "other")
        self.assertEqual(self.detect(["SEARCHING FOR OPPONENT", "MAIN"], areas), "searching")
        self.assertEqual(self.detect(["RETREAT", "END TURM"], areas), "in_match")
        self.assertEqual(self.detect(["DEFEATED!"], {"results_next_button": {2: ["NEXT"]}}), "next")
        self.assertEqual(self.detect([], {"retreat_button": {2: ["RETREAT"]},
                                          "end_turn_button": {3: ["END TURM", "1/6"]}}), "in_match")

    def run_queue(self, screen, trace=None, seconds=15):
        def sleep(duration):
            self.time += duration

        def click(window, x, y, **kwargs):
            name = "play" if [x, y] == UI["main_play_click"] else "next"
            self.assertEqual([x, y], UI[f"{'main_play' if name == 'play' else 'results_next'}_click"])
            self.clicks.append((name, self.time))

        with (patch("src.control.live.monotonic", side_effect=lambda: self.time),
              patch("src.control.live.sleep", side_effect=sleep),
              patch("src.control.live.current_window", return_value=self.window),
              patch("src.control.live.assert_input_target") as guard,
              patch("src.control.live.queue_screen", side_effect=lambda *args: screen()),
              patch("src.control.live.click_norm", side_effect=click),
              patch("src.control.live.move_norm") as move, redirect_stdout(io.StringIO())):
            try:
                queue_match(self.capturer, self.window, UI, seconds, trace)
            finally:
                self.assertEqual(len(self.clicks), guard.call_count)
                self.assertEqual(len(self.clicks), move.call_count)

    def test_results_transition_does_not_click_early_play_frame(self):
        def screen():
            if not self.clicks:
                return "next"
            if len(self.clicks) > 1:
                return "searching"
            elapsed = self.time - self.clicks[0][1]
            if elapsed < .5:
                return "play"
            return "other" if elapsed < 1.5 else "play"

        self.run_queue(screen)
        self.assertEqual([name for name, _ in self.clicks], ["next", "play"])
        self.assertGreaterEqual(self.clicks[1][1] - self.clicks[0][1], 2.3)

    def test_ignored_first_play_retries_only_on_visible_menu(self):
        self.run_queue(lambda: "play" if len(self.clicks) < 2 else "in_match")
        self.assertEqual([name for name, _ in self.clicks], ["play", "play"])
        self.assertGreaterEqual(self.clicks[1][1] - self.clicks[0][1], 3)

    def test_never_retry_on_loading_or_reopen_results_after_play(self):
        def screen():
            if not self.clicks:
                return "play"
            if self.time > 9:
                return "in_match"
            return "other" if self.time < 5 else "next"
        self.run_queue(screen)
        self.assertEqual(len(self.clicks), 1)

    def test_repeated_failure_stops_and_keeps_button_evidence(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "PLAY clicks: 2"):
                self.run_queue(lambda: "play", Path(folder), seconds=45)
            self.assertEqual(len(self.clicks), 2)
            self.assertLess(self.time, 10)
            image = cv2.imread(str(Path(folder) / "queue-timeout.png"))
            self.assertEqual(image.shape[:2], (262, 631))

    def test_refuse_existing_queue_or_game(self):
        for screen in ("searching", "in_match"):
            with self.assertRaisesRegex(RuntimeError, "already active"):
                self.run_queue(lambda: screen)
        self.assertEqual(self.clicks, [])
