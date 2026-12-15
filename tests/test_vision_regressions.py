from dataclasses import replace
from itertools import chain, repeat
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src.control.live import card_record, confirm_lane_scores, decision_record, lane_access_record
from src.core.effects import LOCATION_CARD_RESTRICTIONS, location_bonuses
from src.core.policy import OPPONENT_FEATURE_VERSION, Observation, Policy, has_high_power_target
from src.core.state import GamePhase, HandCard, LaneState, RevealedCard
from src.core.window import WindowRect
from src.vision.badges import BadgeTemplates
from src.vision.card_identity import CardIdentity, read_card_name
from src.vision.ocr import location_text
from src.vision.opponent_board import OpponentBoardReader, board_badge
from src.vision.screen_reader import (
    ScreenReader, ScreenState, badge_number, crop, location_identity, location_restrictions, read_hand,
)


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name("fixtures")


class VisionRegressions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = yaml.safe_load((ROOT / "config/rois.yaml").read_text())
        cls.templates = BadgeTemplates(ROOT / "config/badges.npz")
        cls.reader = ScreenReader(cls.config, cls.templates)

    def turn_four_frame(self):
        controls = cv2.imread(str(FIXTURES / "turn4-controls.png"))
        return cv2.copyMakeBorder(controls, 936 - controls.shape[0], 0, 0, 0, cv2.BORDER_CONSTANT)

    def lane_frame(self, row):
        # Each row archives the six original badge crops from one game frame.
        atlas = cv2.imread(str(FIXTURES / "lane-badges.png"))
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        for lane_index, lane in enumerate(self.config["lanes"]):
            for side_index, side in enumerate(("my_power", "enemy_power")):
                target = crop(frame, lane[side])
                height, width = target.shape[:2]
                x, y = (lane_index * 2 + side_index) * 48, row * 48
                target[:] = atlas[y:y + height, x:x + width]
        return frame

    def test_reads_all_six_visible_scores_from_captured_boards(self):
        expected = (
            ((0, 10), (0, 6), (0, 7)),
            ((0, 0), (0, 0), (0, 0)),
            ((9, 26), (9, 14), (17, 8)),
        )
        for row, scores in enumerate(expected):
            with self.subTest(row=row):
                self.assertEqual(self.reader.read_lane_scores(self.lane_frame(row)), scores)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_baxter_building_tracks_leads_without_adding_to_displayed_scores(self):
        # Left lane in c3L8q4 006, 008, 010 and middle lane in EM6XAl 005, 007, 009.
        strips = np.split(cv2.imread(str(FIXTURES / "baxter-building.png")), 6)
        cases = (
            (0, "mine", ((3, 0), (4, 4), (6, 3))),
            (0, "mine", ((3, 0), (11, 4), (6, 8))),
            (0, "enemy", ((0, 10), (7, 8), (20, 12))),
            (1, "enemy", ((4, 6), (2, 4), (0, 4))),
            (1, "tie", ((7, 2), (5, 5), (0, 0))),
            (1, "enemy", ((7, 9), (8, 11), (0, 4))),
        )
        for strip, (source, leader, scores) in zip(strips, cases, strict=True):
            with self.subTest(scores=scores):
                frame = self.turn_four_frame()
                frame[373:543, 78:558] = strip
                state = self.reader.read(frame)
                self.assertEqual(state.lane_scores, scores)
                self.assertEqual(state.observation.margins, tuple(mine - enemy for mine, enemy in scores))
                self.assertEqual(state.observation.locations[source], "baxter_building")
                bonus, = state.observation.location_bonuses
                targets = tuple(i for i in range(3) if i != source)
                self.assertEqual((bonus.source_lane, bonus.target_lanes), (source, targets))
                record = decision_record(state, [(None, 0.0)], False)
                self.assertEqual(record["location_bonuses"], [{
                    "location_id": "baxter_building", "source_lane": source + 1,
                    "target_lanes": [i + 1 for i in targets], "leader": leader,
                    "power_per_lane": 0 if leader == "tie" else 4,
                }])

    def test_baxter_building_requires_a_numeric_score_and_follows_the_current_location(self):
        scores = ((0, 0), (4, 2), (0, 1))
        bonus, = location_bonuses((None, None, "baxter_building"), scores)
        self.assertEqual((bonus.target_lanes, bonus.leader, bonus.power_per_lane), ((0, 1), "enemy", 4))
        unknown, = location_bonuses((None, None, "baxter_building"), (*scores[:2], (None, 1)))
        self.assertEqual((unknown.leader, unknown.power_per_lane), (None, None))
        self.assertEqual(location_bonuses((None, None, "central_park"), scores), ())

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_necrosha_adjusts_only_new_plays_in_the_right_lane(self):
        # EM6XAl 009, with the six-card hand from a separate turn-five capture.
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        frame[373:543, 78:558] = np.split(cv2.imread(str(FIXTURES / "baxter-building.png")), 6)[-1]
        controls = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        frame[-len(controls):] = controls
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        state = reader.read(frame)
        log = decision_record(state, Policy.fresh().rank(state.observation), False)
        self.assertEqual(log["lane_margins"], (-2, -3, -4))
        self.assertEqual(log["lane_access"][2]["location_id"], "necrosha")
        dino, = [c for c in log["detected_cards"] if c["card_id"] == "devil_dinosaur"]
        self.assertEqual(dino["power"], 14)
        right, = [r for r in log["location_power_projections"] if r["slot"] == dino["slot"]]
        self.assertEqual((right["lane"], right["power_change"], right["played_power"]), (3, -2, 12))
        self.assertEqual(right["projected_margins"], (-2, -3, 8))
        center, = [r for r in log["baxter_projections"] if r["slot"] == dino["slot"]]
        self.assertEqual(center["projected_margins"], (6, 11, 4))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_shang_chi_flips_baxter_only_with_visible_enemy_evidence(self):
        reader = ScreenReader(
            self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
            OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        # Pair the 0–10 Baxter lane with a hand and a single 10-Power card from separate captures.
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        frame[373:543, 78:558] = np.split(cv2.imread(str(FIXTURES / "baxter-building.png")), 6)[2]
        controls = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        frame[-len(controls):] = controls
        enemy = np.split(cv2.imread(str(FIXTURES / "revealed-opponent-boards.png")), 4)[3]
        policy = Policy.fresh(OPPONENT_FEATURE_VERSION)
        policy.weights[4] = 1
        # Break ties on the worst lane when two plays have the same middle margin.
        policy.weights[3] = 0.1
        for visible in (False, True):
            with self.subTest(visible=visible):
                if visible:
                    frame[277:375, 100:180] = enemy[97:195, 24:104]
                state = reader.read(frame)
                ranked = policy.rank(state.observation)
                log = decision_record(state, ranked, retry=False)
                self.assertEqual(log["lane_margins"], (-10, -1, 8))
                card, = [c for c in log["detected_cards"] if c["card_id"] == "shang_chi"]
                self.assertEqual(card["target_lanes"], [1] if visible else [])
                forecast, = [p for p in log["baxter_projections"] if p["slot"] == card["slot"]]
                self.assertEqual(forecast["projected_margins"], (3, 7, 16) if visible else (-7, -1, 8))
                self.assertEqual(forecast.get("destroyed_enemy_power"), 10 if visible else None)
                self.assertEqual(forecast["margin_change_per_other_lane"], 8 if visible else 0)
                # Dino's visible 14 beats Shang-Chi's 3 + 10 under these margin-only weights.
                best = ranked[0][0]
                self.assertEqual((best.card_id, best.lane, best.power), ("devil_dinosaur", 0, 14))
                dino = next(p for p in log["devil_dinosaur_projections"] if p["lane"] == 1)
                self.assertEqual((dino["hand_size_after"], dino["played_power"]), (5, 14))
                self.assertEqual(dino["projected_margins"], (4, 7, 16))
                best_shang = next(p for p, _ in ranked if p and p.card_id == "shang_chi")
                self.assertEqual(best_shang.lane == 0, visible)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_spider_woman_ties_then_flips_baxter_with_a_third_revealed_enemy(self):
        reader = ScreenReader(
            self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
            OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        # The captured 0–10 lane, Raptor boards and playable hand are from separate captures.
        baxter = np.split(cv2.imread(str(FIXTURES / "baxter-building.png")), 6)[2]
        enemies = np.split(cv2.imread(str(FIXTURES / "opponent-board-overlap.png")), 2)
        hand = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        for strip, count, expected in zip(enemies, (2, 3), ((0, 3, 12), (1, 7, 16)), strict=True):
            with self.subTest(count=count):
                frame = self.opponent_frame(strip)
                frame[-len(hand):] = hand
                plain = reader.read(frame)
                log = decision_record(plain, Policy.fresh().rank(plain.observation), retry=False)
                self.assertEqual(log["baxter_projections"], [])
                targets = {p["lane"]: p for p in log["spider_woman_projections"]}
                self.assertEqual(targets[1]["reduced_enemy_power"], count)
                self.assertEqual(targets[2]["reduced_enemy_power"], count - 1)
                self.assertEqual(targets[1]["projected_margins"][0], plain.observation.margins[0] + 8 + count)
                frame[373:543, 78:558] = baxter
                state = reader.read(frame)
                record = decision_record(state, Policy.fresh().rank(state.observation), retry=False)
                card, = [c for c in record["detected_cards"] if c["card_id"] == "spider_woman"]
                self.assertEqual(card["power"], 8)
                forecasts = {p["lane"]: p for p in record["baxter_projections"] if p["slot"] == card["slot"]}
                self.assertEqual(forecasts[1]["reduced_enemy_power"], count)
                self.assertEqual(forecasts[1]["projected_margins"], expected)
                self.assertEqual(forecasts[2]["reduced_enemy_power"], count - 1)  # Colossus is immune.
                self.assertEqual(forecasts[2]["margin_change_per_other_lane"], 0)
                spider = {p["lane"]: p for p in record["spider_woman_projections"]}
                self.assertEqual(spider[1]["projected_margins"], expected)
                self.assertEqual(record["lane_margins"], (-10, -1, 8))

    def test_lane_score_retry_rejects_a_changed_sign_or_digit_count(self):
        image = crop(self.lane_frame(2), self.config["lanes"][0]["my_power"])
        digit = self.templates.lane_digits[1][0]
        for retry in ((True, [digit]), (False, [digit, digit])):
            with patch("src.vision.badges.lane_glyphs", side_effect=[(False, [np.zeros_like(digit)]), retry]):
                self.assertIsNone(self.templates.read_lane_score(image, wider=image))

    def test_live_lane_confirmation_retries_disagreement_and_keeps_unknown_explicit(self):
        frame = self.lane_frame(2)
        altered = frame.copy()
        left = self.config["lanes"][0]
        crop(altered, left["enemy_power"])[:] = crop(self.lane_frame(0), left["enemy_power"])
        initial = self.reader.read_lane_scores(frame)
        baseline = ScreenState(
            GamePhase.MY_TURN, ("END TURN", "5/6"), turn=5, max_turn=6,
            observation=Observation(3, 2, (-4, -4, 4), ()),
        )
        locations = ("baxter_building", None, None)
        detailed = replace(baseline, lane_scores=initial, observation=replace(
            baseline.observation, locations=locations, location_bonuses=location_bonuses(locations, initial),
        ))
        window = WindowRect(0, 0, 631, 936, "SNAP", "SNAP", 42, 42)
        reader = Mock(wraps=self.reader)
        reader.read.return_value = baseline
        cases = (
            ([frame], (9, 26), -17),
            ([altered, frame, frame], (9, 26), -17),
            ([altered, frame, altered], (None, None), -4),
        )
        for frames, expected_left, expected_margin in cases:
            with (
                self.subTest(reads=len(frames) + 1, expected_left=expected_left),
                patch("src.control.live.current_window", return_value=window),
                patch("src.control.live.sleep"),
            ):
                capture = Mock()
                capture.grab_window.side_effect = frames
                evidence = [frame]
                confirmed, reads = confirm_lane_scores(reader, capture, window, baseline, detailed, evidence)
                self.assertEqual(len(reads), len(frames) + 1)
                self.assertEqual(len(evidence), len(reads))
                for captured, expected in zip(evidence[1:], frames):
                    self.assertIs(captured, expected)
                if len(frames) > 1:
                    self.assertEqual(reads[1][0], (9, 10))
                self.assertEqual(confirmed.lane_scores, (expected_left, (9, 14), (17, 8)))
                self.assertEqual(confirmed.observation.margins, (expected_margin, -5, 9))
                record = decision_record(confirmed, [(None, 0.0)], False, reads)
                bonus, = record["location_bonuses"]
                expected_bonus = ("enemy", 4) if expected_left[0] is not None else (None, None)
                self.assertEqual((bonus["leader"], bonus["power_per_lane"]), expected_bonus)
                status = "uncertain" if expected_left[0] is None else "confirmed"
                self.assertEqual(record["lane_scores"][0]["status"], status)
                self.assertEqual(record["lane_score_reads"], reads)

    def test_turn_four_offers_three_affordable_cards(self):
        frame = self.turn_four_frame()
        state = self.reader.read(frame)
        self.assertEqual(state.phase, GamePhase.MY_TURN)
        self.assertEqual(state.energy_from_ui, 3)
        self.assertEqual([card.cost for card in state.hand], [3, 4, 3, 3])
        self.assertEqual({play.slot for play in state.observation.plays}, {0, 2, 3})
        self.assertEqual(len(state.observation.plays), 9)

    def test_hand_costs_without_ocr_including_modified_and_dimmed_digits(self):
        atlas = cv2.imread(str(FIXTURES / "hand-cost-badges.png"))
        cases = (
            ("discount", [3, 2, 4, 4, 0], [1, 2, 5]),
            ("seven cards", [2, 4, 4, 2, 4, 4, 0], [1, 2, 3, 4, 5, 6, 7]),
            ("final turn", [2, 4, 2, 4, 4, 2, 0], [1, 2, 3, 4, 5, 6, 7]),
            ("zero energy", [2, 4, 2, 4, 0], [5]),
            ("dimmed increase", [4, 6, 4, 2, 2], []),
            ("six next to five", [4, 1, 3, 2, 6, 5], [1, 2, 3, 4]),
            ("increase", [5, 5, 5, 3, 1], [1, 2, 3, 4, 5]),
        )
        top = round(self.config["hand"]["band"][1] * 936)
        for strip, (name, costs, playable) in zip(np.split(atlas, len(cases)), cases, strict=True):
            with self.subTest(hand=name), patch("src.vision.screen_reader.number", return_value=None):
                frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
                hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
                self.assertEqual([card.cost for card in hand], costs)
                self.assertEqual([card.slot_index + 1 for card in hand if card.playable], playable)

    def test_cost_requires_a_digit_even_on_a_colored_badge(self):
        for color in ((255, 80, 50), (85, 255, 120), (40, 40, 255), (0, 0, 0)):
            with self.subTest(color=color):
                badge = np.full((19, 19, 3), color, dtype=np.uint8)
                self.assertIsNone(self.templates.read(badge, "cost"))

    def test_hand_power_distinguishes_zero_eight_and_two_green_digits(self):
        # c3L8q4 frame 008 and EM6XAl frames 009, 011 and 008, padded to 25 pixels.
        atlas = cv2.imread(str(FIXTURES / "hand-power-badges.png"))
        for patch, size, expected in zip(np.split(atlas, 5), (17, 17, 23, 23, 25), (0, 8, 11, 11, None), strict=True):
            with self.subTest(expected=expected):
                self.assertEqual(self.templates.read(patch[:size, :size], "power"), expected)
        self.assertIsNone(self.templates.read(np.full((23, 23, 3), (0, 255, 0), np.uint8), "power"))

    def test_tilted_spider_woman_eight_and_adjacent_zeroes(self):
        # Placement trial frame 010, Morph, Ironheart and Spider-Woman.
        atlas = cv2.imread(str(FIXTURES / "spider-woman-power.png"))
        for shield, expected in zip(np.split(atlas, 3), (0, 0, 8), strict=True):
            for wider in (None, shield):
                with self.subTest(expected=expected, full=wider is not None):
                    self.assertEqual(self.templates.read(shield[6:-6, 2:-2], "power", wider=wider), expected)

    def test_small_eight_keeps_strong_template_when_the_rim_is_cropped(self):
        shield = np.split(cv2.imread(str(FIXTURES / "gambit-power.png")), 6)[3]
        self.assertEqual(self.templates.read(shield[6:-6, 2:-2], "power"), 8)

    def test_tilted_eight_cannot_turn_into_zero_when_the_shield_is_unclear(self):
        shield = cv2.imread(str(FIXTURES / "spider-woman-power.png"))[-35:]
        for reading in (None, 0, 6):
            with self.subTest(reading=reading), patch.object(self.templates, "_retry_power", return_value=reading):
                self.assertIsNone(self.templates.read(shield[6:-6, 2:-2], "power", wider=shield))

    def test_tilted_eight_rejects_an_adjacent_sign_or_digit(self):
        shield = cv2.imread(str(FIXTURES / "spider-woman-power.png"))[-35:]
        for mark in (np.s_[17:19, 1:6], np.s_[17:19, 4:9], np.s_[15:17, 6:11], np.s_[12:23, 2:5], np.s_[13:23, 3:6]):
            partial = shield.copy()
            partial[mark] = 250
            with self.subTest(mark=mark), patch("src.vision.screen_reader.number", return_value=0) as retry:
                self.assertIsNone(badge_number(partial, 13, 17, 9, "power", -9, 40, self.templates))
                retry.assert_not_called()

    def test_maverick_white_power_with_and_without_a_gold_rim(self):
        # Placement trial frame 012, slots 2 and 6. Only the first shield has a bright rim.
        atlas = cv2.imread(str(FIXTURES / "maverick-power.png"))
        for slot, shield in zip((2, 6), np.split(atlas, 2), strict=True):
            with self.subTest(slot=slot):
                self.assertEqual(badge_number(shield, 10, 14, 6, "power", -9, 40,
                                              self.templates, use_ocr=False), 2)

    def test_maverick_power_rejects_a_sign_another_digit_or_gold_on_the_digit(self):
        shield = cv2.imread(str(FIXTURES / "maverick-power.png"))[:29]
        for color in ((198, 198, 198), (155, 235, 255)):
            for mark in (np.s_[13:15, 2:6], np.s_[9:17, 3:5], np.s_[9:17, 5:7]):
                partial = shield.copy()
                partial[mark] = color
                with self.subTest(mark=mark, color=color), patch(
                    "src.vision.screen_reader.number", return_value=2,
                ) as retry:
                    self.assertIsNone(badge_number(partial, 10, 14, 6, "power", -9, 40, self.templates))
                    retry.assert_not_called()
        shield[10, 12] = (155, 235, 255)
        self.assertIsNone(badge_number(shield, 10, 14, 6, "power", -9, 40, self.templates, use_ocr=False))

    def test_maverick_power_requires_a_full_shield_and_agreeing_white_reading(self):
        shield = cv2.imread(str(FIXTURES / "maverick-power.png"))[:29]
        cropped = shield[6:-6, 2:-2]
        self.assertIsNone(self.templates.read(cropped, "power"))
        for white in (None, 7):
            with self.subTest(white=white), patch.object(self.templates, "_retry_power", return_value=white):
                self.assertIsNone(self.templates.read(cropped, "power", wider=shield))

    def test_gambit_power_under_purple_glow_without_ocr(self):
        # Placement series match 2, frames 006, 007 and 009. Only 007 is a template.
        # The 8 and 5 are from PhPsB5 frame 012. The 0 is next to Gambit in frame 009.
        atlas = cv2.imread(str(FIXTURES / "gambit-power.png"))
        for index, (shield, expected) in enumerate(zip(np.split(atlas, 6), (6, 6, 6, 8, 0, 5), strict=True)):
            with self.subTest(index=index):
                self.assertEqual(badge_number(shield, 10, 14, 6, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_gambit_power_cannot_hide_a_minus_or_a_second_digit(self):
        atlas = cv2.imread(str(FIXTURES / "gambit-power.png"))
        for index, shield in enumerate(np.split(atlas, 6)[:3]):
            signed = shield.copy()
            signed[14:16, :3] = 190
            pair = shield.copy()
            pair[11:19, 1:3] = 190
            for variant, image in (("minus", signed), ("pair", pair)):
                with self.subTest(index=index, variant=variant):
                    self.assertIsNone(badge_number(image, 10, 14, 6, "power", -9, 40,
                                                   self.templates, use_ocr=False))

    def test_gambit_power_still_requires_an_orange_shield(self):
        atlas = cv2.imread(str(FIXTURES / "gambit-power.png"))
        for index, shield in enumerate(np.split(atlas, 6)[:3]):
            hsv = cv2.cvtColor(shield, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (5, 96, 70), (34, 255, 255))
            shield[orange > 0] = (200, 60, 200)
            with self.subTest(index=index):
                self.assertIsNone(badge_number(shield, 10, 14, 6, "power", -9, 40,
                                               self.templates, use_ocr=False))

    def test_partially_covered_gambit_power_stays_unknown(self):
        atlas = cv2.imread(str(FIXTURES / "gambit-power.png"))
        for index, shield in enumerate(np.split(atlas, 6)[:3]):
            for side in (slice(None, 8), slice(11, None)):
                for color in ((0, 0, 0), (33, 105, 217)):
                    partial = shield.copy()
                    partial[:, side] = color
                    with self.subTest(index=index, side=side, color=color):
                        self.assertIsNone(badge_number(partial, 10, 14, 6, "power", -9, 40,
                                                       self.templates, use_ocr=False))

    def test_agatha_white_power_keeps_both_digits_without_ocr(self):
        # Placement series match 1, frame 009, slot 3. The 12 sits above the crop center.
        shield = cv2.imread(str(FIXTURES / "agatha-power.png"))
        for dx, dy in ((0, 0), (2, -1), (-2, 1)):
            shifted = cv2.warpAffine(shield, np.float32([[1, 0, dx], [0, 1, dy]]), (27, 35))
            with self.subTest(dx=dx, dy=dy):
                self.assertEqual(badge_number(shifted, 13, 17, 9, "power", -9, 40,
                                              self.templates, use_ocr=False), 12)

    def test_partial_white_power_cannot_be_retried_as_one_digit(self):
        shield = cv2.imread(str(FIXTURES / "agatha-power.png"))
        for side, remaining in ((slice(None, 12), 2), (slice(15, None), 1)):
            for cover in ((0, 0, 0), (30, 98, 221)):
                partial = shield.copy()
                partial[:, side] = cover
                with self.subTest(remaining=remaining, cover=cover), patch(
                    "src.vision.screen_reader.number", return_value=remaining,
                ) as retry:
                    self.assertIsNone(badge_number(partial, 13, 17, 9, "power", -9, 40, self.templates))
                    retry.assert_not_called()

    def test_white_power_pair_requires_three_readings_without_conflicts(self):
        shield = cv2.imread(str(FIXTURES / "agatha-power.png"))
        # Fade the leading 1 so only two or three thresholds see both digits.
        for brightness, expected in ((190, None), (200, 12)):
            faint = shield.copy()
            faint[:, :11] = np.minimum(faint[:, :11], brightness)
            with self.subTest(brightness=brightness):
                self.assertEqual(badge_number(faint, 13, 17, 9, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)
        with patch.object(self.templates, "_lane_value", side_effect=(12, 12, 12, 17, None, None)):
            self.assertIsNone(badge_number(shield, 13, 17, 9, "power", -9, 40, self.templates, use_ocr=False))

    def test_white_power_pair_does_not_drop_a_faint_minus(self):
        shield = cv2.imread(str(FIXTURES / "agatha-power.png"))
        shield[13:15, 2:6] = 200
        self.assertIsNone(badge_number(shield, 13, 17, 9, "power", -9, 40, self.templates, use_ocr=False))

    def test_white_power_at_frame_edge_keeps_both_digits_or_neither(self):
        shield = cv2.imread(str(FIXTURES / "agatha-power.png"))[5:28, 2:25].copy()
        with patch("src.vision.screen_reader.number", return_value=2) as retry:
            self.assertEqual(badge_number(shield, 11, 11, 9, "power", -9, 40, self.templates), 12)
            shield[:, :9] = (30, 98, 221)
            self.assertIsNone(badge_number(shield, 11, 11, 9, "power", -9, 40, self.templates))
            retry.assert_not_called()

    def test_shang_chi_power_and_other_single_digits_without_ocr(self):
        # TfGIzw 008, 012 (two copies), dAjFvP 007, 011, hwELqM 013 (buff), PhPsB5 012.
        shang_chi = ((7, 3), (6, 3), (6, 3), (7, 3), (6, 3), (10, 4), (6, 3))
        # America Chavez, then three buffed cards from PhPsB5 010.
        other = ((9, 2), (7, 7), (7, 3), (7, 4))
        # Two tiny green digits from dAjFvP 009 and 011 look like both 6 and 8.
        agent_13 = ((6, 6), (6, 6))
        atlas = cv2.imread(str(FIXTURES / "shang-chi-power.png"))
        cases = shang_chi + other + agent_13
        for index, (shield, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index, expected=expected):
                value = badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                     self.templates, use_ocr=False)
                self.assertEqual(value, expected)

    def test_green_power_sixes_eights_and_nine_without_ocr(self):
        # dAjFvP 007 and 012, placement trial 008 and 010, vision trial 010,
        # and placement series match 1 frame 011. Each pair is (radius, Power).
        cases = ((7, 6), (7, 6), (9, 8), (9, 8), (10, 8), (10, 8), (7, 9))
        atlas = cv2.imread(str(FIXTURES / "green-power-digits.png"))
        for index, (shield, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index, expected=expected):
                self.assertEqual(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_green_power_inside_a_bright_gold_rim(self):
        # Captain Marvel and Uatu in resumed vision trial 001–002, then Uatu in 003.
        atlas = cv2.imread(str(FIXTURES / "green-power-gold-rims.png"))
        for index, (shield, expected) in enumerate(zip(np.split(atlas, 5), (7, 3, 7, 3, 3), strict=True)):
            with self.subTest(index=index):
                self.assertEqual(badge_number(shield, 14, 18, 10, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_green_power_under_glare_distinguishes_five_six_and_eight(self):
        # Cable in lane audit 007 and vision trial 008, followed by a 6
        # from lane audit 011 and clearer copies of Cable's 5 and 8.
        atlas = cv2.imread(str(FIXTURES / "cable-power-glare.png"))
        cases = ((7, 5), (10, 8), (7, 6), (7, 5), (10, 8))
        for index, (shield, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index):
                self.assertEqual(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_green_glare_retry_respects_a_faint_minus_and_missing_strokes(self):
        atlas = cv2.imread(str(FIXTURES / "cable-power-glare.png"))
        for shield, radius in zip(np.split(atlas, 5)[:2], (7, 10), strict=True):
            signed = shield.copy()
            signed[radius + 8:radius + 10, 1:5] = (45, 145, 45)
            clipped = shield.copy()
            clipped[:, :radius + 4] = 0
            for name, sample in (("signed", signed), ("clipped", clipped)):
                with self.subTest(radius=radius, case=name):
                    self.assertIsNone(badge_number(sample, radius + 4, radius + 8, radius, "power", -9, 40,
                                                   self.templates, use_ocr=False))

    def test_green_glare_retry_requires_independent_agreement(self):
        atlas = cv2.imread(str(FIXTURES / "cable-power-glare.png"))
        five, eight = np.split(atlas, 5)[:2]
        # At the smaller scale only two brightness levels agree with one contrast reading.
        # Tilting the 8 makes the contrast readings disagree between 8 and 9.
        for shield, radius, angle, scale, expected in (
            (five, 7, 0, 0.93, None), (five, 7, 3, 1, 5), (eight, 10, 3, 1, None),
        ):
            with self.subTest(radius=radius, angle=angle):
                x, y = radius + 4, radius + 8
                transform = cv2.getRotationMatrix2D((x, y), angle, scale)
                sample = cv2.warpAffine(shield, transform, (2 * x + 1, 2 * y + 1))
                self.assertEqual(badge_number(sample, x, y, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_green_glare_retry_still_rejects_gold_in_the_center(self):
        atlas = cv2.imread(str(FIXTURES / "cable-power-glare.png"))
        eight = np.split(atlas, 5)[1]
        eight[24, 18] = (164, 253, 244)
        self.assertIsNone(badge_number(eight, 14, 18, 10, "power", -9, 40, self.templates, use_ocr=False))

    def test_glare_over_the_units_digit_cannot_turn_ten_or_eleven_into_one(self):
        atlas = cv2.imread(str(FIXTURES / "green-power-pairs.png"))
        shields = np.split(atlas, 8)
        for index, radius, start in ((0, 10, 18), (7, 7, 13)):
            with self.subTest(index=index):
                shield = shields[index].copy()
                units = shield[:, start:]
                blue, green, red = cv2.split(units)
                units[cv2.subtract(green, cv2.max(blue, red)) > 20] = (110, 170, 211)
                self.assertIsNone(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                               self.templates, use_ocr=False))

    def test_mixed_power_colors_keep_gold_digits_and_reject_an_ambiguous_center(self):
        sixteen = cv2.imread(str(FIXTURES / "gold-power-pairs.png"))[:35, :27]
        sixteen[:5, :5] = (50, 205, 85)
        self.assertEqual(badge_number(sixteen, 13, 17, 9, "power", -9, 40, self.templates, use_ocr=False), 16)

        seven = cv2.imread(str(FIXTURES / "green-power-gold-rims.png"))[:37]
        seven[16:19, 11:14] = (160, 235, 252)
        with patch("src.vision.screen_reader.number", return_value=7) as retry:
            self.assertIsNone(badge_number(seven, 14, 18, 10, "power", -9, 40, self.templates))
            retry.assert_not_called()

    def test_covered_green_three_cannot_use_a_solid_patch_as_a_shield_rim(self):
        three = cv2.imread(str(FIXTURES / "green-power-gold-rims.png"))[-37:]
        three[:, :16] = (110, 170, 211)
        with patch("src.vision.screen_reader.number", return_value=1) as retry:
            self.assertIsNone(badge_number(three, 14, 18, 10, "power", -9, 40, self.templates))
            retry.assert_not_called()

    def test_green_power_pairs_and_lone_ones_on_tilted_and_small_shields(self):
        # Spider-Woman in vision trial 010–012, then lane audit 011.
        # Three single ones from PhPsB5 012 and lane audit 009 and 011, then 11 from lane audit 009.
        atlas = cv2.imread(str(FIXTURES / "green-power-pairs.png"))
        cases = ((10, 10), (10, 10), (10, 10), (7, 11), (6, 1), (7, 1), (7, 1), (7, 11))
        for index, (shield, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index):
                self.assertEqual(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)
                if expected == 1:
                    shifted = np.zeros_like(shield)
                    shifted[:, 2:] = shield[:, :-2]
                    self.assertEqual(badge_number(shifted, radius + 4, radius + 8, radius, "power", -9, 40,
                                                  self.templates, use_ocr=False), 1)

    def test_green_power_at_frame_edge_keeps_both_digits_or_neither(self):
        atlas = cv2.imread(str(FIXTURES / "green-power-pairs.png"))
        eleven = np.split(atlas, 8)[-1][6:25, 2:21].copy()
        with patch("src.vision.screen_reader.number", return_value=1) as retry:
            self.assertEqual(badge_number(eleven, 9, 9, 7, "power", -9, 40, self.templates), 11)
            eleven[:, :11] = 0
            self.assertIsNone(badge_number(eleven, 9, 9, 7, "power", -9, 40, self.templates))
            retry.assert_not_called()

    def test_partial_green_power_cannot_be_retried_as_one_digit(self):
        atlas = cv2.imread(str(FIXTURES / "green-power-pairs.png"))
        ten, _, _, eleven = np.split(atlas, 8)[:4]
        for shield, radius, split in ((ten, 10, 19), (eleven, 7, 13)):
            for side in (slice(None, split), slice(split, None)):
                # An orange cover can imitate the background of a single 1.
                for cover in ((0, 0, 0), (30, 98, 221)):
                    with self.subTest(radius=radius, side=side, cover=cover):
                        partial = shield.copy()
                        partial[:, side] = cover
                        with patch("src.vision.screen_reader.number", return_value=1) as retry:
                            self.assertIsNone(badge_number(partial, radius + 4, radius + 8, radius, "power", -9, 40,
                                                           self.templates))
                            retry.assert_not_called()

    def test_green_power_pairs_require_three_agreeing_readings_without_conflicts(self):
        ten = np.split(cv2.imread(str(FIXTURES / "green-power-pairs.png")), 8)[0]
        for readings in ((10, 10, None, None, None, None, None), (10, 10, 10, 11, None, None, None)):
            with self.subTest(readings=readings), patch.object(self.templates, "_lane_value", side_effect=readings):
                self.assertIsNone(badge_number(ten, 14, 18, 10, "power", -9, 40, self.templates, use_ocr=False))

    def test_power_with_nearby_glow_offset_digit_and_green_buff_without_ocr(self):
        # Scarlet Witch, Iceman and America Chavez from dAjFvP 002, PTUXCE 001 and hwELqM 011.
        # The second set comes from placement series match 3, placement trial and vision trial.
        atlas = cv2.imread(str(FIXTURES / "offset-power-badges.png"))
        cases = ((7, 3), (10, 2), (10, 3)) * 2
        for index, (shield, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index, expected=expected):
                self.assertEqual(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_offset_power_keeps_a_faint_sign_aligned_with_the_digit(self):
        atlas = cv2.imread(str(FIXTURES / "offset-power-badges.png"))
        shield = np.split(atlas, 6)[1]
        shield[16:18, 7:14] = (190, 210, 220)
        self.assertIsNone(badge_number(shield, 14, 18, 10, "power", -9, 40, self.templates, use_ocr=False))

    def test_green_power_retry_cannot_supply_missing_votes_or_override_a_clear_loop(self):
        atlas = cv2.imread(str(FIXTURES / "shang-chi-power.png"))
        closed, faint = np.split(atlas, 13)[-2:]
        # Strengthen the top-right stroke so both 8 and 6 survive at different thresholds.
        closed[13, 13:15, 1] = 190
        # Only two thresholds still read 6 directly on the lower-contrast badge.
        faint[:, :, 1] = np.minimum(faint[:, :, 1], 220)
        for name, shield in (("conflicting", closed), ("faint", faint)):
            with self.subTest(case=name):
                self.assertIsNone(badge_number(shield, 10, 14, 6, "power", -9, 40, self.templates, use_ocr=False))

    def test_hand_power_retry_requires_shield_on_both_sides(self):
        atlas = cv2.imread(str(FIXTURES / "shang-chi-power.png"))
        for index, radius in ((0, 7), (5, 10)):
            shield = atlas[37 * index:37 * (index + 1)].copy()
            hsv = cv2.cvtColor(shield, cv2.COLOR_BGR2HSV)
            orange = cv2.inRange(hsv, (5, 96, 70), (34, 255, 255))
            for side in (slice(None, radius + 4), slice(radius + 4, None)):
                with self.subTest(index=index, side=side):
                    partial = shield.copy()
                    partial[:, side][orange[:, side] > 0] = 0
                    self.assertIsNone(badge_number(partial, radius + 4, radius + 8, radius, "power", -9, 40,
                                                   self.templates, use_ocr=False))

    def test_hand_power_retry_does_not_drop_a_faint_minus(self):
        atlas = cv2.imread(str(FIXTURES / "shang-chi-power.png"))
        for index, radius, color in ((3, 7, (210, 210, 210)), (5, 10, (50, 140, 50))):
            with self.subTest(index=index):
                shield = atlas[37 * index:37 * (index + 1)].copy()
                shield[radius + 8:radius + 10, 5:10] = color
                self.assertIsNone(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                               self.templates, use_ocr=False))

    def test_devil_dinosaur_power_from_playable_and_dimmed_shields_without_ocr(self):
        # Original crops from seven matches, padded to 29 x 37. Each pair is (badge radius, Power).
        playable = (
            (6, 16), (6, 16), (6, 16), (9, 12), (6, 20), (6, 16), (9, 12),
            (6, 16), (6, 16), (6, 16), (6, 16), (6, 16), (6, 16), (10, 11), (10, 11),
        )
        dimmed = ((7, 14), (9, 12), (6, 20), (7, 18), (10, 8), (9, 13), (10, 9))
        atlas = cv2.imread(str(FIXTURES / "devil-dinosaur-power.png"))
        cases = playable + dimmed
        for index, (patch, (radius, expected)) in enumerate(zip(np.split(atlas, len(cases)), cases, strict=True)):
            with self.subTest(index=index, expected=expected):
                value = badge_number(patch, radius + 4, radius + 8, radius, "power", -9, 40,
                                     self.templates, use_ocr=False)
                self.assertEqual(value, expected)

    def test_gold_pairs_with_a_narrow_contrast_range_without_ocr(self):
        # Continued decision trace 002 and 004, then dAjFvP 008.
        atlas = cv2.imread(str(FIXTURES / "gold-power-pairs.png"))
        for shield, (radius, expected) in zip(np.split(atlas, 3), ((9, 16), (6, 20), (9, 16)), strict=True):
            with self.subTest(radius=radius, expected=expected):
                self.assertEqual(badge_number(shield, radius + 4, radius + 8, radius, "power", -9, 40,
                                              self.templates, use_ocr=False), expected)

    def test_gold_pair_retry_must_confirm_the_only_reading_without_conflicts(self):
        shield = cv2.imread(str(FIXTURES / "gold-power-pairs.png"))[:35, :27]
        pair = (False, [np.zeros((20, 16)), np.zeros((20, 16))])
        for extra in ([None, None], [16, 18]):
            with self.subTest(extra=extra), patch("src.vision.badges.number_glyphs", return_value=pair), patch.object(
                self.templates, "_lane_value", side_effect=[None, None, 16, None, None] + extra,
            ):
                self.assertIsNone(badge_number(shield, 13, 17, 9, "power", -9, 40, self.templates, use_ocr=False))

    def test_orange_cover_cannot_turn_gold_sixteen_into_six(self):
        atlas = cv2.imread(str(FIXTURES / "gold-power-pairs.png"))
        for index, cut in ((0, 10), (2, 11)):
            with self.subTest(index=index), patch("src.vision.screen_reader.number", return_value=6) as retry:
                partial = np.split(atlas, 3)[index].copy()
                partial[:, :cut] = (30, 98, 221)
                self.assertIsNone(badge_number(partial, 13, 17, 9, "power", -9, 40, self.templates))
                retry.assert_not_called()

    def test_partly_hidden_gold_power_cannot_become_a_single_digit(self):
        atlas = cv2.imread(str(FIXTURES / "devil-dinosaur-power.png"))
        for index, radius in ((0, 6), (3, 9), (4, 6), (13, 10)):
            x, y = radius + 4, radius + 8
            for side in (slice(None, x), slice(x + 1, None)):
                with self.subTest(index=index, side=side):
                    partial = atlas[37 * index:37 * (index + 1)].copy()
                    partial[:, side] = 0
                    self.assertIsNone(badge_number(partial, x, y, radius, "power", -9, 40, self.templates, use_ocr=False))

        # The units digit of 20 is still readable by itself after the 2 is covered.
        partial = np.split(atlas, 22)[4].copy()
        partial[:, :10] = 0
        with patch("src.vision.screen_reader.number", return_value=0) as retry:
            self.assertIsNone(badge_number(partial, 10, 14, 6, "power", -9, 40, self.templates))
            retry.assert_not_called()

        # A thin leading 1 alone covers less than the usual gold detection threshold.
        partial = np.split(atlas, 22)[0].copy()
        partial[:, 10:] = 0
        with patch("src.vision.screen_reader.number", return_value=1) as retry:
            self.assertIsNone(badge_number(partial, 10, 14, 6, "power", -9, 40, self.templates))
            retry.assert_not_called()

    def test_conflicting_gold_digits_remain_unknown(self):
        shield = cv2.imread(str(FIXTURES / "devil-dinosaur-power.png"))[:29, :21]
        pair = (False, [np.zeros((20, 16)), np.zeros((20, 16))])
        with patch("src.vision.badges.number_glyphs", return_value=pair), patch.object(
            self.templates, "_lane_value", side_effect=[16, 16, 18, 16, None],
        ):
            self.assertIsNone(badge_number(shield, 10, 14, 6, "power", -9, 40, self.templates, use_ocr=False))

    def test_blue_glow_above_card_does_not_hide_the_cost(self):
        frame = self.placement_frame("open")
        with patch("src.vision.screen_reader.number", return_value=None):
            hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
        self.assertEqual([card.cost for card in hand], [5, 2, 4, 6, 5, 2])

    def test_read_card_abilities_and_location_effect_from_captured_frames(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        cards = reader.read(self.turn_four_frame())
        self.assertEqual(cards.hand[0].card_id, "morph")
        self.assertEqual(cards.hand[1].card_id, "moon_girl")
        self.assertIsNone(cards.hand[2].card_id)
        self.assertEqual(cards.hand[3].card_id, "ironheart")
        self.assertEqual(cards.observation.plays[0].card_id, "morph")
        state = reader.read(self.placement_frame("kyln"))
        self.assertEqual(state.observation.locations, ("stark_tower", "kyln", "central_park"))
        record = decision_record(state, [(None, 0)], False)
        self.assertEqual(record["lane_access"][1]["effect"]["limit"], 4)
        self.assertEqual(record["detected_cards"][0]["ability"]["kind"], "afflict_enemy_lane")

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_ironheart_counts_unnamed_allies_and_logs_only_offered_plays(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        frame = self.turn_four_frame()
        # Pair the captured Ironheart hand with three occupied slots from Savage Land.
        frame[389:697, 78:238] = np.hsplit(cv2.imread(str(FIXTURES / "savage-land.png")), 6)[3]
        state = reader.read(frame)
        obs = state.observation
        self.assertEqual(obs.my_cards, ((), (), ()))
        self.assertEqual(obs.occupied_by_lane, (3, 0, 0))
        play = next(p for p in obs.plays if p.card_id == "ironheart" and p.lane == 1)
        record = decision_record(state, [(play, 1), (None, 0)], False)
        entry, = record["ironheart_projections"]
        self.assertEqual((entry["slot"], entry["lane"]), (4, 2))
        self.assertEqual(entry["reveals"], [{
            "order": 1, "lane": 2, "eligible_by_lane": (3, 0, 0), "triggers": 1, "random_targets": True,
            "unlocated_allies": 0,
        }])
        self.assertEqual(entry["guaranteed_bonus_by_lane"], (6, 0, 0))
        self.assertEqual(entry["outcomes"][0]["ways"], 3)
        self.assertEqual(record["lane_margins"], obs.margins)
        self.assertEqual(decision_record(state, [(None, 1)], True)["ironheart_projections"], [])

    def test_replay_reads_cable_and_medusa_at_different_hand_positions(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        image = cv2.imread(str(FIXTURES / "replay-hand-identities.png"))
        strips = np.split(image, 3)
        for strip, slot, expected in zip(strips, (2, 5, 4), ("cable", "medusa", "medusa")):
            with self.subTest(slot=slot, card=expected):
                top = round(0.745 * 936)
                frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
                hand = read_hand(frame, self.config, read_numbers=False)
                reader.identify_hand(frame, hand)
                self.assertEqual(hand[slot - 1].card_id, expected)
        self.assertEqual(card_record("medusa")["name"], "Medusa")

    def test_compact_hands_identify_sauron_and_zombie_scarlet_witch_from_art(self):
        # PTUXCE frames 013–015. The rightmost cards shift as the hand shrinks.
        atlas = cv2.imread(str(FIXTURES / "compact-hand-names.png"))
        identity = CardIdentity(ROOT / "config/deck_signatures.npz")
        for strip, count in zip(np.split(atlas, 3), (7, 6, 5), strict=True):
            with self.subTest(count=count):
                frame = np.zeros((936, 631, 3), dtype=np.uint8)
                frame[697:825, 88:544] = strip
                hand = read_hand(frame, self.config, read_numbers=False)
                self.assertEqual(len(hand), count)
                names = [identity.read(frame, card) for card in hand]
                self.assertEqual(names[-1], "sauron")
                self.assertEqual(names.count("sauron"), 1)
                self.assertEqual(names.count("zombie_scarlet_witch"), int(count > 5))
                if count > 5:
                    self.assertEqual(names[-2], "zombie_scarlet_witch")

    def test_full_hand_art_identifies_agent_13_without_numbers_or_name_ocr(self):
        # dAjFvP 009 and 011, TfGIzw 012, then a dimmed Moon Girl from dAjFvP 004.
        cases = ((5, "agent_13"), (4, "agent_13"), (7, "agent_13"), (2, "moon_girl"))
        atlas = cv2.imread(str(FIXTURES / "agent-13-full-hands.png"))
        identity = CardIdentity(ROOT / "config/deck_signatures.npz")
        for strip, (slot, expected) in zip(np.split(atlas, len(cases)), cases, strict=True):
            with self.subTest(slot=slot, expected=expected):
                frame = np.zeros((936, 631, 3), dtype=np.uint8)
                frame[697:825, 88:544] = strip
                hand = read_hand(frame, self.config, read_numbers=False)
                self.assertEqual(len(hand), 7)
                names = [identity.read(frame, card) for card in hand]
                self.assertEqual(names[slot - 1], expected)
                self.assertEqual(names.count("agent_13"), int(expected == "agent_13"))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_full_hand_agent_13_restores_dinosaur_power_in_decision_log(self):
        # Pair the dAjFvP 011 hand with turn controls and a revealed Dinosaur on each side.
        frame = self.turn_four_frame()
        frame[697:825] = 0
        frame[697:825, 88:544] = np.split(cv2.imread(str(FIXTURES / "agent-13-full-hands.png")), 4)[1]
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        state = reader.read(frame)
        dino = RevealedCard(0, "devil_dinosaur", 16)
        obs = replace(state.observation, my_cards=((dino,), (), (dino,)))
        log = decision_record(replace(state, observation=obs), Policy.fresh().rank(obs), False)
        agent = log["detected_cards"][3]
        self.assertEqual((agent["card_id"], agent["cost"], agent["power"]), ("agent_13", 1, 6))
        choices = {p["slot"]: p for p in log["devil_dinosaur_projections"] if p["lane"] == 3}
        self.assertEqual(choices[4]["hand_size_after"], 7)
        self.assertEqual(choices[4]["revealed_power_change"], (0, 0, 0))
        self.assertEqual(choices[3]["revealed_power_change"], (-2, 0, -2))  # Armor

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_fanned_hand_ignores_orange_art_and_keeps_faint_sixth_badge(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        strips = np.split(cv2.imread(str(FIXTURES / "fanned-hand-badges.png")), 2)
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        frame[697:837, 88:544] = strips[0]
        hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
        reader.identify_hand(frame, hand)
        self.assertEqual((hand[0].card_id, hand[0].power), ("iceman", 2))

        frame[697:837, 88:544] = strips[1]
        hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
        reader.identify_hand(frame, hand)
        self.assertEqual([(c.card_id, c.cost, c.power) for c in hand if c.playable],
                         [("shang_chi", 4, 3), ("devil_dinosaur", 5, 16), ("spider_woman", 5, 9)] * 2
                         + [("agent_13", 1, 4)])

        # A gap without any blue badge must not create a playable card.
        frame[726:749, 401:419] = 0
        self.assertEqual(len(read_hand(frame, self.config, read_numbers=False)), 6)

    def test_kazar_hand_names_costs_and_power_without_ocr(self):
        # 174824 decisions 003, 005, 008, 010, 012 and 160441 decision 010.
        *strips, vulture = np.split(cv2.imread(str(FIXTURES / "kazar-hands.png")), 7)
        expected = (
            [("angela", 2, 3), ("squirrel_girl", 1, 2)],
            [("squirrel_girl", 1, 2), ("ant_man", 1, 1)],
            [("ka_zar", 4, 6), ("america_chavez", 1, 2)],
            [("blue_marvel", 5, 4), ("america_chavez", 1, 2), ("bishop", 3, 2)],
            [("america_chavez", 1, 2), ("bishop", 3, 2), ("strong_guy", 3, 4)],
            [("sentinel", 1, 3), ("sentinel", 1, 3), ("blade", 0, 3)],
        )
        identity = CardIdentity(ROOT / "config/deck_signatures.npz")
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        for i, (strip, labels) in enumerate(zip(strips, expected, strict=True)):
            frame[697:839, 122:511] = strip
            with self.subTest(index=i), patch("src.vision.screen_reader.number", return_value=None):
                hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
                self.assertEqual([(identity.read(frame, c), c.cost, c.power) for c in hand if c.playable], labels)
        # The Blade reference also matches part of Vulture's wing (153659, 008).
        frame[697:839, 122:511] = vulture
        hand = read_hand(frame, self.config, read_numbers=False)
        first_playable = next(card for card in hand if card.playable)
        self.assertEqual(identity.read(frame, first_playable), "vulture")

    def test_kazar_white_badges_keep_faint_signs_and_leading_digits(self):
        strips = np.split(cv2.imread(str(FIXTURES / "kazar-hands.png")), 7)
        for index, x, y, radius in ((1, 480, 725, 10), (3, 434, 721, 9), (4, 344, 717, 10)):
            dx, dy = radius + 4, radius + 8
            shield = strips[index][y - 697 - dy:y - 697 + dy + 1, x - 122 - dx:x - 122 + dx + 1]
            for color in ((198, 198, 198), (155, 235, 255)):
                for mark in (np.s_[17:19, 6:11], np.s_[12:24, 7:10]):
                    partial = shield.copy()
                    partial[mark] = color
                    with self.subTest(index=index, color=color, mark=mark):
                        self.assertIsNone(badge_number(partial, dx, dy, radius, "power", -9, 40,
                                                       self.templates, use_ocr=False))

    def test_dark_dimension_ocr_does_not_lock_placements(self):
        rule = "CARDSTHERE ARE,NOT REVEALED UNTIL THE GAME ENDS."
        for title in ("DARK DIMENSION", "DARK DIMENSION:", "DATK DIMENSION"):
            self.assertEqual(location_identity([title, rule])[0], "dark_dimension")
        self.assertIsNone(location_identity(["DATK DIMENSION"])[0])
        self.assertNotIn("dark_dimension", LOCATION_CARD_RESTRICTIONS)

    def test_replay_reads_shang_chi_at_edge_of_seven_card_hand(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        strip = cv2.imread(str(FIXTURES / "shang-chi-seven-card-hand.png"))
        top = round(0.745 * 936)
        frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
        with patch("src.vision.screen_reader.number", return_value=None):
            hand = read_hand(frame, self.config, read_numbers=True, templates=self.templates)
        self.assertEqual(len(hand), 7)
        self.assertEqual([card.power for card in hand], [3, 8, 7, 3, 3, 8, 4])
        reader.identify_hand(frame, hand)
        self.assertEqual(hand[0].card_id, "shang_chi")

    def test_replay_reads_shang_chi_in_middle_and_both_sentinels(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        image = cv2.imread(str(FIXTURES / "shang-chi-sentinel-hands.png"))
        expected = (
            (6, {4: "shang_chi", 5: "sentinel"}),
            (7, {4: "sentinel", 7: "sentinel"}),
            (6, {6: "sentinel"}),
        )
        for strip, (hand_size, slots) in zip(np.split(image, 3), expected, strict=True):
            with self.subTest(hand_size=hand_size, slots=slots):
                top = round(0.745 * 936)
                frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
                hand = read_hand(frame, self.config, read_numbers=False)
                self.assertEqual(len(hand), hand_size)
                reader.identify_hand(frame, hand)
                self.assertEqual({slot: hand[slot - 1].card_id for slot in slots}, slots)
        self.assertEqual(card_record("sentinel")["name"], "Sentinel")

    def test_replay_reads_cable_vulture_and_loki_before_their_placements(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        image = cv2.imread(str(FIXTURES / "cable-vulture-loki-hands.png"))
        expected = ({6: "cable"}, {5: "vulture"}, {4: "loki"})
        for strip, slots in zip(np.split(image, 3), expected, strict=True):
            with self.subTest(slots=slots):
                top = round(0.745 * 936)
                frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
                hand = read_hand(frame, self.config, read_numbers=False)
                reader.identify_hand(frame, hand)
                self.assertEqual({slot: hand[slot - 1].card_id for slot in slots}, slots)

    def test_replay_reads_revealed_opponent_cards_and_power_per_lane(self):
        reader = ScreenReader(
            self.config, self.templates, opponent_board=OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        atlas = cv2.imread(str(FIXTURES / "revealed-opponent-boards.png"))
        cases = []
        for strip in np.split(atlas, 4):
            frame = np.zeros((936, 631, 3), dtype=np.uint8)
            height, width = strip.shape[:2]
            frame[180:180 + height, 76:76 + width] = strip
            cases.append(lane_access_record(reader.read_lane_access(frame, None)))

        self.assertEqual(
            [(c["name"], c["power"]) for c in cases[0][0]["enemy_cards"]],
            [("Groot", 6), ("Quicksilver", 2), ("Scarlet Witch", 6), ("Nightcrawler", 4)],
        )
        self.assertEqual(
            [(c["name"], c["power"]) for c in cases[0][1]["enemy_cards"]],
            [("Nightcrawler", 3), ("Nakia", 4)],
        )
        self.assertEqual(cases[1][2]["enemy_cards"], [{"slot": 2, "card_id": "namor", "name": "Namor", "power": 11}])
        self.assertTrue(all(not lane["enemy_cards"] for lane in cases[2]))
        # The right lane shows a card back above these two revealed cards.
        self.assertEqual([card["slot"] for card in cases[3][2]["enemy_cards"]], [1, 2])

    def opponent_frame(self, strip):
        areas = [lane["enemy_cards_area"] for lane in self.config["lanes"]]
        x = round(min(area[0] for area in areas) * 631)
        y = round(min(area[1] for area in areas) * 936)
        frame = np.zeros((936, 631, 3), dtype=np.uint8)
        frame[y:y + len(strip), x:x + strip.shape[1]] = strip
        return frame

    def test_ranked_opponent_names_match_art_without_ocr_or_memory(self):
        board = OpponentBoardReader(ROOT / "config/opponent_signatures.npz")
        atlas = cv2.imread(str(FIXTURES / "opponent-power.png"))
        # The first four strips come from decisions 008, 011, 013 and 014.
        # The five new art samples come from decision 015.
        final = [["Morbius"], ["Blade", "Jessica Jones", "Onslaught"], ["Jessica Jones", "Quicksilver"]]
        expected = (
            [[], ["Jessica Jones"], ["Quicksilver"]],
            [["Morbius"], ["Jessica Jones"], ["Jessica Jones", "Quicksilver"]],
            final,
            final,
        )
        ocr = Mock(side_effect=AssertionError("Expected a match from card artwork"))
        for decision, strip, names in zip((8, 11, 13, 14), np.split(atlas, 5)[:4], expected, strict=True):
            with self.subTest(decision=decision):
                frame = self.opponent_frame(strip)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                lanes = [board.read_lane(frame, hsv, lane["enemy_card_slots"], ocr) for lane in self.config["lanes"]]
                self.assertEqual([[card_record(c.card_id)["name"] for c in cards] for cards in lanes], names)

    def test_ranked_opponent_art_after_slot_changes_and_overlapping_nameplates(self):
        board = OpponentBoardReader(ROOT / "config/opponent_signatures.npz")
        movement = np.split(cv2.imread(str(FIXTURES / "board-memory.png")), 5)
        final = np.split(cv2.imread(str(FIXTURES / "opponent-power.png")), 5)[-1]
        # hwELqM decisions 005, 008 and 014. Calibration used 006 and 013.
        cases = (
            (movement[1], 0, {3: ("scarlet_witch", 3)}),
            (movement[4], 0, {0: ("scarlet_witch", 3)}),
            (movement[4], 1, {0: ("uatu", 2)}),
            (final, 0, {0: ("scarlet_witch", 3)}),
            (final, 2, {2: ("hawkeye", 1), 3: ("america_chavez", 1)}),
        )
        ocr = Mock(side_effect=AssertionError("Expected a match from card artwork"))
        for strip, lane, expected in cases:
            with self.subTest(lane=lane, expected=expected):
                frame = self.opponent_frame(strip)
                slots = self.config["lanes"][lane]["enemy_card_slots"]
                cards = board.read_lane(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), slots, ocr)
                actual = {c.slot_index: (c.card_id, c.power) for c in cards if c.slot_index in expected}
                self.assertEqual(actual, expected)

    def test_ranked_opponent_nameplates_require_the_complete_name(self):
        self.assertEqual(read_card_name(["JESSICA", "JONES"]), "jessica_jones")
        for name in ("Morbius", "Blade", "Onslaught", "Hawkeye", "Armor", "Cosmo", "Colossus"):
            self.assertEqual(read_card_name([name.upper()]), name.lower())
        self.assertEqual(card_record("hawkeye")["name"], "Hawkeye")
        self.assertIsNone(read_card_name(["JESSICA"]))
        self.assertIsNone(read_card_name(["BLADE", "RUNNER"]))
        self.assertIsNone(read_card_name(["CRIMSON COSMOS"]))

    def test_shifted_opponent_shield_requires_matching_art(self):
        board = OpponentBoardReader(ROOT / "config/opponent_signatures.npz")
        # hwELqM frames 003 and 011, each slot anchored at (65, 40).
        atlas = cv2.imread(str(FIXTURES / "shifted-opponent-badges.png"))
        crops = np.hsplit(atlas, 3)
        expected = (("nightcrawler", 3), ("medusa", 2), ("america_chavez", 2))
        slots = [[65 / crops[0].shape[1], 40 / crops[0].shape[0]]]
        ocr = Mock(side_effect=AssertionError("A shifted shield needs matching artwork"))
        for image, pair in zip(crops, expected, strict=True):
            with self.subTest(card=pair[0]):
                hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
                self.assertIsNone(board.read_badge(hsv, 65, 40)[0])
                card, = board.read_lane(image, hsv, slots, ocr)
                self.assertTrue(card.rechecked_badge)
                self.assertEqual((card.card_id, card.power), pair)

        # A visible shield by itself must not create a card in an empty slot.
        masked = crops[-1].copy()
        masked[64:110, :55] = 0
        hsv = cv2.cvtColor(masked, cv2.COLOR_BGR2HSV)
        self.assertIsNotNone(board.read_badge(hsv, 65, 50)[0])
        self.assertEqual(board.read_lane(masked, hsv, slots, ocr), ())

    def test_bright_digit_requires_distinct_agreeing_masks_on_the_same_shield(self):
        board = OpponentBoardReader(ROOT / "config/opponent_signatures.npz")
        atlas = cv2.imread(str(FIXTURES / "shifted-opponent-badges.png"))
        hsv = cv2.cvtColor(np.hsplit(atlas, 3)[1], cv2.COLOR_BGR2HSV)
        original = board_badge(hsv, 65, 50)
        strict = board_badge(hsv, 65, 50, strict=True)
        a, b = [board_badge(hsv, 65, 50, strict=True, bright_floor=t) for t in (215, 225)]
        self.assertEqual((board.power(a), board.power(b)), (2, 2))
        three = replace(b, digits=(board.digit_samples[board.digit_labels == 3][0],))
        cases = (
            ("agreement", [a, b, None, None], 2),
            ("one shape", [a, a, None, None], None),
            ("conflict", [a, b, three, None], None),
            ("different center", [a, replace(b, x=original.x + 3), None, None], None),
            ("different sign", [replace(a, negative=True), replace(b, negative=True), None, None], None),
            ("two digits", [replace(a, digits=a.digits * 2), replace(b, digits=b.digits * 2), None, None], None),
        )
        for case, candidates, expected in cases:
            with self.subTest(case=case), patch(
                "src.vision.opponent_board.board_badge", side_effect=[original, strict, *candidates],
            ):
                badge, power = board.read_badge(hsv, 65, 50)
                self.assertIs(badge, original)
                self.assertEqual(power, expected)

    def test_opponent_power_preserves_tens_and_shang_chi_targets_without_name_ocr(self):
        reader = ScreenReader(
            self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
            OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        # Ranked opponent strips paired with a separate captured hand containing Shang-Chi.
        atlas = cv2.imread(str(FIXTURES / "opponent-power.png"))
        controls = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        final = [[(2, 1)], [(1, 3), (2, 10), (4, 9)], [(1, 10), (2, 2)]]
        cases = (
            ("tinted shield", [[], [(2, 5)], [(2, 2)]], set()),
            ("negative", [[(2, -1)], [(2, 10)], [(1, 5), (2, 2)]], {1}),
            ("final 013", final, {1, 2}),
            ("final 014", final, {1, 2}),
            ("red zero", [
                [(1, 3), (2, 1), (4, 2)],  # Medusa's shifted shield has a faint outline around the 2.
                [(1, 2), (2, 1), (3, 4), (4, 3)],
                [(1, 4), (2, 0), (3, 1), (4, 1)],
            ], set()),
        )
        for strip, (decision, expected, targets) in zip(np.split(atlas, len(cases)), cases, strict=True):
            # Supply only the two button labels. All card names and numbers must come from pixels.
            ui = chain([["END TURN", "5/6"], ["RETREAT"]], repeat([]))
            with self.subTest(decision=decision), patch("src.vision.screen_reader.read_text", side_effect=ui):
                frame = self.opponent_frame(strip)
                frame[-len(controls):] = controls
                state = reader.read(frame)
                lanes = lane_access_record(state.lanes)
                actual = [[(c["slot"], c["power"]) for c in lane["enemy_cards"]] for lane in lanes]
                self.assertEqual(actual, expected)
                obs = state.observation
                self.assertEqual(obs.enemy_cards, tuple(lane.enemy_cards for lane in state.lanes))
                plays = [play for play in obs.plays if play.card_id == "shang_chi"]
                self.assertEqual({play.lane for play in plays}, {0, 1, 2})
                self.assertEqual({play.lane for play in plays if has_high_power_target(obs, play)}, targets)

    def test_shang_chi_trace_distinguishes_playable_lanes_from_targets(self):
        reader = ScreenReader(
            self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
            OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        # Pair two captured 10-Power cards with a captured hand. Supply the
        # location titles as OCR input to isolate the policy from Vision.
        strip = np.split(cv2.imread(str(FIXTURES / "opponent-power.png")), 5)[2]
        frame = self.opponent_frame(strip)
        controls = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        frame[-len(controls):] = controls
        for title, expected in (
            ("WAKANDA", [3]), ("KNOWHERE", [3]), ("DEEP SPACE", [3]),
            ("WAKANDAN EMBASSY", [2, 3]), ("ISLE OF SILENCE", [2, 3]),
        ):
            ui = chain([["END TURN", "5/6"], ["RETREAT"]], repeat([]))
            panels = iter([[], [title], []])

            def ocr(image, scale=2, *, fallback=None):
                return next(panels) if fallback is location_text else next(ui)

            with self.subTest(location=title), patch("src.vision.screen_reader.read_text", side_effect=ocr):
                state = reader.read(frame)
                policy = Policy.fresh(OPPONENT_FEATURE_VERSION)
                policy.weights[5] = 1
                ranked = policy.rank(state.observation)
                record = decision_record(state, ranked, retry=False)
                card, = [c for c in record["detected_cards"] if c["card_id"] == "shang_chi"]
                self.assertEqual(card["eligible_lanes"], [1, 2, 3])
                self.assertEqual(card["target_lanes"], expected)
                best_shang = next(p for p, _ in ranked if p and p.card_id == "shang_chi")
                self.assertIn(best_shang.lane + 1, expected)
                self.assertEqual(record["baxter_projections"], [])
                projections = {p["lane"]: p for p in record["shang_chi_projections"]}
                self.assertEqual(set(projections), {1, 2, 3})
                for lane, item in projections.items():
                    destroyed = 10 if lane in expected else 0
                    self.assertEqual(item["destroyed_enemy_power"], destroyed)
                    self.assertEqual(item["projected_margins"][lane - 1], record["lane_margins"][lane - 1] + 3 + destroyed)

    def test_opponent_power_separates_ten_from_eight_and_eleven_on_other_boards(self):
        reader = OpponentBoardReader(ROOT / "config/opponent_signatures.npz")
        atlas = cv2.imread(str(FIXTURES / "revealed-opponent-boards.png"))
        boards = np.split(atlas, 4)
        for index, lane, expected in ((1, 2, [11]), (2, 0, []), (3, 0, [10, 8, 3, 5])):
            with self.subTest(board=index, lane=lane):
                frame = np.zeros((936, 631, 3), dtype=np.uint8)
                strip = boards[index]
                frame[180:180 + len(strip), 76:76 + strip.shape[1]] = strip
                slots = self.config["lanes"][lane]["enemy_card_slots"]
                cards = reader.read_lane(frame, cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), slots, lambda *_: [])
                self.assertEqual([card.power for card in cards], expected)

    def test_replay_reads_opponent_badges_near_card_effects_without_clipping(self):
        reader = ScreenReader(
            self.config, self.templates, opponent_board=OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        atlas = cv2.imread(str(FIXTURES / "opponent-board-overlap.png"))
        baseline = [[("Raptor", 1), ("Raptor", 1)], [("Rocket Raccoon", 1), ("Colossus", 4)], []]
        after_effect = [
            [("Raptor", 1), ("Raptor", 1), ("Klaw", 3)],
            [("Rocket Raccoon", 1), ("Colossus", 4), ("Wong", 2)],
            [],
        ]
        for strip, expected in zip(np.split(atlas, 2), (baseline, after_effect), strict=True):
            frame = self.opponent_frame(strip)
            log = lane_access_record(reader.read_lane_access(frame, 6))
            self.assertEqual([[(c["name"], c["power"]) for c in lane["enemy_cards"]] for lane in log], expected)

    def test_observation_passes_revealed_opponent_cards_to_the_policy_by_lane(self):
        reader = ScreenReader(
            self.config, self.templates, opponent_board=OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
        frame = cv2.imread(str(ROOT / "assets/debug_captures/snap_raw.png"))
        state = reader.read(frame)
        self.assertEqual(state.phase, GamePhase.MY_TURN)
        self.assertEqual(state.observation.enemy_cards, tuple(lane.enemy_cards for lane in state.lanes))
        self.assertEqual(
            [[(card.card_id, card.power) for card in lane] for lane in state.observation.enemy_cards],
            [[("gamora", 8), ("quicksilver", 2)], [("punisher", 6)], [("thing", 7)]],
        )

    def test_replayed_location_ocr_keeps_title_and_catalogues_the_effect(self):
        cases = (
            ("ELONING VATS", "AFTER YOU PLAY A CARD HERE, ADD A COPY TO YOUR HAND.",
             "cloning_vats", "Cloning Vats", "copy_play_to_hand", 0, 1),
            ("GLONING VATS", "ATTER YOU PLAY A CARD HERE,ADD A COPY TO YOUR HAND.",
             "cloning_vats", "Cloning Vats", "copy_play_to_hand", 0, 1),
            ("ELYSIUM,", "CARDS COST 1 LESS.",
             "elysium", "Elysium", "discount_hand_cards", -1, 0),
            ("SEWER SYSTEM", "CARDS HERE HAVE -1. POWER.",
             "sewer_system", "Sewer System", "drain_location_power", -1, 0),
            ("NECROSHA", "CARDS HERE HAVE -2 POWER.",
             "necrosha", "Necrosha", "drain_location_power", -2, 0),
            ("THIE WISKELIAN", "FILL EACH PLAYER'S HAND WITH RANDOM CARDS.",
             "the_triskelion", "The Triskelion", "fill_hands", 0, 0),
            ("JOTUNHEIM", "END OF TURN: CARDS HERE LOSE 1 POWER.",
             "jotunheim", "Jotunheim", "drain_location_power", -1, 0),
            ("GENOSHA", "AFTER TURN 5, ALL BUT YOUR HIGHEST-COST HERE ARE DESTROYED.",
             "genosha", "Genosha", "destroy_lower_cost_allies", 0, 5),
            ("SAVAGE LAND", "ADD TWO RAPTORS ON EACH SIDE OF THIS LOCATION.",
             "savage_land", "Savage Land", "add_tokens", 2, 0),
            ("SAVAGE LAAD", "ADD TWO RAPTORS ON EACH SIDE OF THIS LOCATION.",
             "savage_land", "Savage Land", "add_tokens", 2, 0),
            ("BAXTAR BUILDING", "WHDEVER IS WINNING THIS LOCATION GETS +4 POWER AR THE OTHERS.",
             "baxter_building", "Baxter Building", "buff_other_lanes_if_winning", 4, 0),
        )
        for title, rule, card_id, name, kind, amount, limit in cases:
            with self.subTest(location=name):
                self.assertEqual(location_identity([title, rule]), (card_id, title, rule))
                lane = LaneState(0, location_id=card_id, location_title_read=title, location_rule_read=rule)
                record, = lane_access_record((lane,))
                self.assertEqual((record["location"], record["location_ocr"], record["effect_ocr"]), (name, title, rule))
                effect = record["effect"]
                self.assertEqual((effect["kind"], effect["amount"], effect["limit"]), (kind, amount, limit))
        self.assertIsNone(location_identity(["ELONING VATS", "COPIES GO TO THE OTHER LOCATION."])[0])

    def test_noisy_location_titles_require_the_matching_rule(self):
        copy = "ATTER YOU PLAY A CARD HERE, ADD A COPY TO ANOTHER LOCATION."
        self.assertEqual(location_identity(["SINISTER LONDON", copy])[0], "sinister_london")
        self.assertIsNone(location_identity(["GLONING VATS", copy])[0])
        self.assertIsNone(location_identity(["GLONING VATS"])[0])
        self.assertIsNone(location_identity(["THE WISKELIAN", "DRAW A CARD."])[0])
        self.assertIsNone(location_identity(["SAVAGE LAAD"])[0])
        self.assertIsNone(location_identity(["SAVAGE LAAD", "ADD A SQUIRREL TO EACH LOCATION."])[0])
        self.assertIsNone(location_identity(["BAXTAR BUILDING"])[0])
        self.assertIsNone(location_identity([
            "BAXTAR BUILDING", "WHOEVER IS WINNING THIS LOCATION GETS -4 POWER AT THE OTHERS.",
        ])[0])
        self.assertIsNone(location_identity(["WILL BE REVEALED", "NEXT TURN."])[0])
        self.assertEqual(location_identity([
            "THE WISKELIAN", "Fill each player’s hand", "with random cards.",
        ])[0], "the_triskelion")

    def test_ranked_locations_preserve_displayed_costs_across_all_lanes(self):
        # Replay the discounted hand with captured 3-Energy controls and the
        # recorded OCR output. Read the Cost badges directly from the image.
        frame = self.turn_four_frame()
        strip = np.split(cv2.imread(str(FIXTURES / "hand-cost-badges.png")), 7)[0]
        top = round(self.config["hand"]["band"][1] * frame.shape[0])
        frame[top:top + len(strip)] = strip
        lines = [
            ["END TURN", "3/6"], ["RETREAT"],
            ["SEWER SYSTEM", "CARDS HERE HAVE -1 POWER."],
            ["GLONING VATS", "ATTER YOU PLAY A", "CARD HERE,ADD A", "COPY TO YOUR HAND."],
            ["ELYSIUM,", "CARDS COST 1 LESS."],
        ]
        with (
            patch("src.vision.screen_reader.read_text", side_effect=lines),
            patch("src.vision.screen_reader.number", return_value=None),
            patch.object(self.reader, "identify_hand"),
        ):
            state = self.reader.read(frame)
        obs = state.observation
        self.assertEqual(obs.locations, ("sewer_system", "cloning_vats", "elysium"))
        self.assertEqual(obs.energy, 3)
        self.assertEqual([c.cost for c in state.hand], [3, 2, 4, 4, 0])
        for lane in range(3):
            self.assertEqual([(p.slot, p.cost) for p in obs.plays if p.lane == lane], [(0, 3), (1, 2), (4, 0)])
        records = lane_access_record(state.lanes)
        self.assertEqual([r["effect"]["timing"] for r in records], ["continuous", "after_play", "continuous"])
        self.assertEqual(records[1]["location_ocr"], "GLONING VATS")
        self.assertEqual(records[2]["location_ocr"], "ELYSIUM,")

    def placement_frame(self, name):
        # Replay a captured board with the same captured actionable hand and turn controls.
        board = cv2.imread(str(FIXTURES / f"placement-board-{name}.png"))
        controls = cv2.imread(str(FIXTURES / "placement-controls-turn5.png"))
        return np.vstack((np.zeros((346, 631, 3), dtype=np.uint8), board, controls))

    def test_open_full_and_locked_lanes_gate_real_screen_actions(self):
        cases = (
            ("open", [0, 0, 0], [None, None, None], {0, 1, 2}),
            ("two-cards", [2, 1, 2], [None, None, None], {0, 1, 2}),
            ("full", [4, 4, 3], ["full", "full", None], {2}),
            ("kyln", [3, 2, 1], [None, "locked", None], {0, 2}),
        )
        for name, counts, reasons, offered in cases:
            with self.subTest(board=name):
                state = self.reader.read(self.placement_frame(name))
                self.assertEqual(state.phase, GamePhase.MY_TURN)
                self.assertEqual(state.turn, 5)
                self.assertEqual([lane.my_card_count for lane in state.lanes], counts)
                self.assertEqual([lane.block_reason for lane in state.lanes], reasons)
                self.assertEqual({play.lane for play in state.observation.plays}, offered)

    def test_kyln_only_blocks_after_turn_four(self):
        frame = self.placement_frame("kyln")
        self.assertFalse(self.reader.read_lane_access(frame, 4)[1].locked)
        self.assertTrue(self.reader.read_lane_access(frame, 5)[1].locked)
        self.assertFalse(self.reader.read_lane_access(frame, None)[1].locked)

    def test_compound_only_offers_its_own_lane_on_turn_five_even_if_full(self):
        compound = ["AVENGERS CAMPOUND", "ON TURO 5, ALL CARDS", "MUST BE PLAYED HERE."]
        cases = (
            ("open", "4/6", [compound, [], []], {0, 1, 2}),
            ("open", "5/6", [compound, [], []], {0}),
            ("open", "5/6", [[], [], compound], {2}),
            ("full", "5/6", [[], compound, []], set()),
            ("open", "FINAL TURN", [compound, [], []], {0, 1, 2}),
            ("open", "5/6", [["NIDAVELLIR"], [], []], {0, 1, 2}),
        )
        for board, turn, panels, offered in cases:
            with (
                self.subTest(board=board, turn=turn, panels=panels),
                patch("src.vision.screen_reader.read_text", side_effect=[["END TURN", turn], ["RETREAT"], *panels]),
                patch("src.vision.screen_reader.number", return_value=None),
                patch.object(self.reader, "identify_hand"),
            ):
                state = self.reader.read(self.placement_frame(board), final_turn_hint=6)
                self.assertEqual({play.lane for play in state.observation.plays}, offered)
                if board == "full":
                    self.assertEqual([lane.block_reason for lane in state.lanes], ["locked", "full", "locked"])

    def test_lab_reopens_after_turn_five_and_respects_other_lane_rules(self):
        lab = ["MINIATURIZED LAH", "ON TURNS 3, 4,LAND", "5, NO CARDS CAN BE", "ADDED HERE."]
        frame = self.placement_frame("open")
        for turn in (None, 2, 3, 4, 5, 6):
            with self.subTest(turn=turn), patch(
                "src.vision.screen_reader.read_text", side_effect=[["WAKANDA"], ["HELLFIRE CLUB"], lab],
            ):
                left, middle, right = self.reader.read_lane_access(frame, turn)
                self.assertFalse(left.locked)
                self.assertEqual(middle.card_play_restriction, LOCATION_CARD_RESTRICTIONS["hellfire_club"])
                self.assertEqual(right.location_id, "miniaturized_lab")
                self.assertEqual(right.locked, turn in (3, 4, 5))

    def test_noisy_timed_location_titles_need_the_right_turn_and_rule(self):
        for title in ("AVENGERS CAMPAUND", "AVENGERS COMPAUND", "AVENGERS CAMPOUND"):
            rule = "ON TURN 5, ALL CARDS MUST BE PLAYED HERE."
            self.assertEqual(location_identity([title, rule])[0], "avengers_compound")
            self.assertIsNone(location_identity([title, rule.replace("5", "6")])[0])
            self.assertIsNone(location_identity([title])[0])
        self.assertIsNone(location_identity(["MINIATURIZED LAH", "CARDS HERE HAVE +2 POWER."])[0])
        self.assertEqual(location_restrictions(["MINIATURIZED LAB"], 4), (4, True))
        self.assertEqual(location_restrictions(["MINIATURIZED LAB"], 6), (4, False))

    def test_only_unconditional_or_active_lane_wide_restrictions_are_applied(self):
        cases = (
            (["FLOODED", "Cards can’t be played here."], 4, (4, True)),
            (["SANCTUM SANCTORUM", "CARDS CAN'T BE PLAYED HERE"], 4, (4, True)),
            (["SANCTUM SNAPTEROM", "CARDS CAN'T BE PLAYED HERE UNLESS YOU SNAPPED"], 4, (4, False)),
            (["THE BIG HOUSE", "4, 5, AND 6-COST CARDS CAN'T BE PLAYED HERE"], 4, (4, False)),
            (["THE VAULT", "ON TURN 6, CARDS CAN'T BE PLAYED HERE"], 5, (4, False)),
            (["THE VAULT", "ON TURN 6, CARDS CAN'T BE PLAYED HERE"], 6, (4, True)),
            (["THE SPACE THRONE", "ONLY ONE CARD CAN BE HERE FOR EACH PLAYER"], 4, (1, False)),
        )
        for lines, turn, expected in cases:
            with self.subTest(location=lines[0], turn=turn):
                self.assertEqual(location_restrictions([line.upper() for line in lines], turn), expected)

    def test_card_restrictions_use_the_visible_cost_or_power(self):
        card = HandCard(0, (0.5, 0.8), (0.4, 0.7, 0.6, 0.9), True)
        cases = (
            ("crimson_cosmos", "cost", (0, 1, 3), (4, None)),
            ("the_big_house", "cost", (4, 5), (3, None)),
            ("hellfire_club", "cost", (1,), (0, 2, None)),
            ("pit_of_exile", "power", (10, 16), (9, None)),
        )
        for location, stat, blocked, allowed in cases:
            with self.subTest(location=location):
                rule = LOCATION_CARD_RESTRICTIONS[location]
                self.assertTrue(all(rule.blocks(replace(card, **{stat: value})) for value in blocked))
                self.assertFalse(any(rule.blocks(replace(card, **{stat: value})) for value in allowed))

    def test_replay_keeps_agent_13_out_of_crimson_cosmos_before_ranking(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        frame = cv2.imread(str(FIXTURES / "crimson-cosmos-final-turn.png"))
        state = reader.read(frame, final_turn_hint=6)
        self.assertEqual(state.energy_from_ui, 1)
        self.assertEqual([lane.location_id for lane in state.lanes[:2]], ["crimson_cosmos", "flooded"])
        self.assertEqual(state.lanes[0].block_reason, None)
        self.assertEqual(state.hand[5].card_id, "agent_13")
        self.assertEqual(state.hand[5].cost, 1)
        ranked = Policy.fresh().rank(state.observation)
        record = decision_record(state, ranked, False)
        card = record["detected_cards"][5]
        self.assertEqual(card["location_blocked_lanes"], [1])
        self.assertEqual(card["eligible_lanes"], [3])
        self.assertEqual(card["offered_lanes"], [3])

    def test_spent_and_final_turn_energy_glyphs(self):
        for label, expected in (("zero", 0), ("three", 3)):
            with self.subTest(label=label):
                badge = cv2.imread(str(FIXTURES / f"energy-{label}.png"))
                self.assertEqual(self.templates.read(badge, "energy"), expected)

    def test_missing_energy_does_not_use_turn_number(self):
        frame = self.turn_four_frame()
        crop(frame, self.config["ui"]["energy_digit"])[:] = 0
        state = self.reader.read(frame)
        self.assertEqual(state.turn, 4)
        self.assertEqual(state.phase, GamePhase.UNKNOWN)
        self.assertIsNone(state.energy_from_ui)
        self.assertIsNone(state.observation)
