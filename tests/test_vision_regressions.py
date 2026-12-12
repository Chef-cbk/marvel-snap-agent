from dataclasses import replace
from itertools import chain, repeat
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src.control.live import card_record, confirm_lane_scores, decision_record, lane_access_record
from src.core.effects import LOCATION_CARD_RESTRICTIONS
from src.core.policy import OPPONENT_FEATURE_VERSION, Observation, Policy, has_high_power_target
from src.core.state import GamePhase, HandCard, LaneState
from src.core.window import WindowRect
from src.vision.badges import BadgeTemplates
from src.vision.card_identity import CardIdentity, read_card_name
from src.vision.ocr import location_text
from src.vision.opponent_board import OpponentBoardReader, board_badge
from src.vision.screen_reader import ScreenReader, ScreenState, crop, location_identity, location_restrictions, read_hand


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
        detailed = replace(baseline, lane_scores=initial)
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

    def test_replay_reads_shang_chi_at_edge_of_seven_card_hand(self):
        reader = ScreenReader(self.config, self.templates, CardIdentity(ROOT / "config/deck_signatures.npz"))
        strip = cv2.imread(str(FIXTURES / "shang-chi-seven-card-hand.png"))
        top = round(0.745 * 936)
        frame = cv2.copyMakeBorder(strip, top, 936 - top - len(strip), 0, 0, cv2.BORDER_CONSTANT)
        hand = read_hand(frame, self.config, read_numbers=False)
        self.assertEqual(len(hand), 7)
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
                policy.weights[-1] = 1
                ranked = policy.rank(state.observation)
                record = decision_record(state, ranked, retry=False)
                card, = [c for c in record["detected_cards"] if c["card_id"] == "shang_chi"]
                self.assertEqual(card["eligible_lanes"], [1, 2, 3])
                self.assertEqual(card["target_lanes"], expected)
                self.assertIn(ranked[0][0].lane + 1, expected)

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
            ("THIE WISKELIAN", "FILL EACH PLAYER'S HAND WITH RANDOM CARDS.",
             "the_triskelion", "The Triskelion", "fill_hands", 0, 0),
            ("JOTUNHEIM", "END OF TURN: CARDS HERE LOSE 1 POWER.",
             "jotunheim", "Jotunheim", "drain_location_power", -1, 0),
            ("GENOSHA", "AFTER TURN 5, ALL BUT YOUR HIGHEST-COST HERE ARE DESTROYED.",
             "genosha", "Genosha", "destroy_lower_cost_allies", 0, 5),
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
