from dataclasses import replace
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src.control.live import card_record, confirm_lane_scores, decision_record, lane_access_record
from src.core.policy import Observation
from src.core.state import GamePhase, LaneState
from src.core.window import WindowRect
from src.vision.badges import BadgeTemplates
from src.vision.card_identity import CardIdentity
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

    def test_replayed_location_ocr_keeps_title_and_catalogues_the_effect(self):
        cases = (
            ("ELONING VATS", "AFTER YOU PLAY A CARD HERE, ADD A COPY TO YOUR HAND.",
             "cloning_vats", "Cloning Vats", "copy_play_to_hand", 0, 1),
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
