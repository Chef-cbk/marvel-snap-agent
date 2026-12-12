from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import count
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np
import yaml

from src.control.live import lane_access_record, play_match
from src.core.policy import Observation, Play, has_high_power_target
from src.core.state import GamePhase, HandCard, LaneState, RevealedCard
from src.core.window import WindowRect
from src.vision.board_memory import BoardMemory
from src.vision.card_identity import CardIdentity
from src.vision.opponent_board import OpponentBoardReader
from src.vision.screen_reader import ScreenReader, ScreenState, read_hand


ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).with_name("fixtures")


def decision(turn, lanes):
    obs = Observation(4, 7 - turn, (0, 0, 0), (), enemy_cards=tuple(l.enemy_cards for l in lanes))
    return ScreenState(GamePhase.MY_TURN, (), turn, 6, obs, lanes=lanes)


def single_card(turn, name, power, slot=1):
    card = RevealedCard(slot, name, power)
    return decision(turn, (LaneState(0, enemy_card_count=1, enemy_cards=(card,)), LaneState(1), LaneState(2)))


class BoardMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = yaml.safe_load((ROOT / "config/rois.yaml").read_text())
        cls.reader = ScreenReader(config, opponent_board=OpponentBoardReader(ROOT / "config/opponent_signatures.npz"))
        areas = [lane["enemy_cards_area"] for lane in config["lanes"]]
        x = round(min(area[0] for area in areas) * 631)
        y = round(min(area[1] for area in areas) * 936)

        def frames(filename):
            for strip in np.split(cv2.imread(str(FIXTURES / filename)), 5):
                frame = np.zeros((936, 631, 3), dtype=np.uint8)
                frame[y:y + len(strip), x:x + strip.shape[1]] = strip
                yield frame

        cls.movement = list(frames("board-memory.png"))
        cls.power = list(frames("opponent-power.png"))
        # dAjFvP 012–013 (left) and 3gZvvb 011–013 (right).
        strips = np.split(cv2.imread(str(FIXTURES / "ally-placements.png")), 5)
        cls.friendly = []
        for strip, x in zip(strips, (78, 78, 393, 393, 393), strict=True):
            frame = np.zeros((936, 631, 3), dtype=np.uint8)
            frame[510:697, x:x + strip.shape[1]] = strip
            cls.friendly.append(frame)

    def setUp(self):
        self.memory = BoardMemory(self.reader)

    def allies(self, frame, turn, staged=()):
        state = decision(turn, self.reader.read_lane_access(frame, turn))
        obs = replace(state.observation, staged=staged)
        tracked = self.memory.update(replace(state, observation=obs), frame)
        self.assertEqual(tracked.observation.my_cards, tuple(l.my_cards for l in tracked.lanes))
        return tracked

    def test_confirmed_armor_activates_after_reveal_and_stops_when_gone(self):
        before, after = self.friendly[:2]
        hand = np.zeros_like(before)
        hand[697:846] = cv2.imread(str(FIXTURES / "armor-hand.png"))
        identity = CardIdentity(ROOT / "config/deck_signatures.npz")
        card = read_hand(hand, self.reader.config, read_numbers=False)[2]
        self.assertEqual(identity.read(hand, card), "armor")
        armor = Play(card.slot_index, 0, 2, 3, "armor")
        self.allies(before, 4)
        # Replay the captured placement with a simulated turn boundary.
        for _ in range(2):
            staged = self.allies(after, 4, (armor,))
            self.assertEqual(staged.lanes[0].my_card_count, 4)
            self.assertEqual(staged.lanes[0].my_cards, ())
        self.memory.update(ScreenState(GamePhase.RESOLVING, ()), after)
        active = self.allies(after, 5)
        ally, = active.lanes[0].my_cards
        self.assertEqual((ally.slot_index, ally.card_id), (3, "armor"))
        record, = lane_access_record(active.lanes)[0]["my_cards"]
        self.assertEqual((record["slot"], record["track_id"], record["name"]), (4, ally.track_id, "Armor"))
        enemies = ((RevealedCard(0, None, 10),),) * 3
        obs = replace(active.observation, enemy_cards=enemies)
        play = Play(0, 0, 4, 3, "shang_chi")
        self.assertFalse(has_high_power_target(obs, play))
        self.assertTrue(has_high_power_target(obs, replace(play, lane=1)))
        self.assertTrue(has_high_power_target(replace(obs, locations=("isle_of_silence", None, None)), play))
        gone = self.allies(before, 6)
        self.assertTrue(has_high_power_target(replace(gone.observation, enemy_cards=enemies), play))
        self.assertEqual(self.allies(after, 6).lanes[0].my_cards, ())

    def test_friendly_card_follows_art_when_the_front_row_disappears(self):
        before, after, final = self.friendly[2:]
        self.allies(before, 5)
        self.allies(after, 5, (Play(0, 2, 5, 12, "devil_dinosaur"),))
        last = decision(6, self.reader.read_lane_access(final, 6))
        last = replace(last, turn=None, final_turn=True)
        tracked = self.memory.update(last, final)
        ally, = tracked.observation.my_cards[2]
        self.assertEqual((ally.card_id, ally.slot_index), ("devil_dinosaur", 0))
        self.assertIsNone(ally.power)
        self.assertEqual(self.memory.update(last, final).observation.my_cards[2], (ally,))

    def test_unconfirmed_ambiguous_or_replaced_allies_do_not_gain_effects(self):
        before, after = self.friendly[:2]
        armor = Play(2, 0, 2, 3, "armor")
        changed = after.copy()
        changed[618:696, 157:222] = before[618:696, 97:162]
        self.assertIn(3, self.reader.read_lane_access(changed, 5)[0].visible_ally_slots)
        for case, first, plays, last, turn in (
            ("no confirmation", before, (), after, 5),
            ("wrong lane", before, (replace(armor, lane=1),), after, 5),
            ("multiple new slots", np.zeros_like(before), (armor,), after, 5),
            ("unknown name", before, (replace(armor, card_id=None),), after, 5),
            ("same slot changed art", before, (armor,), changed, 5),
            ("turn gap", before, (armor,), after, 6),
        ):
            with self.subTest(case=case):
                self.memory.reset()
                self.allies(first, 4)
                self.allies(after, 4, plays)
                self.assertEqual(self.allies(last, turn).observation.my_cards, ((), (), ()))

    def replay(self, frame, turn):
        raw = decision(turn, self.reader.read_lane_access(frame, turn))
        tracked = self.memory.update(raw, frame)
        self.assertEqual(tracked.observation.enemy_cards, tuple(l.enemy_cards for l in tracked.lanes))
        ids = [c.track_id for l in tracked.lanes for c in l.enemy_cards]
        self.assertNotIn(None, ids)
        self.assertEqual(len(ids), len(set(ids)))
        for lane in tracked.lanes:
            self.assertEqual(lane.enemy_card_count, len(lane.enemy_cards))
        return tracked

    def test_rechecks_shifted_shield_and_follows_nightcrawler_across_lanes(self):
        # Five consecutive decisions from turns 2–4. Nightcrawler moves and
        # the three Squirrels remain on the board, one in a different slot.
        states = [self.replay(f, t) for f, t in zip(self.movement, (2, 3, 3, 3, 4), strict=True)]
        first = states[0].lanes[0].enemy_cards[1]
        self.assertEqual((first.card_id, first.power), ("nightcrawler", 3))
        squirrel = states[1].lanes[0].enemy_cards[0]
        self.assertEqual((squirrel.card_id, squirrel.power), ("squirrel", 1))
        for state in states[1:3]:
            card = lane_access_record(state.lanes)[0]["enemy_cards"][1]
            self.assertEqual((card["slot"], card["track_id"], card["power"]), (2, first.track_id, 3))
            self.assertTrue(card["remembered_name"])
            self.assertTrue(card["rechecked_badge"])
        self.assertEqual(states[3].lanes[0].enemy_cards[1].power, 3)
        last = states[-1].lanes
        moved = last[1].enemy_cards[-1]
        self.assertEqual((moved.card_id, moved.track_id, moved.slot_index), ("nightcrawler", first.track_id, 3))
        self.assertFalse(moved.remembered_name)
        self.assertNotIn(first.track_id, [card.track_id for card in last[0].enemy_cards])

        witch = states[-2].lanes[0].enemy_cards[-1]
        shifted = last[0].enemy_cards[0]
        self.assertEqual((witch.card_id, witch.slot_index, witch.power), ("scarlet_witch", 3, 3))
        self.assertEqual((shifted.card_id, shifted.slot_index, shifted.power), ("scarlet_witch", 0, 3))
        self.assertEqual(shifted.track_id, witch.track_id)

        def squirrels(lanes):
            return [c.track_id for lane in lanes for c in lane.enemy_cards if c.card_id == "squirrel"]

        self.assertEqual(len(squirrels(last)), 3)
        self.assertEqual(squirrels(states[0].lanes), squirrels(last))

    def test_ambiguous_move_does_not_assign_one_name_to_two_cards(self):
        image = self.movement[0]
        old = self.memory.update(single_card(2, "nightcrawler", 3), image)
        copies = np.zeros_like(image)
        for x, y in ((368, 296), (520, 302)):
            copies[y - 25:y + 70, x - 54:x + 10] = image[279:374, 160:224]
        card = RevealedCard(1, None, 3)
        state = decision(3, (LaneState(0), LaneState(1, enemy_cards=(card,)), LaneState(2, enemy_cards=(card,))))
        new = self.memory.update(state, copies)
        ids = {old.lanes[0].enemy_cards[0].track_id}
        for lane in new.lanes[1:]:
            self.assertIsNone(lane.enemy_cards[0].card_id)
            ids.add(lane.enemy_cards[0].track_id)
        self.assertEqual(len(ids), 3)

    def test_identical_copies_keep_separate_power_and_shang_chi_targets(self):
        middle = Play(0, 1, 4, 3, "shang_chi")
        right = replace(middle, lane=2)
        before, both, final = [self.replay(f, t) for f, t in zip(self.power[:3], (4, 5, 6), strict=True)]
        self.assertFalse(has_high_power_target(before.observation, middle))
        self.assertTrue(has_high_power_target(both.observation, middle))
        self.assertFalse(has_high_power_target(both.observation, right))
        self.assertTrue(has_high_power_target(final.observation, right))
        first = before.lanes[1].enemy_cards[0].track_id
        second = both.lanes[2].enemy_cards[0].track_id
        self.assertNotEqual(first, second)
        self.assertEqual(final.lanes[1].enemy_cards[1].track_id, first)
        self.assertEqual(final.lanes[2].enemy_cards[0].track_id, second)
        self.assertEqual((both.lanes[0].enemy_cards[0].power, final.lanes[0].enemy_cards[0].power), (-1, 1))

    def test_unknown_power_never_reuses_a_previous_target(self):
        image = self.movement[0]
        self.memory.update(single_card(2, "nightcrawler", 10), image)
        raw = single_card(3, None, None)
        tracked = self.memory.update(raw, cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_NEAREST))
        card = tracked.observation.enemy_cards[0][0]
        self.assertEqual(card.card_id, "nightcrawler")
        self.assertTrue(card.remembered_name)
        self.assertIsNone(card.power)
        self.assertFalse(has_high_power_target(tracked.observation, Play(0, 0, 4, 3, "shang_chi")))
        self.assertIsNone(raw.lanes[0].enemy_cards[0].card_id)

    def test_missing_shield_drops_track_even_with_visible_art(self):
        image = self.movement[0]
        seen = self.memory.update(single_card(2, "nightcrawler", 3), image)
        covered = image.copy()
        covered[265:328, 196:232] = 0
        empty = decision(3, tuple(LaneState(i) for i in range(3)))
        lost = self.memory.update(empty, covered)
        self.assertEqual(lost.observation.enemy_cards, ((), (), ()))
        new = self.memory.update(single_card(3, None, 1), image)
        card = new.lanes[0].enemy_cards[0]
        self.assertIsNone(card.card_id)
        self.assertNotEqual(card.track_id, seen.lanes[0].enemy_cards[0].track_id)

    def test_changed_art_or_conflicting_name_starts_a_new_track(self):
        for name, image in ((None, self.movement[-1]), ("squirrel", self.movement[0])):
            with self.subTest(name=name):
                self.memory.reset()
                old = self.memory.update(single_card(2, "nightcrawler", 3), self.movement[0])
                new = self.memory.update(single_card(3, name, 1), image)
                card = new.lanes[0].enemy_cards[0]
                self.assertNotEqual(card.track_id, old.lanes[0].enemy_cards[0].track_id)
                self.assertEqual(card.card_id, name)

    def test_only_confirmed_consecutive_turns_share_memory(self):
        image = self.movement[0]
        for phase, turn, expected in (
            (GamePhase.RESOLVING, 4, "nightcrawler"), (GamePhase.UNKNOWN, 3, "nightcrawler"),
            (GamePhase.GAME_OVER, 4, None), (GamePhase.MAIN_MENU, 4, None),
            (GamePhase.RESOLVING, 1, None), (GamePhase.RESOLVING, 5, None),
        ):
            with self.subTest(phase=phase, turn=turn):
                self.memory.reset()
                self.memory.update(single_card(3, "nightcrawler", 3), image)
                self.memory.update(ScreenState(phase, ()), image)
                self.memory.update(ScreenState(GamePhase.MY_TURN, (), turn), image)
                state = self.memory.update(single_card(turn, None, 0), image)
                self.assertEqual(state.lanes[0].enemy_cards[0].card_id, expected)
                self.assertEqual(state.lanes[0].enemy_cards[0].power, 0)

    def test_live_policy_and_trace_receive_the_same_confirmed_cards(self):
        window = WindowRect(0, 0, 631, 936, "SNAP", "SNAP", 42, 42)
        before, after = self.friendly[:2]
        first = self.movement[0] + before
        placed = self.movement[0] + after
        second = self.movement[1] + after
        end = np.zeros_like(first)
        card = HandCard(0, (0.50, 0.81), (0.44, 0.78, 0.56, 0.89), True, 2, 3, "armor")
        play = Play(0, 0, 2, 3, "armor")
        initial = decision(2, self.reader.read_lane_access(first, 2))
        states = {
            id(first): replace(initial, hand=(card,), observation=replace(initial.observation, plays=(play,))),
            id(placed): decision(2, self.reader.read_lane_access(placed, 2)),
            id(second): decision(3, self.reader.read_lane_access(second, 3)),
            id(end): ScreenState(GamePhase.GAME_OVER, ("NEXT",), result="VICTORY", results_open=True),
        }
        policy = Mock()
        policy.rank.side_effect = [[(play, 1.0), (None, 0.0)], [(None, 0.0)], [(None, 0.0)]]
        with (
            patch("src.control.live.find_snap_window", return_value=window),
            patch("src.control.live.current_window", return_value=window),
            patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=True),
            patch("src.control.live.Quartz.CGPreflightPostEventAccess", return_value=True),
            patch("src.control.live.ScreenCapturer") as capture,
            patch("src.control.live.assert_input_target"),
            patch("src.control.live.click_norm"),
            patch("src.control.live.move_norm"),
            patch("src.control.live.smooth_drag_norm"),
            patch("src.control.live.monotonic", side_effect=count(step=0.8)),
            patch("src.control.live.sleep"),
            patch.object(self.reader, "read", side_effect=lambda frame, **_: states[id(frame)]),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            capture.return_value.grab_window.side_effect = [first, first, placed, placed, second, second, end, end]
            play_match(self.reader, policy, execute=True, timeout=40, wait=15)
        records = [json.loads(line.removeprefix("Decision ")) for line in stdout.getvalue().splitlines()
                   if line.startswith("Decision ")]
        self.assertEqual(len(records), 3)
        self.assertEqual(policy.rank.call_args_list[1].args[0].staged, (play,))
        self.assertEqual(records[1]["lane_access"][0]["my_cards"], [])
        ally, = policy.rank.call_args.args[0].my_cards[0]
        self.assertEqual(ally.card_id, "armor")
        self.assertEqual(records[-1]["lane_access"][0]["my_cards"][0]["track_id"], ally.track_id)
        card = policy.rank.call_args.args[0].enemy_cards[0][1]
        self.assertEqual((card.card_id, card.power), ("nightcrawler", 3))
        logged = records[-1]["lane_access"][0]["enemy_cards"][1]
        self.assertEqual(logged["track_id"], records[0]["lane_access"][0]["enemy_cards"][1]["track_id"])
        self.assertEqual((logged["track_id"], logged["card_id"], logged["power"]),
                         (card.track_id, card.card_id, card.power))
        self.assertTrue(logged["remembered_name"])
