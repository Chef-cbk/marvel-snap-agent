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
from src.core.policy import Observation, Play, action_projections, has_high_power_target
from src.core.state import GamePhase, HandCard, LaneState, RevealedCard
from src.core.window import WindowRect
from src.vision.badges import BadgeTemplates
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
        cls.reader = ScreenReader(
            config, BadgeTemplates(ROOT / "config/badges.npz"),
            opponent_board=OpponentBoardReader(ROOT / "config/opponent_signatures.npz"),
        )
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

        def friendly_boards(filename, count):
            for strip in np.hsplit(cv2.imread(str(FIXTURES / filename)), count):
                frame = np.zeros((936, 631, 3), dtype=np.uint8)
                frame[389:697, 78:78 + strip.shape[1]] = strip
                yield frame

        # dAjFvP 007–011, including the location titles and all friendly slots.
        cls.copies = list(friendly_boards("ally-copies.png", 5))
        # dAjFvP 006 followed by hwELqM 002–003.
        cls.park = list(friendly_boards("central-park.png", 3))
        # EM6XAl left lane, decisions 001–003 and 005–007.
        cls.savage = list(friendly_boards("savage-land.png", 6))

    def setUp(self):
        self.memory = BoardMemory(self.reader)

    def allies(self, frame, turn, staged=()):
        state = decision(turn, self.reader.read_lane_access(frame, turn))
        obs = replace(state.observation, staged=staged)
        tracked = self.memory.update(replace(state, observation=obs), frame)
        self.assertEqual(tracked.observation.my_cards, tuple(l.my_cards for l in tracked.lanes))
        return tracked

    def test_dark_dimension_retains_only_confirmed_face_down_plays(self):
        frame = np.zeros_like(self.friendly[0])
        iceman = Play(3, 0, 1, 2, "iceman")
        angela = Play(2, 0, 2, 3, "angela")

        def observe(turn, count, staged=(), location="dark_dimension"):
            lane = LaneState(0, my_card_count=count, location_id=location)
            state = decision(turn, (lane, LaneState(1), LaneState(2)))
            obs = replace(state.observation, deck="kazar", staged=staged, locations=(location, None, None))
            result = self.memory.update(replace(state, observation=obs), frame).observation
            self.assertEqual(result.my_cards[0], ())
            return result.deferred

        self.assertEqual(observe(1, 0), ())
        self.assertEqual(observe(1, 1, (iceman,)), ())
        self.assertEqual(observe(2, 1), (iceman,))
        self.assertEqual(observe(2, 2, (angela,)), (iceman,))
        self.assertEqual(observe(3, 2), (iceman, angela))
        self.assertEqual(observe(3, 2), (iceman, angela))
        self.assertEqual(observe(4, 1), ())
        self.assertEqual(observe(4, 2, (angela,)), ())
        self.assertEqual(observe(5, 2, location=None), ())
        self.assertEqual(observe(6, 2), ())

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
        self.assertEqual(ally.power, 14)
        self.assertEqual(self.memory.update(last, final).observation.my_cards[2], (ally,))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_savage_land_opening_pair_keeps_ids_through_plays_and_power_changes(self):
        opening, first, second, third, placed, fourth = self.savage
        state = self.allies(opening, 1)
        lane = state.lanes[0]
        self.assertEqual((lane.location_id, lane.my_card_count), ("savage_land", 2))
        pair = lane.my_cards
        self.assertEqual([(c.slot_index, c.card_id) for c in pair], [(0, "raptor"), (1, "raptor")])
        self.assertNotEqual(pair[0].track_id, pair[1].track_id)
        for i, (card, record) in enumerate(zip(pair, lane_access_record(state.lanes)[0]["my_cards"], strict=True)):
            self.assertIsNotNone(card.track_id)
            self.assertEqual((card.power, record["power"]), (1, 1))
            self.assertEqual(record["generated_by_location_id"], "savage_land")
            self.assertEqual((record["name"], record["slot"], record["track_id"]), ("Raptor", i + 1, card.track_id))
            self.assertNotIn("copied_from_track_id", record)

        iceman = Play(2, 0, 1, 2, "iceman")
        ironheart = Play(2, 0, 3, 0, "ironheart")
        for frame, turn, staged, occupied in (
            (opening, 1, (), 2), (first, 1, (iceman,), 3), (second, 2, (), 3),
            (third, 3, (), 3), (placed, 3, (ironheart,), 4), (fourth, 4, (), 4),
        ):
            lane = self.allies(frame, turn, staged).lanes[0]
            expected = (pair[0], replace(pair[1], power=4 if turn == 4 else 1))
            self.assertEqual(lane.my_cards[:2], expected)
            # The Raptor nameplate obscures the top of Iceman's 2 in the back row.
            if turn >= 2:
                self.assertEqual(lane.my_cards[2].power, 2)
            self.assertEqual(lane.my_card_count, occupied)
            self.assertEqual(lane.block_reason, "full" if occupied == 4 else None)
        self.assertEqual([c.card_id for c in lane.my_cards], ["raptor", "raptor", "iceman", "ironheart"])
        self.assertEqual([c.power for c in lane.my_cards], [1, 4, 2, 0])
        self.assertEqual([c["power"] for c in lane_access_record((lane,))[0]["my_cards"]], [1, 4, 2, 0])
        self.assertEqual(len({c.track_id for c in lane.my_cards}), 4)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_unreadable_friendly_power_clears_without_losing_identity(self):
        opening = self.savage[0]
        original = self.allies(opening, 1).lanes[0].my_cards
        unreadable = opening.copy()
        unreadable[536:555, 201:222] = (48, 110, 238)
        lane = self.allies(unreadable, 1).lanes[0]
        self.assertEqual(lane.my_cards, (original[0], replace(original[1], power=None)))
        self.assertIsNone(lane_access_record((lane,))[0]["my_cards"][1]["power"])
        self.assertEqual(self.allies(opening, 1).lanes[0].my_cards, original)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_friendly_power_keeps_the_sign_on_a_changed_shield(self):
        opening = self.savage[0]
        original = self.allies(opening, 1).lanes[0].my_cards
        # Transfer the captured -1 and +1 Morbius shields onto the same Raptor.
        for source, value in ((self.power[1], -1), (self.power[2], 1)):
            changed = opening.copy()
            changed[533:557, 199:223] = source[289:313, 202:226]
            lane = self.allies(changed, 2).lanes[0]
            self.assertEqual(lane.my_cards, (original[0], replace(original[1], power=value)))

    def test_overlapping_power_requires_a_shield_and_a_unique_value(self):
        # Iceman's shield underneath the front row in EM6XAl decision 003.
        frame = self.savage[2]
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        templates = self.reader.templates
        self.assertEqual(templates.read_ally_shield(frame, hsv, 152, 626), 2)
        self.assertIsNone(templates.read_ally_shield(frame, np.zeros_like(hsv), 152, 626))
        competing = [(4, mask) for label, mask in templates.ally_power if label == 2]
        with patch.object(templates, "ally_power", templates.ally_power + competing):
            self.assertIsNone(templates.read_ally_shield(frame, hsv, 152, 626))
        with patch.object(self.reader, "templates", None):
            self.assertIsNone(self.memory._ally_power(frame, 0, 2))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_savage_land_requires_both_raptors_in_the_location_lane(self):
        opening = self.savage[0]
        missing = opening.copy()
        missing[532:620, 155:221] = 0
        wrong = opening.copy()
        wrong[532:620, 155:221] = self.park[1][532:620, 94:160]
        elsewhere = opening.copy()
        elsewhere[532:620, 410:536] = opening[532:620, 94:220]
        state = self.allies(elsewhere, 1)
        self.assertEqual(state.lanes[2].visible_ally_slots, (0, 1))
        self.assertEqual([len(l.my_cards) for l in state.lanes], [2, 0, 0])
        self.memory.reset()
        elsewhere[390:513, 401:533] = opening[390:513, 92:224]
        elsewhere[390:513, 92:224] = 0
        state = self.allies(elsewhere, 1)
        self.assertEqual([len(l.my_cards) for l in state.lanes], [0, 0, 2])
        for frame, count in ((missing, 1), (wrong, 2), (self.savage[1], 3)):
            self.memory.reset()
            state = self.allies(frame, 1)
            self.assertEqual(state.lanes[0].my_card_count, count)
            self.assertEqual(state.observation.my_cards, ((), (), ()))
            self.assertEqual(self.allies(opening, 2).observation.my_cards, ((), (), ()))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_raptor_art_requires_a_confirmed_opening_or_new_reveal(self):
        opening = self.savage[0]
        hidden = opening.copy()
        hidden[390:513, 92:224] = 0
        for frame, turn, staged in (
            (hidden, 1, ()), (opening, 2, ()), (opening, 1, (Play(0, 1, 1, 2, "iceman"),)),
            (self.park[2], 1, ()),
        ):
            self.memory.reset()
            self.assertEqual(self.allies(frame, turn, staged).observation.my_cards, ((), (), ()))
        self.memory.reset()
        self.allies(np.zeros_like(opening), 1)
        tracked = self.allies(opening, 2)
        self.assertEqual([c.card_id for c in tracked.lanes[0].my_cards], ["raptor", "raptor"])
        self.assertEqual(self.allies(hidden, 3).observation.my_cards, tracked.observation.my_cards)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_central_park_tracks_only_newly_visible_squirrels_in_each_lane(self):
        for turn, before, after, slots, counts in (
            (1, self.park[1], self.park[2], (1, 0, 0), (2, 1, 1)),
            (3, self.park[0], self.copies[0], (1, 2, 0), (2, 3, 1)),
        ):
            with self.subTest(turn=turn):
                self.memory.reset()
                self.allies(before, turn)
                state = self.allies(after, turn + 1)
                self.assertEqual(state.lanes[1].location_id, "central_park")
                self.assertEqual(tuple(l.my_card_count for l in state.lanes), counts)
                self.assertEqual(state.observation.staged, ())
                tokens = [c for lane in state.lanes for c in lane.my_cards]
                self.assertEqual(tuple(c.slot_index for c in tokens), slots)
                self.assertEqual(len({c.track_id for c in tokens}), 3)
                for token in tokens:
                    self.assertEqual((token.card_id, token.generated_by_location_id), ("squirrel", "central_park"))
                    self.assertIsNotNone(token.track_id)
                    self.assertIsNone(token.copied_from_track_id)
                    self.assertEqual(token.power, 1)
                for lane, slot in zip(lane_access_record(state.lanes), slots, strict=True):
                    record, = lane["my_cards"]
                    self.assertEqual((record["name"], record["slot"]), ("Squirrel", slot + 1))
                    self.assertEqual(record["generated_by_location_id"], "central_park")
                    self.assertNotIn("copied_from_track_id", record)
                again = self.allies(after, turn + 1)
                self.assertEqual(again.observation.my_cards, state.observation.my_cards)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_central_park_does_not_guess_missing_wrong_or_ambiguous_art(self):
        before, after = self.park[1:]
        # Remove the left token and replace the middle one with Iceman.
        partial = after.copy()
        partial[532:620, 155:221] = 0
        partial[523:611, 254:320] = before[532:620, 94:160]
        self.allies(before, 1)
        state = self.allies(partial, 2)
        self.assertEqual([l.my_card_count for l in state.lanes], [1, 1, 1])
        self.assertEqual([len(l.my_cards) for l in state.lanes], [0, 0, 1])
        self.assertEqual(state.lanes[2].my_cards[0].card_id, "squirrel")
        # A later slot increase while the location stays open is not another flip.
        later = self.allies(after, 3)
        self.assertEqual(later.observation.my_cards, state.observation.my_cards)

        self.memory.reset()
        ambiguous = after.copy()
        ambiguous[532:620, 470:536] = after[532:620, 413:479]
        self.allies(before, 1)
        state = self.allies(ambiguous, 2)
        self.assertEqual(state.lanes[2].visible_ally_slots, (0, 1))
        self.assertEqual([len(l.my_cards) for l in state.lanes], [1, 1, 0])

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_squirrel_girl_needs_confirmed_play_and_matching_art_in_other_lanes(self):
        before, after = self.park[1:]
        hidden = after.copy()
        hidden[390:513, 252:379] = 0  # No Central Park trigger in this replay.
        for location, expected in ((None, (0, 1, 1)), ("knowhere", (0, 0, 0))):
            self.memory.reset()
            state = decision(1, self.reader.read_lane_access(before, 1))
            obs = replace(state.observation, deck="kazar", staged=(Play(0, 0, 1, 2, "squirrel_girl"),),
                          locations=(location, None, None), occupied_by_lane=(1, 0, 0))
            self.memory.update(replace(state, observation=obs), before)
            revealed = self.allies(hidden, 2)
            self.assertEqual(tuple(map(len, revealed.observation.my_cards)), expected)
            for lane in lane_access_record(revealed.lanes):
                for card in lane["my_cards"]:
                    self.assertEqual((card["card_id"], card["generated_by_card_id"]), ("squirrel", "squirrel_girl"))
                    self.assertNotIn("generated_by_location_id", card)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_squirrel_art_alone_does_not_prove_a_location_spawn(self):
        before, after = self.park[1:]
        hidden = after.copy()
        hidden[390:513, 252:379] = 0
        self.allies(before, 1)
        state = self.allies(hidden, 2)
        self.assertIsNone(state.lanes[1].location_id)
        self.assertEqual(state.observation.my_cards, ((), (), ()))
        self.assertEqual(self.allies(after, 3).observation.my_cards, ((), (), ()))
        self.memory.reset()
        self.assertEqual(self.allies(after, 2).observation.my_cards, ((), (), ()))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_sinister_london_copies_keep_separate_ids_and_sources(self):
        before, placed, revealed, next_play, final = self.copies
        self.allies(before, 4)
        pending = self.allies(placed, 4, (Play(1, 2, 4, 5, "moon_girl"),))
        self.assertEqual(pending.lanes[2].location_id, "sinister_london")
        self.assertEqual(pending.observation.my_cards, ((), (), ()))
        first = self.allies(revealed, 5)
        moon_copy, = first.lanes[1].my_cards
        moon, = first.lanes[2].my_cards
        self.assertEqual((moon_copy.card_id, moon_copy.slot_index), ("moon_girl", 3))
        self.assertEqual(moon_copy.copied_from_track_id, moon.track_id)
        staged = self.allies(next_play, 5, (Play(3, 2, 5, 20, "devil_dinosaur"),))
        self.assertEqual(staged.observation.my_cards, first.observation.my_cards)

        state = self.allies(final, 6)
        dino_copy, = state.lanes[0].my_cards
        dino = state.lanes[2].my_cards[1]
        self.assertEqual((dino_copy.card_id, dino_copy.slot_index), ("devil_dinosaur", 2))
        self.assertEqual(dino_copy.copied_from_track_id, dino.track_id)
        self.assertEqual((dino_copy.power, dino.power), (22, 22))
        self.assertEqual(state.observation.my_cards, ((dino_copy,), (moon_copy,), (moon, dino)))
        okoye = Play(6, 2, 2, 3, "okoye")
        turn = replace(state.observation, hand_size=7, margins=(1, -6, 0), plays=(okoye,))
        projected = action_projections(turn)[1][okoye]
        self.assertEqual(projected.dinosaur.revealed_power_change, (-2, 0, -2))
        self.assertEqual(projected.projected_margins, (-1, -6, 1))
        self.assertEqual(len({c.track_id for lane in state.lanes for c in lane.my_cards}), 4)
        self.assertEqual([lane.my_card_count for lane in state.lanes], [3, 4, 3])
        self.assertEqual(self.allies(final, 6).observation.my_cards, state.observation.my_cards)
        left, middle, right = lane_access_record(state.lanes)
        self.assertEqual(left["my_cards"][0]["copied_from_track_id"], dino.track_id)
        self.assertEqual(middle["my_cards"][0]["copied_from_track_id"], moon.track_id)
        self.assertTrue(all("copied_from_track_id" not in c for c in right["my_cards"]))
        # Replace only the copy's shield with the 14 from the 3gZvvb capture.
        changed = final.copy()
        changed[611:635, 140:164] = self.friendly[-1][530:554, 457:481]
        updated = self.allies(changed, 6)
        self.assertEqual(updated.lanes[0].my_cards, (replace(dino_copy, power=14),))
        self.assertEqual(updated.lanes[2].my_cards, (moon, dino))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_copy_requires_location_confirmation_and_unique_matching_art(self):
        before, placed, revealed, _, final = self.copies
        play = Play(1, 2, 4, 5, "moon_girl")
        hidden = placed.copy()
        hidden[390:514, 406:535] = 0
        other = revealed.copy()
        other[601:683, 312:372] = final[615:697, 97:157]
        ambiguous = revealed.copy()
        ambiguous[615:697, 97:157] = revealed[601:683, 312:372]
        for case, previous, plays, current in (
            ("unknown location at placement", hidden, (play,), revealed),
            ("unconfirmed play", placed, (), revealed),
            ("different artwork", placed, (play,), other),
            ("two destinations", placed, (play,), ambiguous),
        ):
            with self.subTest(case=case):
                self.memory.reset()
                self.allies(before, 4)
                self.allies(previous, 4, plays)
                state = self.allies(current, 5)
                self.assertIn(3, state.lanes[1].visible_ally_slots)
                self.assertEqual(state.observation.my_cards[:2], ((), ()))
                self.assertEqual(len(state.observation.my_cards[2]), len(plays))

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_disappearing_original_moves_instead_of_creating_a_copy(self):
        before, placed, revealed = self.copies[:3]
        self.allies(before, 4)
        self.allies(placed, 4, (Play(1, 2, 4, 5, "moon_girl"),))
        moved = revealed.copy()
        moved[530:620, 473:550] = 0
        state = self.allies(moved, 5)
        moon, = state.lanes[1].my_cards
        self.assertEqual((moon.card_id, moon.track_id, moon.copied_from_track_id), ("moon_girl", 1, None))
        self.assertEqual(state.lanes[2].my_cards, ())
        # If a similar card appears later in the same turn, it has no confirmed source.
        self.assertEqual(self.allies(revealed, 5).observation.my_cards, state.observation.my_cards)

    @patch("src.vision.ocr._retry_at", float("inf"))
    def test_copied_armor_keeps_protecting_its_lane_after_the_original_leaves(self):
        # Simulate Armor on Sinister London with the captured Armor artwork.
        before = self.copies[0]
        armor = self.friendly[1][617:697, 154:214]
        placed = before.copy()
        placed[536:616, 471:531] = armor
        revealed = placed.copy()
        revealed[618:698, 98:158] = armor
        remaining = before.copy()
        remaining[618:698, 98:158] = armor
        self.allies(before, 4)
        self.allies(placed, 4, (Play(0, 2, 2, 3, "armor"),))
        both = self.allies(revealed, 5)
        copy, = both.lanes[0].my_cards
        original, = both.lanes[2].my_cards
        self.assertEqual(copy.copied_from_track_id, original.track_id)
        only_copy = self.allies(remaining, 6)
        self.assertEqual(only_copy.observation.my_cards, ((copy,), (), ()))
        for state, expected in ((both, {1}), (only_copy, {1, 2})):
            obs = replace(state.observation, enemy_cards=((RevealedCard(0, None, 10),),) * 3)
            targets = {lane for lane in range(3) if has_high_power_target(obs, Play(0, lane, 4, 3, "shang_chi"))}
            self.assertEqual(targets, expected)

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
        self.assertEqual(ally.power, 3)
        self.assertEqual(records[-1]["lane_access"][0]["my_cards"][0]["power"], ally.power)
        card = policy.rank.call_args.args[0].enemy_cards[0][1]
        self.assertEqual((card.card_id, card.power), ("nightcrawler", 3))
        logged = records[-1]["lane_access"][0]["enemy_cards"][1]
        self.assertEqual(logged["track_id"], records[0]["lane_access"][0]["enemy_cards"][1]["track_id"])
        self.assertEqual((logged["track_id"], logged["card_id"], logged["power"]),
                         (card.track_id, card.card_id, card.power))
        self.assertTrue(logged["remembered_name"])
