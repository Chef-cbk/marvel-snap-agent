from contextlib import redirect_stdout
from dataclasses import replace
import io
from itertools import count, permutations
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from src.control.live import decision_record, play_match
from src.core.effects import location_bonuses
from src.core.policy import (
    FEATURE_COUNT, FEATURE_VERSION, OPPONENT_FEATURE_VERSION, ORDER_FEATURE_VERSION, Observation, Play, Policy,
    action_features, action_projections, baxter_projections, devil_dinosaur_projections,
    enemy_power_reduction, has_high_power_target, high_power_targets,
)
from src.core.state import GamePhase, HandCard, RevealedCard
from src.core.training import OrderDrill, ShangChiDrill, evaluate, train
from src.core.window import WindowRect
from src.vision.screen_reader import ScreenState


class ShangChiTests(unittest.TestCase):
    shang = Play(1, 1, 4, 3, "shang_chi")
    target = RevealedCard(0, "jessica_jones", 10)
    spider = Play(0, 1, 5, 8, "spider_woman")

    def test_two_lanes_with_jessica_jones_and_a_revealed_dinosaur(self):
        # PTUXCE 013 had no Shang-Chi. Simulate a discounted copy in a seven-card hand.
        middle = replace(self.shang, slot=5, cost=3)
        right = replace(middle, lane=2)
        state = Observation(
            6, 1, (20, -2, -7), (middle, right), hand_size=7,
            locations=("the_triskelion", "cloning_vats", "elysium"),
            my_cards=((), (RevealedCard(1, "devil_dinosaur", 18),), ()),
            enemy_cards=((RevealedCard(1, "morbius", 1),),
                         (RevealedCard(0, "blade", 3), replace(self.target, slot_index=1),
                          RevealedCard(3, "onslaught", 9)),
                         (self.target, RevealedCard(1, "quicksilver", 2))),
        )
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, state.margins)
        self.assertEqual(choices[middle].dinosaur.hand_size_after, 7)
        self.assertEqual(choices[right].dinosaur.hand_size_after, 6)
        for play, expected in ((middle, (20, 11, -7)), (right, (20, -4, 6))):
            result = choices[play]
            self.assertEqual((result.played_power, result.destroyed_enemy_power), (3, 10))
            self.assertEqual(result.projected_margins, expected)
            staged = replace(state, energy=3, hand_size=6, staged=(play,), plays=())
            self.assertEqual(action_projections(staged)[0].projected_margins, expected)
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            rows = action_features(state, version)
            np.testing.assert_allclose(rows[:, 3:6], np.tanh(np.array([[-7, 11, 20], [-4, 6, 20], [-7, -2, 20]]) / 10))
            np.testing.assert_allclose(rows[:2, 10], np.tanh(3 / 8))
        np.testing.assert_array_equal(action_features(state, OPPONENT_FEATURE_VERSION)[:, -1], [0, 0, 0])

    def test_staged_removal_and_spider_woman_use_current_power_and_survivors(self):
        for power in (10, 11):
            enemies = (replace(self.target, power=power), RevealedCard(1, None, 4))
            for first, second in ((self.spider, self.shang), (self.shang, self.spider)):
                with self.subTest(power=power, first=first.card_id):
                    state = Observation(5, 1, (1, -14, 2), (second,), staged=(first,), enemy_cards=((), enemies, ()))
                    end, choices = action_projections(state)
                    result = choices[second]
                    if first == self.spider:
                        self.assertEqual(end.projected_margins, (1, -4, 2))
                        self.assertEqual(result.destroyed_enemy_power, 10 if power == 11 else 0)
                        self.assertEqual(result.staged_reductions_by_lane, (0, 2, 0))
                    else:
                        self.assertEqual(end.projected_margins, (1, power - 11, 2))
                        self.assertEqual(result.reduced_enemy_power, 1)
                        self.assertEqual(result.staged_destroyed_power_by_lane, (0, power, 0))
                    gain = 2 if first == self.spider and power == 10 else power + 1
                    self.assertEqual(result.projected_margins, (1, -14 + 11 + gain, 2))
                    placed = replace(state, staged=(first, second), plays=())
                    self.assertEqual(action_projections(placed)[0].projected_margins, result.projected_margins)
                    self.assertEqual(state.enemy_cards[1], enemies)

    def test_one_removal_per_target_and_filtered_trace(self):
        copy = replace(self.shang, slot=0)
        other = replace(copy, lane=2)
        state = Observation(4, 1, (0, -10, -10), (copy, other), staged=(self.shang,),
                            enemy_cards=((), (self.target,), (self.target,)))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (0, 3, -10))
        self.assertEqual(choices[copy].projected_margins, (0, 6, -10))
        self.assertEqual(choices[other].projected_margins, (0, 3, 3))
        self.assertEqual(choices[copy].destroyed_enemy_power, 0)
        screen = ScreenState(GamePhase.MY_TURN, (), observation=state)
        log = decision_record(screen, [(other, 1), (None, 0)], False)
        play, wait = log["shang_chi_projections"]
        self.assertEqual((play["slot"], play["lane"], play["destroyed_enemy_power"]), (1, 3, 10))
        self.assertEqual(play["staged_destroyed_power_by_lane"], (0, 10, 0))
        self.assertEqual((wait["slot"], wait["lane"], wait["destroyed_enemy_power"]), (None, None, 0))
        self.assertEqual(wait["projected_margins"], end.projected_margins)
        self.assertEqual(log["lane_margins"], state.margins)
        self.assertEqual(log["staged_plays"][0]["power_at_placement"], 3)
        self.assertEqual(log["baxter_projections"], [])
        revealed = replace(state, plays=(), staged=(), margins=end.projected_margins,
                           enemy_cards=((), (), (self.target,)), my_cards=((), (RevealedCard(0, "shang_chi", 3),), ()))
        self.assertEqual(action_projections(revealed)[0].projected_margins, end.projected_margins)

    def test_unknown_friendly_power_and_location_penalty_stay_separate_from_removal(self):
        state = Observation(4, 1, (1, -10, 2), (self.shang,), locations=(None, "necrosha", None),
                            enemy_cards=((), (self.target,), ()))
        known = action_projections(state)[1][self.shang]
        self.assertEqual((known.played_power, known.destroyed_enemy_power), (1, 10))
        self.assertEqual(known.projected_margins, (1, 1, 2))
        unknown = replace(self.shang, power=None)
        case = replace(state, plays=(unknown,))
        result = action_projections(case)[1][unknown]
        self.assertIsNone(result.played_power)
        self.assertEqual(result.projected_margins, (1, 0, 2))
        self.assertEqual(action_features(case, OPPONENT_FEATURE_VERSION)[0, -1], 0)
        self.assertEqual(action_projections(replace(case, staged=(unknown,), plays=()))[0].projected_margins,
                         result.projected_margins)

    def test_multiple_or_unreadable_targets_only_get_the_fallback(self):
        for power in (None, 10, 14):
            enemies = (self.target, RevealedCard(1, None, power))
            state = Observation(4, 1, (0, -10, 0), (self.shang,), enemy_cards=((), enemies, ()))
            result = action_projections(state)[1][self.shang]
            self.assertEqual(result.destroyed_enemy_power, 0)
            self.assertEqual(result.projected_margins, (0, -7, 0))
            np.testing.assert_array_equal(action_features(state, OPPONENT_FEATURE_VERSION)[:, -1], [1, 0])

    def test_later_reduction_does_not_identify_an_uncertain_survivor(self):
        enemies = (self.target, RevealedCard(1, None, 12))
        second = replace(self.shang, slot=0)
        state = Observation(4, 1, (0, -22, 0), (second,), staged=(self.shang,),
                            enemy_cards=((), enemies, ()))
        self.assertTrue(has_high_power_target(state, second))
        self.assertEqual(action_projections(state)[1][second].destroyed_enemy_power, 0)
        reduced = replace(state, staged=(self.shang, self.spider))
        result = action_projections(reduced)[1][second]
        self.assertEqual(result.staged_reductions_by_lane, (0, 1, 0))
        self.assertEqual(result.destroyed_enemy_power, 0)
        self.assertFalse(has_high_power_target(reduced, second))
        repeated = replace(state, locations=(None, "kamar_taj", None))
        self.assertFalse(has_high_power_target(repeated, second))
        self.assertEqual(enemy_power_reduction(repeated, self.spider), 0)


class SpiderWomanTests(unittest.TestCase):
    spider = Play(1, 0, 5, 8, "spider_woman")
    enemies = (RevealedCard(0, "armor", 3), RevealedCard(1, None, None), RevealedCard(2, None, -1))

    def test_all_models_compare_visible_targets_without_baxter(self):
        plays = tuple(replace(self.spider, lane=i) for i in range(3))
        state = Observation(5, 1, (-9, -9, -9), plays, enemy_cards=((), self.enemies[:1], self.enemies))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, state.margins)
        self.assertEqual([choices[p].reduced_enemy_power for p in plays], [0, 1, 3])
        self.assertEqual([choices[p].played_power for p in plays], [8, 8, 8])
        self.assertEqual(baxter_projections(state), (state.margins, {}))
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            with self.subTest(version=version):
                policy = Policy.fresh(version)
                policy.weights[5] = 1
                self.assertEqual(policy.rank(state)[0][0], plays[2])
                rows = action_features(state, version)
                np.testing.assert_allclose(rows[:, 5], np.tanh(np.array([-1, 0, 2, -9]) / 10))
                np.testing.assert_allclose(rows[:3, 10], np.tanh(8 / 8))
        self.assertEqual(state.enemy_cards[2], self.enemies)

    def test_staging_then_revealing_counts_each_reduction_once(self):
        right = replace(self.spider, lane=2)
        sun = RevealedCard(0, "sunspot", 3)
        state = Observation(5, 2, (6, -2, 0), (right,), enemy_cards=((), (), self.enemies),
                            my_cards=((), (), (sun,)))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (6, -2, 5))
        self.assertEqual(choices[right].projected_margins, (6, -2, 11))
        placed = replace(state, energy=0, staged=(right,), plays=())
        pending, _ = action_projections(placed)
        self.assertEqual(pending.projected_margins, choices[right].projected_margins)
        self.assertEqual(pending.staged_reductions_by_lane, (0, 0, 3))
        opened = replace(state, energy=6, margins=(3, -6, 3), plays=(),
                         my_cards=((), (), (sun, RevealedCard(1, "spider_woman", 8))))
        self.assertEqual(action_projections(opened)[0].projected_margins, (3, -6, 9))

    def test_reranking_copies_keeps_prior_reductions_and_sewer_penalty_separate(self):
        middle = replace(self.spider, lane=1)
        state = Observation(5, 1, (0, 0, 0), (middle, self.spider), staged=(self.spider,),
                            locations=("sewer_system", None, None), enemy_cards=(self.enemies, self.enemies[:1], ()))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (10, 0, 0))
        self.assertEqual(choices[self.spider].projected_margins, (20, 0, 0))
        self.assertEqual(choices[middle].projected_margins, (10, 9, 0))
        screen = ScreenState(GamePhase.MY_TURN, (), observation=state)
        log = decision_record(screen, [(middle, 1), (None, 0)], False)
        play, wait = log["spider_woman_projections"]
        self.assertEqual((play["slot"], play["lane"], play["played_power"], play["reduced_enemy_power"]),
                         (2, 2, 8, 1))
        self.assertEqual((wait["slot"], wait["lane"], wait["reduced_enemy_power"]), (None, None, 0))
        self.assertEqual(play["staged_reductions_by_lane"], (3, 0, 0))
        self.assertEqual(wait["staged_reductions_by_lane"], (3, 0, 0))
        self.assertEqual(log["staged_plays"][0]["power_at_placement"], 8)
        self.assertEqual(log["lane_margins"], state.margins)
        self.assertEqual(log["baxter_projections"], [])
        both = replace(state, energy=0, staged=(self.spider, middle), plays=())
        final = action_projections(both)[0]
        self.assertEqual(final.staged_reductions_by_lane, (3, 1, 0))
        self.assertEqual(final.projected_margins, choices[middle].projected_margins)

    def test_reveal_order_controls_repeats_and_suppression(self):
        cosmo = Play(2, 0, 3, 3, "cosmo")
        witch = Play(2, 0, 2, 3, "scarlet_witch")
        targets = (RevealedCard(0, "colossus", 3), RevealedCard(1, None, 11))
        state = Observation(0, 1, (0, 0, 0), (), enemy_cards=(targets, (), ()), locations=("kamar_taj", None, None))
        for queue, loss in (((cosmo, self.spider), 0), ((self.spider, cosmo), 2),
                            ((witch, self.spider), 1), ((self.spider, witch), 2)):
            with self.subTest(queue=queue):
                staged = replace(state, staged=queue)
                end = action_projections(staged)[0]
                self.assertEqual(end.staged_reductions_by_lane, (loss, 0, 0))
                self.assertEqual(end.projected_margins, (11 + loss, 0, 0))
        shang = Play(0, 0, 4, 3, "shang_chi")
        self.assertTrue(has_high_power_target(replace(state, staged=(witch, self.spider)), shang))
        self.assertFalse(has_high_power_target(replace(state, staged=(self.spider, witch)), shang))

    def test_unknown_own_badge_counts_visible_reduction_without_claiming_baxter(self):
        unknown = replace(self.spider, power=None)
        locations = ("baxter_building", None, None)
        state = Observation(5, 1, (-1, -4, -4), (unknown,), locations=locations,
                            location_bonuses=location_bonuses(locations, ((0, 1), (0, 4), (0, 4))),
                            enemy_cards=(self.enemies, (), ()))
        result = action_projections(state)[1][unknown]
        self.assertIsNone(result.played_power)
        self.assertIsNone(result.margin_change_per_other_lane)
        self.assertEqual(result.projected_margins, (2, -4, -4))
        self.assertEqual(action_features(state)[0, 15], 0)
        staged = replace(state, plays=(), staged=(unknown,))
        self.assertEqual(action_projections(staged)[0].projected_margins, result.projected_margins)


class IronheartTests(unittest.TestCase):
    heart = Play(1, 2, 3, 0, "ironheart")
    ally = RevealedCard(0, "iceman", 2)

    def test_only_earlier_allies_receive_a_guaranteed_buff(self):
        first = Play(0, 1, 1, 2, "america_chavez")
        later = Play(2, 0, 1, 3, "agent_13")
        state = Observation(3, 1, (2, 0, 0), (self.heart,), staged=(first,),
                            my_cards=((self.ally,), (), ()), enemy_cards=((), (), (self.ally,)))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (2, 2, 0))
        choice = choices[self.heart]
        self.assertEqual(choice.played_power, 0)
        self.assertEqual(choice.ironheart.guaranteed_bonus_by_lane, (3, 3, 0))
        self.assertFalse(choice.ironheart.reveals[0].random_targets)
        self.assertEqual(choice.projected_margins, (5, 5, 0))
        pending = replace(state, staged=(first, self.heart), plays=(later,), occupied_by_lane=(1, 1, 1))
        end, choices = action_projections(pending)
        self.assertEqual(end.ironheart, choice.ironheart)
        self.assertEqual(choices[later].projected_margins, (8, 5, 0))
        self.assertEqual(state.my_cards[0][0].power, 2)

    def test_each_target_pair_has_equal_weight_including_same_lane_pairs(self):
        sun = Play(0, 2, 1, 0, "sunspot")
        state = Observation(3, 3, (5, -2, -1), (self.heart,), staged=(sun,), occupied_by_lane=(4, 2, 2))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (5, -2, 2))
        choice = choices[self.heart]
        self.assertEqual(choice.sunspot.bonus_by_lane, (0, 0, 0))
        buff = choice.ironheart
        self.assertTrue(buff.reveals[0].random_targets)
        self.assertEqual(buff.reveals[0].eligible_by_lane, (4, 2, 2))
        self.assertEqual(buff.guaranteed_bonus_by_lane, (0, 0, 0))
        self.assertEqual(buff.expected_bonus_by_lane, (3, 1.5, 1.5))
        self.assertEqual({o.bonus_by_lane: o.ways for o in buff.outcomes}, {
            (6, 0, 0): 6, (0, 6, 0): 1, (0, 0, 6): 1,
            (3, 3, 0): 8, (3, 0, 3): 8, (0, 3, 3): 4,
        })
        self.assertEqual(choice.projected_margins, (8, -0.5, 0.5))
        placed = replace(state, energy=0, plays=(), staged=(sun, self.heart), occupied_by_lane=(4, 2, 3))
        self.assertEqual(action_projections(placed)[0].ironheart, buff)

    def test_aggregate_only_allies_can_take_a_buff_without_inventing_a_lane(self):
        state = Observation(3, 1, (2, 0, 0), (self.heart,), my_cards=((self.ally,), (), ()), revealed_allies=3)
        buff = action_projections(state)[1][self.heart].ironheart
        self.assertEqual(buff.reveals[0].unlocated_allies, 2)
        self.assertEqual(buff.guaranteed_bonus_by_lane, (0, 0, 0))
        self.assertEqual(buff.expected_bonus_by_lane, (2, 0, 0))

    def test_all_policies_resolve_baxter_and_sort_lanes_before_averaging(self):
        locations = ("savage_land", "baxter_building", "necrosha")
        heart = replace(self.heart, lane=0)
        state = Observation(3, 4, (-2, -2, -4), (heart, self.heart), locations=locations,
                            occupied_by_lane=(3, 1, 0),
                            location_bonuses=location_bonuses(locations, ((4, 6), (2, 4), (0, 4))))
        _, choices = action_projections(state)
        result = choices[heart]
        self.assertEqual(result.ironheart.guaranteed_bonus_by_lane, (3, 0, 0))
        self.assertEqual(result.ironheart.expected_bonus_by_lane, (4.5, 1.5, 0))
        self.assertEqual(result.margin_change_per_other_lane, 4)
        self.assertEqual(result.projected_margins, (6.5, -0.5, 0))
        self.assertEqual(choices[self.heart].projected_margins, (6.5, -0.5, -2))
        boards = np.array([[4, -2, -4], [9, 1, 4]])
        expected = np.tanh(np.sort(boards, axis=1) / 10).mean(axis=0)
        follow = Play(0, 1, 0, 2)
        pending = replace(state, energy=0, plays=(follow,), staged=(heart,), occupied_by_lane=(4, 1, 0))
        end, choices = action_projections(pending)
        self.assertEqual(end.ironheart, result.ironheart)
        self.assertEqual(choices[follow].margin_change_per_other_lane, 2)
        unknown = replace(follow, power=None)
        unreadable = action_projections(replace(pending, plays=(unknown,)))[1][unknown]
        self.assertEqual(unreadable.ironheart, end.ironheart)
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            with self.subTest(version=version):
                rows = action_features(state, version)
                np.testing.assert_allclose(rows[0, 3:6], expected)
                self.assertAlmostEqual(rows[0, 11], np.tanh(boards[:, 0] / 5).mean() - np.tanh(-2 / 5))
                after = action_features(pending, version)
                np.testing.assert_allclose(after[-1, 3:6], expected)
                self.assertAlmostEqual(after[0, 13], np.tanh(boards[:, 1] / 10).mean())

    def test_suppression_depends_on_lane_and_cosmo_order(self):
        cosmo = Play(0, 2, 3, 3, "cosmo")
        state = Observation(3, 1, (2, 0, 0), (self.heart,), my_cards=((self.ally,), (), ()))
        for blocked in (replace(state, locations=(None, None, "knowhere")),
                        replace(state, locations=(None, None, "deep_space")),
                        replace(state, staged=(cosmo,)),
                        replace(state, enemy_cards=((), (), (RevealedCard(0, "cosmo", 3),)))):
            buff = action_projections(blocked)[1][self.heart].ironheart
            self.assertEqual(buff.reveals[0].triggers, 0)
            self.assertEqual(buff.expected_bonus_by_lane, (0, 0, 0))
        earlier = replace(state, staged=(self.heart, cosmo), plays=())
        self.assertEqual(action_projections(earlier)[0].projected_margins, (5, 0, 3))
        silent = replace(state, staged=(cosmo,), locations=(None, None, "isle_of_silence"))
        self.assertEqual(action_projections(silent)[1][self.heart].projected_margins, (5, 0, 6))

    def test_repeated_triggers_redraw_and_the_next_ironheart_can_buff_the_first(self):
        state = Observation(3, 1, (0, 0, 0), (self.heart,), locations=(None, None, "kamar_taj"),
                            occupied_by_lane=(2, 1, 0))
        buff = action_projections(state)[1][self.heart].ironheart
        self.assertEqual(buff.reveals[0].triggers, 2)
        self.assertEqual({o.bonus_by_lane: o.ways for o in buff.outcomes},
                         {(12, 0, 0): 1, (9, 3, 0): 4, (6, 6, 0): 4})
        second = replace(state, staged=(replace(self.heart, lane=1),), occupied_by_lane=(1, 1, 0))
        buff = action_projections(second)[1][self.heart].ironheart
        self.assertEqual([r.eligible_by_lane for r in buff.reveals], [(1, 0, 0), (1, 1, 0)])
        self.assertEqual(buff.guaranteed_bonus_by_lane, (9, 6, 0))
        witch = Play(0, 2, 2, 3, "scarlet_witch")
        changed = replace(state, staged=(witch,), occupied_by_lane=(0, 0, 1))
        buff = action_projections(changed)[1][self.heart].ironheart
        self.assertEqual(buff.guaranteed_bonus_by_lane, (0, 0, 3))


class SunspotTests(unittest.TestCase):
    sun = Play(0, 2, 1, 0, "sunspot")
    revealed = RevealedCard(0, "sunspot", 3)

    def test_staging_and_spending_use_the_remaining_badge_once(self):
        ironheart = Play(1, 2, 3, 0, "ironheart")
        state = Observation(4, 3, (5, -2, -1), (self.sun, ironheart))
        end, choices = action_projections(state)
        self.assertIsNone(end.sunspot)
        self.assertIsNone(choices[ironheart].sunspot)
        self.assertEqual(choices[ironheart].ironheart.expected_bonus_by_lane, (0, 0, 0))
        self.assertEqual(choices[self.sun].played_power, 3)
        self.assertEqual(choices[self.sun].projected_margins, (5, -2, 2))
        pending = replace(state, energy=3, staged=(self.sun,), plays=(ironheart,))
        end, choices = action_projections(pending)
        self.assertEqual(end.projected_margins, (5, -2, 2))
        self.assertEqual(end.sunspot.bonus_by_lane, (0, 0, 3))
        self.assertEqual(choices[ironheart].sunspot.unspent_energy, 0)
        self.assertEqual(choices[ironheart].ironheart.guaranteed_bonus_by_lane, (0, 0, 3))
        self.assertEqual(choices[ironheart].projected_margins, (5, -2, 2))
        spent = replace(state, energy=0, staged=(self.sun, ironheart), plays=())
        self.assertEqual(action_projections(spent)[0].projected_margins, (5, -2, 2))

    def test_all_models_compare_passing_to_spending_in_another_lane(self):
        play = Play(1, 0, 3, 4)
        state = Observation(3, 1, (6, -2, 0), (play,), my_cards=((), (), (self.revealed,)))
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            with self.subTest(version=version):
                rows = action_features(state, version)
                np.testing.assert_allclose(rows[:, 3:6], np.tanh(np.array([[-2, 0, 10], [-2, 3, 6]]) / 10))
                policy = Policy.fresh(version)
                policy.weights[4] = 1
                self.assertIsNone(policy.rank(state)[0][0])
        self.assertEqual(state.my_cards[2][0].power, 3)

    def test_only_active_friendly_copies_gain_and_free_play_keeps_all_energy(self):
        free = replace(self.sun, cost=0, power=2)
        disabled = replace(free, lane=0)
        copy = replace(self.revealed, slot_index=1, power=None, copied_from_track_id=1)
        cards = ((self.revealed,), (self.revealed, copy), (RevealedCard(0, None, 3),))
        state = Observation(2, 2, (1, 2, 3), (free, disabled), staged=(self.sun, disabled),
                            locations=("deep_space", "isle_of_silence", "knowhere"), my_cards=cards,
                            enemy_cards=((), (), (self.revealed, RevealedCard(1, "cosmo", 3))))
        end, choices = action_projections(state)
        self.assertEqual(end.sunspot.bonus_by_lane, (0, 4, 2))
        self.assertEqual(end.projected_margins, (3, 6, 5))
        self.assertEqual(choices[free].projected_margins, (3, 6, 9))
        self.assertEqual(choices[free].played_power, 4)
        self.assertEqual(choices[disabled].played_power, 2)
        self.assertEqual(choices[disabled].sunspot.bonus_by_lane, (0, 4, 2))
        enemy_only = replace(state, plays=(disabled,), staged=(), my_cards=((), (), ()))
        self.assertEqual(action_projections(enemy_only)[1], {})
        self.assertIsNone(action_projections(enemy_only)[0].sunspot)

    def test_unreadable_cost_does_not_inherit_pass_bonus_or_invent_power(self):
        unknown = Play(1, 1, None, 2)
        no_power = Play(2, 1, 1, None)
        state = Observation(3, 1, (0, 0, 0), (unknown, no_power), staged=(self.sun,))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (0, 0, 3))
        self.assertIsNone(choices[unknown].sunspot.unspent_energy)
        self.assertEqual(choices[unknown].projected_margins, (0, 2, 0))
        self.assertIsNone(choices[no_power].played_power)
        self.assertEqual(choices[no_power].projected_margins, (0, 0, 2))
        np.testing.assert_array_equal(action_features(state)[:, 15], [0, 0, 1])

    def test_necrosha_and_baxter_resolve_after_energy_and_hand_changes(self):
        middle = replace(self.sun, lane=1)
        locations = ("savage_land", "baxter_building", "necrosha")
        state = Observation(6, 1, (-2, -5, 8), (self.sun, middle), locations=locations, hand_size=5,
                            my_cards=((), (), (RevealedCard(0, "devil_dinosaur", 12),)),
                            location_bonuses=location_bonuses(locations, ((2, 4), (0, 5), (12, 4))))
        _, choices = action_projections(state)
        right = choices[self.sun]
        self.assertEqual((right.location_power_change, right.sunspot.played_bonus, right.played_power), (-2, 5, 3))
        self.assertEqual(right.projected_margins, (-2, -5, 9))
        self.assertEqual(choices[middle].projected_margins, (2, 0, 10))
        np.testing.assert_allclose(action_features(state)[:, 10], np.tanh(np.array([3, 5, 0]) / 8))
        away = Play(1, 0, 1, 2)
        staged = replace(state, energy=5, plays=(away,), hand_size=4, staged=(middle,))
        end, options = action_projections(staged)
        self.assertEqual(end.projected_margins, choices[middle].projected_margins)
        self.assertEqual(options[away].margin_change_per_other_lane, -4)
        self.assertEqual(options[away].projected_margins, (0, -1, 4))

    def test_trace_keeps_badges_separate_and_omits_filtered_choices(self):
        chavez = Play(1, 1, 1, None, "america_chavez")
        dino = Play(2, 1, 5, 11, "devil_dinosaur")
        state = Observation(1, 1, (3, -6, 3), (chavez, self.sun), hand_size=3, staged=(dino,),
                            my_cards=((), (), (self.revealed,)))
        screen = ScreenState(GamePhase.MY_TURN, (), observation=state)
        log = decision_record(screen, [(None, 1), (chavez, 0)], False)
        play, end = log["sunspot_projections"]
        self.assertEqual((play["slot"], play["lane"], play["unspent_energy"]), (2, 2, 0))
        self.assertEqual(play["projected_margins"], (3, 3, 3))
        self.assertEqual((end["slot"], end["lane"], end["bonus_by_lane"]), (None, None, (0, 0, 1)))
        self.assertEqual(end["projected_margins"], (3, 5, 4))
        self.assertEqual(log["lane_margins"], state.margins)
        self.assertEqual(log["staged_plays"][0]["power_at_placement"], 11)


class LocationPowerTests(unittest.TestCase):
    def test_all_policies_compare_net_power_including_zero_and_negative(self):
        plays = tuple(Play(0, i, 1, 1) for i in range(3))
        state = Observation(1, 1, (0, 0, 0), plays, locations=("necrosha", "sewer_system", "jotunheim"))
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            with self.subTest(version=version):
                rows = action_features(state, version)
                np.testing.assert_allclose(rows[:, 10], np.tanh(np.array([-1, 0, 1, 0]) / 8))
                expected = np.array([[-1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 0]])
                np.testing.assert_allclose(rows[:, 3:6], np.tanh(expected / 10))
                policy = Policy.fresh(version)
                policy.weights[10] = 1
                self.assertEqual(policy.rank(state)[0][0], plays[2])
        self.assertEqual([p.power for p in state.plays], [1, 1, 1])

    def test_staged_cards_stack_once_without_touching_revealed_scores(self):
        ordinary = Play(0, 0, 1, 2, "america_chavez")
        zero = Play(1, 2, 1, 0, "sunspot")
        visible = RevealedCard(0, "iceman", 1)
        state = Observation(1, 1, (1, 0, -4), (ordinary, zero), staged=(ordinary, ordinary),
                            locations=("sewer_system", None, "necrosha"), my_cards=((visible,), (), ()))
        baseline, choices = action_projections(state)
        self.assertEqual(baseline.staged_location_changes, (-2, 0, 0))
        self.assertEqual(baseline.projected_margins, (3, 0, -4))
        self.assertEqual(choices[ordinary].projected_margins, (4, 0, -4))
        self.assertEqual(choices[zero].projected_margins, (3, 0, -6))
        self.assertEqual(state.margins, (1, 0, -4))
        self.assertEqual(state.my_cards[0][0].power, 1)
        log = decision_record(ScreenState(GamePhase.MY_TURN, (), observation=state), [(zero, 1), (None, 0)], False)
        play, end = log["location_power_projections"]
        self.assertEqual((play["slot"], play["lane"], play["power_change"], play["played_power"]), (2, 3, -2, -2))
        self.assertEqual((end["slot"], end["staged_power_changes"]), (None, (-2, 0, 0)))
        self.assertEqual([p["power_at_placement"] for p in log["staged_plays"]], [2, 2])

    def test_colossus_resists_drain_and_unknown_badges_stay_unknown(self):
        colossus = Play(0, 0, 2, 3, "colossus")
        unknown = Play(1, 0, 2, None)
        state = Observation(2, 1, (0, 1, 2), (colossus, unknown), staged=(unknown,),
                            locations=("necrosha", None, None))
        baseline, choices = action_projections(state)
        self.assertEqual(baseline.projected_margins, state.margins)
        self.assertEqual(choices[colossus].played_power, 3)
        self.assertNotIn(unknown, choices)
        self.assertEqual(action_features(state)[1, 15], 0)
        self.assertEqual(action_projections(replace(state, staged=(colossus,)))[0].projected_margins, (3, 1, 2))

    def test_replacement_and_cosmo_resolve_in_order_for_all_pending_cards(self):
        card = Play(0, 0, 2, 3, "armor")
        witch = Play(1, 0, 2, 3, "scarlet_witch")
        cosmo = Play(2, 0, 3, 3, "cosmo")
        state = Observation(3, 1, (0, 0, 0), (witch,), staged=(card,), locations=("necrosha", None, None))
        baseline, choices = action_projections(state)
        self.assertEqual(baseline.projected_margins, (1, 0, 0))
        self.assertEqual(choices[witch].projected_margins, (6, 0, 0))
        for queue, power in (((card, cosmo, witch), 3), ((card, witch, cosmo), 9)):
            pending = replace(state, staged=queue, plays=())
            self.assertEqual(action_projections(pending)[0].projected_margins[0], power)
        blocked = replace(state, enemy_cards=((RevealedCard(0, "cosmo", None),), (), ()))
        self.assertEqual(action_projections(blocked)[1][witch].projected_margins, (2, 0, 0))

    def test_dinosaur_loses_location_power_only_on_placement_then_tracks_the_hand(self):
        dino = Play(0, 2, 5, 12, "devil_dinosaur")
        state = Observation(6, 2, (-2, -3, -4), (dino,), hand_size=5, locations=(None, None, "necrosha"))
        candidate = action_projections(state)[1][dino]
        self.assertEqual((candidate.played_power, candidate.dinosaur.played_power), (10, 10))
        follow = Play(1, 2, 1, 0, "sunspot")
        pending = replace(state, energy=1, plays=(follow,), staged=(dino,), hand_size=4)
        baseline, choices = action_projections(pending)
        self.assertEqual(baseline.projected_margins, candidate.projected_margins)
        self.assertEqual(baseline.dinosaur.staged_power, (0, 0, 10))
        self.assertEqual(choices[follow].dinosaur.staged_power, (0, 0, 8))
        self.assertEqual(choices[follow].projected_margins, (-2, -3, 2))
        revealed = replace(state, energy=1, margins=(-2, -5, 8), plays=(follow,),
                           my_cards=((), (), (RevealedCard(0, "devil_dinosaur", 12),)))
        baseline, choices = action_projections(revealed)
        self.assertEqual(baseline.projected_margins, revealed.margins)
        self.assertEqual(choices[follow].dinosaur.revealed_power_change, (0, 0, -2))
        self.assertEqual(choices[follow].projected_margins, (-2, -5, 4))

    def test_spider_woman_compares_net_power_against_baxter_without_reducing_enemies_twice(self):
        spider = Play(0, 0, 5, 8, "spider_woman")
        other = replace(spider, lane=1)
        locations = ("necrosha", "baxter_building", None)
        state = Observation(5, 1, (-4, -8, -4), (spider, other), locations=locations,
                            enemy_cards=((RevealedCard(0, None, 3),), (), ()),
                            location_bonuses=location_bonuses(locations, ((0, 4), (0, 8), (0, 4))))
        _, results = baxter_projections(state)
        self.assertEqual(results[spider].reduced_enemy_power, 1)
        self.assertEqual(results[spider].projected_margins, (3, -8, -4))
        self.assertEqual(results[other].projected_margins, (0, 0, 0))


class DevilDinosaurTests(unittest.TestCase):
    dino = RevealedCard(0, "devil_dinosaur", 18)
    ordinary = Play(1, 2, 2, 3, "okoye")

    def test_hand_badge_excludes_itself_and_preserves_buffs(self):
        for size, badge, disabled in ((7, 16, 4), (7, 20, 8), (4, 11, 5), (1, 4, 4)):
            with self.subTest(size=size, badge=badge):
                plays = tuple(Play(0, lane, 5, badge, "devil_dinosaur") for lane in range(3))
                state = Observation(5, 1, (0, 0, 0), plays, hand_size=size,
                                    locations=("knowhere", "isle_of_silence", "deep_space"))
                baseline, choices = action_projections(state)
                self.assertEqual(baseline.projected_margins, state.margins)
                self.assertEqual([choices[p].dinosaur.played_power for p in plays], [badge, disabled, disabled])
                self.assertEqual(choices[plays[0]].dinosaur.hand_size_after, size - 1)
                powers = np.array([badge, disabled, disabled, 0])
                np.testing.assert_allclose(action_features(state)[:, 10], np.tanh(powers / 8))
                self.assertEqual([p.power for p in state.plays], [badge] * 3)

    def test_two_placements_price_each_badge_at_its_own_slot_in_the_queue(self):
        first = Play(0, 1, 4, 20, "devil_dinosaur")
        second = Play(0, 1, 4, 12, "devil_dinosaur")
        state = Observation(4, 1, (1, -2, 3), (second,), hand_size=5,
                            staged=(first, self.ordinary), my_cards=((self.dino,), (), ()))
        baseline, choices = action_projections(state)
        self.assertEqual(baseline.dinosaur.staged_power, (0, 18, 0))
        self.assertEqual(baseline.projected_margins, (-3, 16, 6))
        self.assertEqual(choices[second].dinosaur.staged_power, (0, 16, 0))
        self.assertEqual(choices[second].dinosaur.played_power, 12)
        self.assertEqual(choices[second].projected_margins, (-5, 26, 6))
        placed = replace(state, plays=(), hand_size=4, staged=(*state.staged, second))
        self.assertEqual(action_projections(placed)[0].projected_margins, choices[second].projected_margins)
        self.assertEqual(placed.staged[0].power, 20)

    def test_visible_copies_only_lose_power_while_active_and_can_make_passing_better(self):
        cards = ((self.dino, replace(self.dino, slot_index=1, power=None)), (self.dino,), (self.dino,))
        state = Observation(2, 1, (1, 6, -7), (self.ordinary,), hand_size=7, my_cards=cards,
                            locations=(None, "isle_of_silence", "deep_space"))
        baseline, choices = action_projections(state)
        self.assertEqual(baseline.projected_margins, state.margins)
        self.assertEqual(choices[self.ordinary].projected_margins, (-3, 6, -4))
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            policy = Policy.fresh(version)
            policy.weights[4] = 1
            self.assertIsNone(policy.rank(state)[0][0])
            features = action_features(state, version)
            np.testing.assert_allclose(features[:, 3:6], np.tanh(np.array([[-4, -3, 6], [-7, 1, 6]]) / 10))

    def test_cloning_vats_restores_a_card_after_all_placements(self):
        dino = Play(2, 1, 4, 16, "devil_dinosaur")
        state = Observation(4, 3, (1, -3, 3), (dino,), hand_size=7, locations=(None, "cloning_vats", None))
        result = action_projections(state)[1][dino]
        self.assertEqual((result.dinosaur.hand_size_after, result.dinosaur.played_power), (7, 18))
        follow = Play(0, 0, 0, 2, "america_chavez")
        pending = replace(state, staged=(dino,), hand_size=6, plays=(follow, replace(follow, lane=1)))
        baseline, choices = action_projections(pending)
        self.assertEqual(baseline.projected_margins, result.projected_margins)
        self.assertEqual(choices[follow].dinosaur.staged_power, (0, 16, 0))
        self.assertEqual(choices[replace(follow, lane=1)].dinosaur.staged_power, (0, 18, 0))

    def test_hand_generation_uses_remaining_cards_reveal_order_and_seven_card_cap(self):
        agent = Play(0, 1, 1, 3, "agent_13")
        moon = Play(1, 1, 4, 5, "moon_girl")
        cosmo = Play(2, 1, 3, 3, "cosmo")
        state = Observation(5, 1, (0, 0, 0), (agent, moon), hand_size=5, my_cards=((self.dino,), (), ()))
        for location, agent_size, moon_size in (
            (None, 5, 7), ("knowhere", 4, 4), ("deep_space", 4, 4), ("kamar_taj", 6, 7),
        ):
            results = devil_dinosaur_projections(replace(state, locations=(None, location, None)))
            self.assertEqual(results[agent].hand_size_after, agent_size)
            self.assertEqual(results[moon].revealed_power_change, ((moon_size - 5) * 2, 0, 0))
        for queue, size in (((agent, cosmo), 3), ((cosmo, agent), 2), ((agent, moon), 6), ((moon, agent), 5)):
            pending = replace(state, hand_size=2, staged=queue, plays=())
            self.assertEqual(devil_dinosaur_projections(pending)[None].hand_size_after, size)
        blocked = replace(state, enemy_cards=((), (RevealedCard(0, "cosmo", None),), ()))
        self.assertEqual(devil_dinosaur_projections(blocked)[agent].hand_size_after, 4)
        silent = replace(blocked, locations=(None, "isle_of_silence", None))
        self.assertEqual(devil_dinosaur_projections(silent)[agent].hand_size_after, 5)

    def test_unreadable_play_changes_hand_size_without_adding_estimated_points(self):
        spider = Play(3, 0, 4, 8, "spider_woman")
        witch = Play(5, 0, 1, None, "scarlet_witch")
        state = Observation(1, 2, (1, 10, -2), (witch,), staged=(spider,), hand_size=6,
                            my_cards=((), (self.dino,), ()), locations=("sewer_system", "cloning_vats", "elysium"))
        baseline, choices = action_projections(state)
        # Spider-Woman has 7 here until Scarlet Witch replaces Sewer System.
        self.assertEqual(baseline.projected_margins, (8, 8, -2))
        self.assertEqual(choices[witch].projected_margins, (9, 6, -2))
        pending = replace(state, plays=(), staged=(spider, witch), hand_size=5)
        self.assertEqual(action_projections(pending)[0], choices[witch])
        row = action_features(state)[0]
        self.assertEqual(row[15], 0)
        self.assertAlmostEqual(row[10], np.tanh(2 / 8))
        np.testing.assert_allclose(row[3:6], np.tanh(np.array([-2, 6, 9]) / 10))

    def test_replacing_cloning_vats_stops_later_copies_unless_cosmo_blocks_replacement(self):
        witch = Play(0, 2, 2, 3, "scarlet_witch")
        state = Observation(2, 1, (1, 1, 1), (self.ordinary,), staged=(witch,), hand_size=4,
                            my_cards=((self.dino,), (), ()), locations=(None, None, "cloning_vats"))
        self.assertEqual(devil_dinosaur_projections(state)[self.ordinary].hand_size_after, 3)
        blocked = replace(state, enemy_cards=((), (), (RevealedCard(0, "cosmo", 3),)))
        self.assertEqual(devil_dinosaur_projections(blocked)[self.ordinary].hand_size_after, 5)

    def test_no_invented_dinosaur_power_or_effect_from_enemy_or_unreadable_hand(self):
        unknown = Play(0, 1, 5, None, "devil_dinosaur")
        state = Observation(5, 1, (0, 0, 0), (unknown,), hand_size=5, enemy_cards=((self.dino,), (), ()))
        self.assertEqual(devil_dinosaur_projections(state), {})
        self.assertEqual(action_features(state)[0, 15], 0)
        for size in (0, 8):
            self.assertEqual(devil_dinosaur_projections(replace(state, hand_size=size, my_cards=state.enemy_cards)), {})
        last = replace(state, hand_size=0, staged=(Play(0, 1, 5, 4, "devil_dinosaur"),), plays=())
        self.assertEqual(action_projections(last)[0].projected_margins, (0, 4, 0))

    def test_trace_separates_observed_power_and_end_turn_from_offered_plays(self):
        dino = Play(1, 1, 5, 16, "devil_dinosaur")
        state = Observation(5, 1, (2, -2, 1), (dino, self.ordinary), hand_size=7, my_cards=((self.dino,), (), ()))
        screen = ScreenState(GamePhase.MY_TURN, ("END TURN",), observation=state)
        log = decision_record(screen, [(dino, 0.8), (None, 0.1)], False)
        self.assertEqual(log["lane_margins"], state.margins)
        self.assertEqual(log["baxter_projections"], [])
        play, end = log["devil_dinosaur_projections"]
        self.assertEqual((play["slot"], play["lane"], play["played_power"]), (2, 2, 16))
        self.assertEqual(play["projected_margins"], (0, 14, 1))
        self.assertEqual(play["revealed_power_change"], (-2, 0, 0))
        self.assertEqual((end["slot"], end["lane"], end["projected_margins"]), (None, None, state.margins))


class BaxterTests(unittest.TestCase):
    def board(self, margins, plays, source=1, staged=()):
        locations = tuple("baxter_building" if i == source else None for i in range(3))
        scores = tuple((max(m, 0), max(-m, 0)) for m in margins)
        return Observation(5, 1, margins, plays, staged=staged, locations=locations,
                           location_bonuses=location_bonuses(locations, scores))

    def test_losing_dinosaur_power_at_baxter_can_flip_both_other_lanes_once(self):
        away = Play(0, 0, 2, 3, "okoye")
        here = replace(away, lane=1)
        for lead, loss, final in ((1, -8, (-1, 0, -3)), (2, -4, (3, 1, 1)), (3, 0, (3, 2, 1))):
            state = replace(self.board((0, lead, 1), (away, here)), hand_size=7,
                            my_cards=((), (RevealedCard(0, "devil_dinosaur", 18),), ()))
            baseline, choices = action_projections(state)
            self.assertEqual(baseline.projected_margins, state.margins)
            self.assertEqual(choices[away].projected_margins, (3 + loss, lead - 2, 1 + loss))
            self.assertEqual(choices[away].margin_change_per_other_lane, loss)
            self.assertEqual(choices[here].projected_margins, (0, lead + 1, 1))
            pending = replace(state, staged=(away,), hand_size=6, plays=(here,))
            staged, after = baxter_projections(pending)
            self.assertEqual(staged, choices[away].projected_margins)
            self.assertEqual(after[here].projected_margins, final)

    def test_staged_dinosaur_and_removal_resolve_before_baxter_bonus(self):
        dino = Play(0, 1, 5, 16, "devil_dinosaur")
        shang = Play(1, 1, 4, 3, "shang_chi")
        state = replace(self.board((2, -16, -1), (shang,), staged=(dino,)), hand_size=6,
                        enemy_cards=((), (RevealedCard(0, None, 10),), ()))
        baseline, choices = baxter_projections(state)
        self.assertEqual(baseline, (6, 0, 3))
        self.assertEqual(choices[shang].projected_margins, (10, 11, 7))
        self.assertEqual(choices[shang].margin_change_per_other_lane, 4)
        self.assertEqual(action_features(state, OPPONENT_FEATURE_VERSION)[0, -1], 0)

    def test_only_the_change_in_lead_affects_other_lanes(self):
        for margin, power, delta in (
            (-3, 2, 0), (-3, 3, 4), (-3, 4, 8), (0, 2, 4), (0, 0, 0),
            (2, 3, 0), (2, -2, -4), (2, -3, -8),
        ):
            with self.subTest(margin=margin, power=power):
                play = Play(0, 1, 2, power)
                state = self.board((-2, margin, -4), (play,))
                baseline, projections = baxter_projections(state)
                expected = (-2 + delta, margin + power, -4 + delta)
                self.assertEqual(baseline, state.margins)
                self.assertEqual(projections[play].projected_margins, expected)
                self.assertEqual(projections[play].margin_change_per_other_lane, delta)
                np.testing.assert_allclose(action_features(state)[:, 3:6],
                                           np.tanh(np.sort([expected, state.margins]) / 10))

    def test_flip_can_change_the_preferred_lane_with_existing_feature_versions(self):
        for source in range(3):
            elsewhere = Play(0, (source + 1) % 3, 2, 3)
            flip = replace(elsewhere, lane=source)
            state = self.board((-2, -2, -2), (elsewhere, flip), source)
            for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
                with self.subTest(source=source, version=version):
                    policy = Policy.fresh(version)
                    policy.weights[4] = 1  # Score only the middle of the three projected margins.
                    self.assertEqual(policy.rank(replace(state, location_bonuses=()))[0][0], elsewhere)
                    self.assertEqual(policy.rank(state)[0][0], flip)

    def test_staged_power_is_shared_by_all_choices_and_only_earns_the_bonus_once(self):
        play = Play(0, 1, 1, 2)
        elsewhere = replace(play, lane=2)
        for staged_power, baseline, delta in ((2, (-2, -1, -4), 8), (3, (2, 0, 0), 4), (4, (6, 1, 4), 0)):
            with self.subTest(staged_power=staged_power):
                staged = (Play(1, 1, 1, 1), Play(0, 0, 1, None), Play(1, 1, 1, staged_power - 1))
                state = self.board((-2, -3, -4), (play, elsewhere), staged=staged)
                before, projections = baxter_projections(state)
                self.assertEqual(before, baseline)
                self.assertEqual(projections[play].margin_change_per_other_lane, delta)
                self.assertEqual(projections[play].projected_margins, (6, staged_power - 1, 4))
                other = (baseline[0], baseline[1], baseline[2] + 2)
                np.testing.assert_allclose(action_features(state)[1:, 3:6], np.tanh(np.sort([other, baseline]) / 10))
                self.assertEqual(state.margins, (-2, -3, -4))

    def test_no_flip_from_estimated_power_unconfirmed_scores_or_replaced_location(self):
        unknown = Play(0, 1, 3, None)
        witch = Play(1, 1, 2, 3, "scarlet_witch")
        state = self.board((0, -1, 0), (Play(2, 1, 2, 3),))
        uncertain = location_bonuses(state.locations, ((0, 0), (None, 1), (0, 0)))
        double = ("baxter_building", "baxter_building", None)
        for case in (
            replace(state, plays=(unknown, witch)), replace(state, staged=(unknown,)),
            replace(state, staged=(witch,)), replace(state, location_bonuses=uncertain),
            replace(state, locations=(None, "central_park", None)),
            replace(state, locations=double, location_bonuses=location_bonuses(double, ((0, 0), (0, 1), (0, 0)))),
        ):
            with self.subTest(case=case):
                self.assertEqual(baxter_projections(case), (case.margins, {}))
                np.testing.assert_array_equal(action_features(case), action_features(replace(case, location_bonuses=())))

    def test_trace_keeps_visible_scores_and_only_projects_offered_plays(self):
        tie, flip = Play(1, 1, 4, 3), Play(3, 1, 4, 4)
        state = self.board((-2, -3, -4), (tie, flip))
        screen = ScreenState(GamePhase.MY_TURN, ("END TURN",), observation=state)
        log = decision_record(screen, [(flip, 0.8), (None, 0.1)], False)
        self.assertEqual(log["lane_margins"], (-2, -3, -4))
        self.assertEqual(log["location_bonuses"][0]["leader"], "enemy")
        self.assertEqual(log["baxter_projections"], [{
            "slot": 4, "lane": 2, "projected_margins": (6, 1, 4), "margin_change_per_other_lane": 8,
        }])
        self.assertEqual(decision_record(screen, [(None, 0.1)], True)["baxter_projections"], [])

    def test_spider_woman_counts_revealed_targets_even_with_unknown_or_negative_power(self):
        spider = Play(0, 1, 5, 8, "spider_woman")
        enemies = (RevealedCard(0, None, None), RevealedCard(1, "armor", 0),
                   RevealedCard(2, None, -1), RevealedCard(3, "colossus", 12))
        for count, expected in enumerate(((-2, -2, -4), (-2, -1, -4), (2, 0, 0), (6, 1, 4), (6, 1, 4))):
            with self.subTest(enemies=count):
                state = replace(self.board((-2, -10, -4), (spider,)), enemy_cards=((), enemies[:count], ()))
                _, choices = baxter_projections(state)
                self.assertEqual(choices[spider].reduced_enemy_power, min(3, count))
                self.assertEqual(choices[spider].projected_margins, expected)
                for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
                    row = action_features(state, version)[0]
                    np.testing.assert_allclose(row[3:6], np.tanh(np.sort(expected) / 10))
                    self.assertAlmostEqual(row[10], np.tanh(8 / 8))
                self.assertEqual(state.enemy_cards[1], enemies[:count])

    def test_spider_woman_respects_cosmo_on_both_sides_and_reveal_order(self):
        spider = Play(0, 1, 5, 8, "spider_woman")
        enemy = RevealedCard(0, None, 10)
        cosmo = RevealedCard(1, "cosmo", None, remembered_name=True)
        guard = Play(1, 1, 3, 3, "cosmo")
        state = replace(self.board((-2, -11, -4), (spider,)), enemy_cards=((), (enemy,), ()))
        for blocked in (
            replace(state, enemy_cards=((), (enemy, cosmo), ())),
            replace(state, my_cards=((), (cosmo,), ())),
            replace(state, staged=(guard,)),
        ):
            self.assertEqual(enemy_power_reduction(blocked, spider), 0)
        self.assertEqual(enemy_power_reduction(replace(state, staged=(replace(guard, lane=0),)), spider), 1)
        self.assertEqual(baxter_projections(replace(state, staged=(guard, spider)))[0], (2, 0, 0))
        self.assertEqual(baxter_projections(replace(state, staged=(spider, guard)))[0], (6, 1, 4))

    def test_spider_woman_updates_remaining_targets_for_following_reveals(self):
        spider = Play(0, 1, 5, 8, "spider_woman")
        shang = Play(1, 1, 4, 3, "shang_chi")
        for power, destroyed in ((10, 0), (11, 10)):
            enemies = (RevealedCard(0, None, power), RevealedCard(1, None, 4))
            state = replace(self.board((-2, -14, -4), (shang,), staged=(spider,)), enemy_cards=((), enemies, ()))
            before, options = baxter_projections(state)
            self.assertEqual(before, (-2, -4, -4))
            self.assertEqual(options[shang].destroyed_enemy_power, destroyed)
            self.assertEqual(has_high_power_target(state, shang), bool(destroyed))
            self.assertEqual(options[shang].projected_margins, (6, 9, 4) if destroyed else (-2, -1, -4))
            swapped = replace(state, staged=(shang,), plays=(spider,))
            _, options = baxter_projections(swapped)
            self.assertEqual(options[spider].reduced_enemy_power, 1)
            self.assertEqual(options[spider].projected_margins, (6, power - 2, 4))
            self.assertEqual(state.enemy_cards[1], enemies)

    def test_spider_woman_compares_other_lanes_even_when_baxter_is_blocked(self):
        spider = Play(0, 1, 5, 8, "spider_woman")
        other = replace(spider, lane=0)
        targets = (RevealedCard(0, "cosmo", 3), RevealedCard(1, "colossus", 3))
        state = replace(self.board((-9, -9, 1), (spider, other)), enemy_cards=(targets, targets, ()))
        state = replace(state, locations=("isle_of_silence", "baxter_building", None))
        _, choices = baxter_projections(state)
        self.assertEqual(choices[spider].projected_margins, (-9, -1, 1))
        self.assertEqual(choices[other].projected_margins, (1, -9, 1))
        for location in ("knowhere", "deep_space"):
            self.assertEqual(enemy_power_reduction(replace(state, locations=(location, None, None)), other), 0)
        ordinary = replace(state, enemy_cards=((RevealedCard(0, None, 1),), (), ()))
        self.assertEqual(enemy_power_reduction(replace(ordinary, locations=("kamar_taj", None, None)), other), 2)

    def test_spider_woman_counts_survivors_and_stacks_once_per_copy(self):
        spider = Play(0, 1, 5, 8, "spider_woman")
        enemies = (RevealedCard(0, None, 10), RevealedCard(1, None, 12))
        state = replace(self.board((-2, -10, -4), (spider,)), enemy_cards=((), enemies, ()))
        shang = Play(1, 1, 4, 3, "shang_chi")
        self.assertEqual(enemy_power_reduction(replace(state, staged=(shang,)), spider), 1)
        armor = Play(2, 1, 2, 3, "armor")
        self.assertEqual(enemy_power_reduction(replace(state, staged=(armor, shang)), spider), 2)
        self.assertEqual(enemy_power_reduction(replace(state, staged=(shang, armor)), spider), 1)
        baseline, choices = baxter_projections(replace(state, staged=(replace(spider, slot=1),)))
        self.assertEqual(baseline, (2, 0, 0))
        self.assertEqual(choices[spider].projected_margins, (6, 10, 4))
        self.assertEqual(choices[spider].margin_change_per_other_lane, 4)

    def test_shang_chi_counts_one_target_in_the_margin_without_a_second_target_bonus(self):
        shang = Play(0, 1, 4, 3, "shang_chi")
        enemies = ((), (RevealedCard(0, None, 10), RevealedCard(1, "colossus", 12)), ())
        for margin, delta in ((-14, 0), (-13, 4), (-10, 8), (1, 0)):
            with self.subTest(margin=margin):
                state = replace(self.board((-2, margin, -4), (shang,)), enemy_cards=enemies)
                baseline, projections = baxter_projections(state)
                expected = (-2 + delta, margin + 13, -4 + delta)
                self.assertEqual(baseline, state.margins)
                self.assertEqual(projections[shang].projected_margins, expected)
                self.assertEqual(projections[shang].destroyed_enemy_power, 10)
                self.assertTrue(has_high_power_target(state, shang))
                row = action_features(state, OPPONENT_FEATURE_VERSION)[0]
                np.testing.assert_allclose(row[3:6], np.tanh(np.sort(expected) / 10))
                self.assertAlmostEqual(row[10], np.tanh(3 / 8))
                self.assertAlmostEqual(row[11], np.tanh((margin + 13) / 5) - np.tanh(margin / 5))
                self.assertEqual(row[-1], 0)

    def test_shang_chi_needs_a_single_clear_target_to_project_removal(self):
        shang = Play(0, 1, 4, 3, "shang_chi")
        state = self.board((1, -10, 2), (shang,))
        target = RevealedCard(0, None, 10)
        protected = RevealedCard(1, "colossus", None)
        known = replace(state, enemy_cards=((), (target, protected), ()))
        self.assertEqual(high_power_targets(known, shang, require_unique=True), (target,))
        for enemies, fallback in (
            ((), 0), ((replace(target, power=9),), 0), ((replace(target, power=None),), 0),
            ((replace(target, card_id="colossus"),), 0), ((target, RevealedCard(1, None, 12)), 1),
            ((target, RevealedCard(1, None, None)), 1),
        ):
            with self.subTest(enemies=enemies):
                case = replace(state, enemy_cards=((), enemies, ()))
                _, projections = baxter_projections(case)
                self.assertEqual(projections[shang].projected_margins, (1, -7, 2))
                self.assertEqual(projections[shang].destroyed_enemy_power, 0)
                self.assertEqual(action_features(case, OPPONENT_FEATURE_VERSION)[0, -1], fallback)

    def test_shang_chi_compares_two_clear_targets_using_the_same_margin_features(self):
        baxter = Play(0, 1, 4, 3, "shang_chi")
        other = replace(baxter, lane=0)
        target = (RevealedCard(0, None, 10),)
        state = replace(self.board((-10, -10, -1), (other, baxter)), enemy_cards=(target, target, ()))
        _, choices = baxter_projections(state)
        self.assertEqual(choices[baxter].projected_margins, (-2, 3, 7))
        self.assertEqual(choices[other].projected_margins, (3, -10, -1))
        self.assertEqual(choices[other].margin_change_per_other_lane, 0)
        policy = Policy.fresh(OPPONENT_FEATURE_VERSION)
        policy.weights[4] = 1
        policy.weights[-1] = 2
        np.testing.assert_array_equal(action_features(state, OPPONENT_FEATURE_VERSION)[:, -1], [0, 0, 0])
        self.assertEqual(policy.rank(state)[0][0], baxter)
        protected = replace(state, my_cards=((), (RevealedCard(0, "armor", 3),), ()))
        self.assertEqual(policy.rank(protected)[0][0], other)

    def test_shang_chi_respects_both_sides_protection_and_reveal_order(self):
        shang = Play(0, 1, 4, 3, "shang_chi")
        enemy = RevealedCard(0, None, 12)
        state = replace(self.board((-2, -12, -4), (shang,)), enemy_cards=((), (enemy,), ()))
        for name in ("armor", "cosmo"):
            with self.subTest(blocker=name):
                blocker = RevealedCard(1, name, 2)
                for protected in (
                    replace(state, my_cards=((), (blocker,), ())),
                    replace(state, enemy_cards=((), (enemy, blocker), ())),
                ):
                    _, projections = baxter_projections(protected)
                    self.assertEqual(projections[shang].projected_margins, (-2, -9, -4))
                    self.assertEqual(action_features(protected, OPPONENT_FEATURE_VERSION)[0, -1], 0)
                guard = Play(1, 1, 2, 2, name)
                before, _ = baxter_projections(replace(state, staged=(guard, shang)))
                after, _ = baxter_projections(replace(state, staged=(shang, guard)))
                self.assertEqual(before, (-2, -7, -4))
                self.assertEqual(after, (6, 5, 4))

    def test_pending_shang_chi_consumes_the_target_once_and_only_in_its_lane(self):
        shang = Play(0, 1, 4, 3, "shang_chi")
        copy = replace(shang, slot=1)
        elsewhere = replace(copy, lane=0)
        target = (RevealedCard(0, None, 10),)
        state = replace(self.board((-10, -13, -4), (shang, copy, elsewhere)), enemy_cards=(target, target, ()))
        _, choices = baxter_projections(state)
        self.assertEqual(choices[shang], choices[copy])
        self.assertEqual(choices[copy].projected_margins, (-6, 0, 0))
        pending = replace(state, plays=(copy, elsewhere), staged=(shang,))
        baseline, choices = baxter_projections(pending)
        self.assertEqual(baseline, (-6, 0, 0))
        self.assertEqual(choices[copy].projected_margins, (-2, 3, 4))
        self.assertEqual(choices[copy].destroyed_enemy_power, 0)
        self.assertFalse(has_high_power_target(pending, copy))
        other_result = action_projections(pending)[1][elsewhere]
        self.assertEqual(other_result.destroyed_enemy_power, 10)
        self.assertEqual(other_result.projected_margins, (7, 0, 0))
        np.testing.assert_array_equal(action_features(pending, OPPONENT_FEATURE_VERSION)[:, -1], [0, 0, 0])
        both, _ = baxter_projections(replace(state, staged=(shang, copy), plays=()))
        self.assertEqual(both, (-2, 3, 4))


class AgentTests(unittest.TestCase):
    @patch("src.control.live.Quartz.CGSessionCopyCurrentDictionary", return_value=None)
    @patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=False)
    def test_play_identifies_missing_desktop_without_sending_input(self, capture, session):
        with self.assertRaisesRegex(RuntimeError, "No macOS desktop session.*Terminal"):
            play_match(Mock(), Mock(), execute=False, timeout=40, wait=15)

    @patch("src.control.live.Quartz.CGSessionCopyCurrentDictionary", return_value={"session": True})
    @patch("src.control.live.find_snap_window")
    @patch("src.control.live.Quartz.CGPreflightPostEventAccess", return_value=False)
    @patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=False)
    def test_play_reports_missing_access_before_window_lookup(self, capture, mouse, find, session):
        with self.assertRaisesRegex(RuntimeError, "Screen Recording, Accessibility"):
            play_match(Mock(), Mock(), execute=True, queue=True, timeout=40, wait=15)
        mouse.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "Screen Recording"):
            play_match(Mock(), Mock(), execute=False, timeout=40, wait=15)
        mouse.assert_not_called()
        find.assert_not_called()

    def test_decision_log_distinguishes_policy_pass_and_energy_filter(self):
        card = HandCard(0, (0.50, 0.81), (0.44, 0.78, 0.56, 0.89), True, 2, 3)
        play = Play(0, 1, 2, 3)
        observed = ScreenState(
            GamePhase.MY_TURN, ("END TURN", "2 / 6"), 2, 6,
            Observation(2, 5, (0, 0, 0), (play,)), (card,), energy_from_ui=2, energy_source="badge_template",
        )
        ranked_pass = decision_record(observed, [(None, 0.7), (play, 0.5)], retry=False)
        self.assertEqual(ranked_pass["reason"], "policy_preferred_end_turn")
        self.assertEqual(ranked_pass["best_play"]["q"], 0.5)
        self.assertEqual(ranked_pass["detected_cards"][0]["offered_lanes"], [2])

        filtered = ScreenState(
            GamePhase.MY_TURN, observed.button, 2, 6,
            Observation(1, 5, (0, 0, 0), ()), (card,), energy_from_ui=1, energy_source="vision_ocr_1x",
        )
        forced_pass = decision_record(filtered, [(None, 0.7)], retry=False)
        self.assertEqual(forced_pass["reason"], "energy_filter_excluded_plays")
        self.assertEqual(forced_pass["energy_read"], 1)
        self.assertTrue(forced_pass["detected_cards"][0]["playable_badge"])
        self.assertIsNone(forced_pass["best_play"])
        self.assertEqual(decision_record(filtered, [(None, 0.7)], retry=True)["reason"], "retry_end_turn")

    def test_saved_policy_beats_random_on_held_out_drills(self):
        policy = Policy.fresh()
        train(policy, 700, 42, lambda *_: None)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            policy.save(path)
            saved = Policy.load(path)
        self.assertEqual(saved.episodes, 700)
        np.testing.assert_array_equal(saved.weights, policy.weights)
        self.assertGreater(sum(evaluate(saved, 200, 2026)), sum(evaluate(None, 200, 2026)))

    def test_order_changes_revealed_power_and_policy_input(self):
        sequences = (("america_chavez", "ironheart"), ("ironheart", "america_chavez"))
        observations = []
        for sequence, expected in zip(sequences, (5, 2)):
            drill = OrderDrill(np.random.default_rng(2026))
            for card_id in sequence:
                action = next(play for play in drill.observe().plays if play.card_id == card_id)
                self.assertEqual(drill.step(action), (0, False))
                self.assertEqual(drill.resolved_power, 0)
            observation = drill.observe()
            observations.append(observation)
            self.assertEqual(tuple(play.card_id for play in observation.staged), sequence)
            self.assertEqual(drill.step(None), (1 if expected == 5 else -1, True))
            self.assertEqual(drill.resolved_power, expected)
            projected = action_projections(observation)[0].projected_margins
            self.assertEqual(projected[drill.target_lane], expected - drill.target_power)
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            forward, reverse = (action_features(obs, version) for obs in observations)
            self.assertGreater(forward[0, 5], reverse[0, 5])

    def test_order_policy_beats_random_with_unseen_slots_and_target_lanes(self):
        policy = Policy.fresh(ORDER_FEATURE_VERSION)
        train(policy, 1600, 42, lambda *_: None, OrderDrill)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            policy.save(path)
            saved = Policy.load(path)
        self.assertEqual(saved.feature_version, ORDER_FEATURE_VERSION)
        self.assertEqual(evaluate(saved, 100, 2026, OrderDrill), [1] * 100)
        self.assertLess(sum(evaluate(None, 100, 2026, OrderDrill)), 0)

    def test_shang_chi_sees_the_target_when_equal_total_lanes_are_swapped(self):
        drills = [ShangChiDrill(np.random.default_rng(12), pair) for pair in ((0, 1), (1, 0))]
        first, swapped = (drill.observe() for drill in drills)
        self.assertEqual(first.margins[:2], (-12, -12))
        for version in (FEATURE_VERSION, ORDER_FEATURE_VERSION, OPPONENT_FEATURE_VERSION):
            rows = action_features(first, version)
            np.testing.assert_array_equal(rows, action_features(swapped, version)[[1, 0, 2]])
            self.assertAlmostEqual(rows[0, 4], np.tanh(min(3, first.margins[2]) / 10))
            self.assertAlmostEqual(rows[1, 4], np.tanh(-9 / 10))
            if version == OPPONENT_FEATURE_VERSION:
                np.testing.assert_array_equal(rows[:, -1], [0, 0, 0])
        for drill in drills:
            for action in drill.plays:
                self.assertEqual(drill.step(action), (1 if action.lane == drill.target_lane else -1, True))

    def test_shang_chi_uses_visible_power_at_the_threshold_even_without_a_card_name(self):
        state = ShangChiDrill(np.random.default_rng(12), (0, 1)).observe()
        for power, expected in ((None, 0), (9, 0), (10, 10), (15, 15)):
            with self.subTest(power=power):
                updated = replace(state, enemy_cards=((RevealedCard(0, None, power),), *state.enemy_cards[1:]))
                features = action_features(updated, OPPONENT_FEATURE_VERSION)
                result = action_projections(updated)[1][updated.plays[0]]
                self.assertEqual(result.destroyed_enemy_power, expected)
                self.assertEqual(result.projected_margins[0], -9 + expected)
                np.testing.assert_array_equal(features[:, -1], [0, 0, 0])

    def test_shang_chi_ignores_protected_decoys_in_every_lane_pair(self):
        policy = Policy.fresh(OPPONENT_FEATURE_VERSION)
        policy.weights[4] = 1
        for protection in ShangChiDrill.PROTECTIONS:
            for target, decoy in permutations(range(3), 2):
                with self.subTest(protection=protection, target=target, decoy=decoy):
                    drill = ShangChiDrill(np.random.default_rng(12), (target, decoy), protection=protection)
                    state = drill.observe()
                    self.assertEqual((state.margins[target], state.margins[decoy]), (-12, -12))
                    self.assertEqual({p.lane for p in state.plays}, {target, decoy})
                    self.assertEqual(policy.rank(state)[0][0].lane, target)
                    for play in state.plays:
                        self.assertEqual(has_high_power_target(state, play), play.lane == target)
                        self.assertEqual(drill.step(play), (1 if play.lane == target else -1, True))

    def test_colossus_only_protects_itself_and_ongoing_can_be_disabled(self):
        play = Play(0, 0, 4, 3, "shang_chi")
        colossus = RevealedCard(0, "colossus", 12)
        other = RevealedCard(1, None, 10)
        state = Observation(4, 1, (0, 0, 0), (play,), enemy_cards=((colossus, other), (), ()))
        self.assertEqual(high_power_targets(state, play), (other,))
        self.assertFalse(has_high_power_target(state, replace(play, card_id="cable")))
        self.assertFalse(has_high_power_target(state, None))
        for blocker in ("armor", "cosmo"):
            with self.subTest(blocker=blocker):
                lane = (colossus, other, RevealedCard(2, blocker, None, remembered_name=True))
                protected = replace(state, enemy_cards=(lane, (), ()))
                self.assertFalse(has_high_power_target(protected, play))
                silenced = replace(protected, locations=("isle_of_silence", None, None))
                self.assertEqual(high_power_targets(silenced, play), (colossus, other))

    def test_staged_protection_only_affects_later_plays_in_its_lane(self):
        state = ShangChiDrill(np.random.default_rng(12), (0, 1)).observe()
        for blocker in ("armor", "cosmo"):
            with self.subTest(blocker=blocker):
                staged = Play(1, 0, 2, 2, blocker)
                here = replace(state, staged=(staged,))
                elsewhere = replace(state, staged=(replace(staged, lane=1),))
                self.assertFalse(has_high_power_target(here, state.plays[0]))
                self.assertTrue(has_high_power_target(elsewhere, state.plays[0]))
                self.assertTrue(has_high_power_target(
                    replace(here, locations=("isle_of_silence", None, None)), state.plays[0],
                ))

    def test_shang_chi_policy_learns_the_target_with_existing_weights_frozen(self):
        baseline = Policy.fresh()
        baseline.weights[:] = np.linspace(-0.1, 0.1, FEATURE_COUNT)
        baseline.weights[4] = 1
        original_weights = baseline.weights.copy()
        policy = baseline.with_opponent_features()
        partial = ShangChiDrill(np.random.default_rng(12), (1, 0), hidden_badge=True)
        obs = partial.observe()
        self.assertEqual(partial.enemy_powers[1], (10, 2))
        self.assertIsNone(obs.enemy_cards[1][1].power)
        self.assertEqual(action_projections(obs)[1][obs.plays[1]].destroyed_enemy_power, 0)
        np.testing.assert_array_equal(action_features(obs, OPPONENT_FEATURE_VERSION)[:, -1], [0, 1, 0])
        self.assertNotEqual(policy.rank(obs)[0][0], obs.plays[1])
        train(policy, 600, 42, lambda *_: None, ShangChiDrill, trainable_from=FEATURE_COUNT)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy-opponent.npz"
            policy.save(path)
            saved = Policy.load(path)
        np.testing.assert_array_equal(baseline.weights, original_weights)
        np.testing.assert_array_equal(saved.weights[:FEATURE_COUNT], original_weights)
        self.assertGreater(saved.weights[-1], 0)
        self.assertEqual(saved.rank(obs)[0][0], obs.plays[1])
        self.assertEqual(evaluate(saved, 100, 2026, ShangChiDrill), [1] * 100)

    def test_load_previous_order_checkpoint_with_new_location_features(self):
        old_weights = np.arange(183, dtype=float)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy.npz"
            np.savez(path, version=2, weights=old_weights, episodes=7)
            saved = Policy.load(path)
        self.assertEqual(saved.feature_version, ORDER_FEATURE_VERSION)
        self.assertEqual(saved.episodes, 7)
        np.testing.assert_array_equal(saved.weights[:183], old_weights)
        np.testing.assert_array_equal(saved.weights[183:], np.zeros(3))
        observation = Observation(
            4, 2, (0, 0, 0), tuple(Play(0, lane, 2, 4, "cable") for lane in range(3)),
            locations=("cloning_vats", "jotunheim", "genosha"),
        )
        features = action_features(observation, ORDER_FEATURE_VERSION)
        np.testing.assert_array_equal(features[:-1, -3:], np.eye(3))
        np.testing.assert_array_equal(features[-1, -3:], np.zeros(3))

    def test_failed_pair_follows_shifted_card_until_next_turn(self):
        window = WindowRect(0, 0, 631, 936, "SNAP", "SNAP", 42, 42)
        first_card = HandCard(0, (0.43, 0.81), (0.37, 0.78, 0.49, 0.89), True, 1, 2)
        second_card = HandCard(1, (0.57, 0.81), (0.51, 0.78, 0.63, 0.89), True, 1, 4)
        shifted_card = HandCard(0, (0.50, 0.81), (0.44, 0.78, 0.56, 0.89), True, 1, 4)
        first_left, first_mid = Play(0, 0, 1, 2, "america_chavez"), Play(0, 1, 1, 2, "america_chavez")
        second_left, second_mid = Play(1, 0, 1, 4, "cable"), Play(1, 1, 1, 4, "cable")
        shifted_left, shifted_mid = Play(0, 0, 1, 4, "cable"), Play(0, 1, 1, 4, "cable")

        def turn(number, energy, hand, plays):
            return ScreenState(GamePhase.MY_TURN, ("END TURN", f"{number}/6"), number, 6,
                               Observation(energy, 7 - number, (0, 0, 0), plays), hand)

        first = turn(4, 2, (first_card, second_card), (first_left, first_mid, second_left, second_mid))
        shifted = turn(4, 1, (shifted_card,), (shifted_left, shifted_mid))
        next_turn = turn(5, 1, (shifted_card,), (shifted_left, shifted_mid))
        spent = turn(5, 0, (), ())
        resolving = ScreenState(GamePhase.RESOLVING, ("WAITING",))
        result = ScreenState(GamePhase.GAME_OVER, ("NEXT",), result="VICTORY", results_open=True)
        reader = Mock(config={"ui": {"end_turn_click": (0.88, 0.94)},
                              "lanes": [{"drop_point": (0.25, 0.63)}, {"drop_point": (0.50, 0.63)}]})
        reader.read.side_effect = lambda frame, **_: frame
        choices = iter((second_left, first_left, None, shifted_left, None))
        offered = []
        recorded_staged = []

        def rank(observation):
            offered.append(set(observation.plays))
            recorded_staged.append(observation.staged)
            chosen = next(choices)
            self.assertIn(chosen, observation.actions)
            return [(chosen, 1.0)] + [(action, 0.0) for action in observation.actions if action != chosen]

        with (
            patch("src.control.live.find_snap_window", return_value=window),
            patch("src.control.live.current_window", return_value=window),
            patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=True),
            patch("src.control.live.Quartz.CGPreflightPostEventAccess", return_value=True),
            patch("src.control.live.ScreenCapturer") as capture,
            patch("src.control.live.assert_input_target"),
            patch("src.control.live.smooth_drag_norm") as drag,
            patch("src.control.live.click_norm"),
            patch("src.control.live.move_norm"),
            patch("src.control.live.monotonic", side_effect=count(step=0.8)),
            patch("src.control.live.sleep"),
            redirect_stdout(io.StringIO()),
        ):
            capture.return_value.grab_window.side_effect = (
                [first] * 4 + [shifted] * 2 + [resolving] * 2 + [next_turn] * 2
                + [spent] * 2 + [resolving] * 2 + [result] * 2
            )
            play_match(reader, Mock(rank=rank), execute=True, timeout=60, wait=25)

        self.assertEqual(drag.call_count, 3)
        self.assertEqual(offered[1], {first_left, first_mid, second_mid})
        self.assertEqual(offered[2], {shifted_mid})
        self.assertEqual(offered[3], {shifted_left, shifted_mid})
        self.assertEqual(recorded_staged, [(), (), (first_left,), (), (shifted_left,)])

    def test_acknowledged_turn_can_resolve_past_45_seconds_but_not_forever(self):
        window = WindowRect(0, 0, 631, 936, "SNAP", "SNAP", 42, 42)
        spent = ScreenState(GamePhase.MY_TURN, ("END TURN", "5/6"), 5, 6,
                            Observation(0, 2, (0, 0, 0), ()))
        reveal = ScreenState(GamePhase.RESOLVING, ("РЛИИE",))
        final = ScreenState(GamePhase.MY_TURN, ("END TURN", "FINAL TURN"),
                            observation=Observation(6, 1, (2, 0, 0), ()), final_turn=True)
        result = ScreenState(GamePhase.GAME_OVER, ("NEXT",), result="DEFEATED", results_open=True)
        reader = Mock(config={"ui": {"end_turn_click": (0.88, 0.94)}})
        reader.read.side_effect = lambda frame, **_: frame
        clock = 0.0

        def advance(dt):
            nonlocal clock
            clock += dt

        def frame(_):
            if clock < 1:
                return spent
            if clock < 56:
                return reveal
            return final if clock < 58 else result

        with (
            patch("src.control.live.find_snap_window", return_value=window),
            patch("src.control.live.current_window", return_value=window),
            patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=True),
            patch("src.control.live.Quartz.CGPreflightPostEventAccess", return_value=True),
            patch("src.control.live.ScreenCapturer") as capture,
            patch("src.control.live.assert_input_target"),
            patch("src.control.live.click_norm") as click,
            patch("src.control.live.move_norm"),
            patch("src.control.live.monotonic", side_effect=lambda: clock),
            patch("src.control.live.sleep", side_effect=advance),
            redirect_stdout(io.StringIO()),
        ):
            capture.return_value.grab_window.side_effect = frame
            play_match(reader, Policy.fresh(), execute=True, timeout=180, wait=45)
            self.assertEqual(click.call_count, 2)
            clock = 0
            capture.return_value.grab_window.side_effect = lambda _: spent if clock < 1 else reveal
            with self.assertRaisesRegex(RuntimeError, "90 seconds"):
                play_match(reader, Policy.fresh(), execute=True, timeout=180, wait=45)
            self.assertEqual(click.call_count, 3)

    def test_live_loop_confirms_drag_and_does_not_repeat_end_turn(self):
        window = WindowRect(0, 0, 631, 936, "SNAP", "SNAP", 42, 42)
        card = HandCard(0, (0.50, 0.81), (0.44, 0.78, 0.56, 0.89), True, 1, 2)
        first = ScreenState(GamePhase.MY_TURN, ("END TURN", "5 / 6"), 5, 6,
                            Observation(1, 2, (0, 0, 0), (Play(0, 0, 1, 2),)), (card,))
        spent = ScreenState(GamePhase.MY_TURN, first.button, 5, 6, Observation(0, 2, (0, 0, 0), ()))
        final = ScreenState(GamePhase.MY_TURN, ("END TURN", "FINAL TURN"),
                            observation=Observation(1, 1, (2, 0, 0), ()), final_turn=True)
        resolving = ScreenState(GamePhase.RESOLVING, ("WAITING",))
        rewards = ScreenState(GamePhase.GAME_OVER, ("COLLECT REWARDS",))
        banner = ScreenState(GamePhase.GAME_OVER, (), result="VICTORY")
        result = ScreenState(GamePhase.GAME_OVER, ("NEXT",), result="VICTORY", results_open=True)
        reader = Mock(config={
            "ui": {"end_turn_click": (0.88, 0.94), "collect_rewards_click": (0.89, 0.941)},
            "lanes": [{"drop_point": (0.25, 0.63)}],
        })
        reader.read.side_effect = lambda frame, **_: frame
        with (
            patch("src.control.live.find_snap_window", return_value=window),
            patch("src.control.live.current_window", return_value=window),
            patch("src.control.live.Quartz.CGPreflightScreenCaptureAccess", return_value=True),
            patch("src.control.live.Quartz.CGPreflightPostEventAccess", return_value=True),
            patch("src.control.live.ScreenCapturer") as capture,
            patch("src.control.live.assert_input_target"),
            patch("src.control.live.smooth_drag_norm") as drag,
            patch("src.control.live.click_norm") as click,
            patch("src.control.live.move_norm"),
            patch("src.control.live.monotonic", side_effect=count(step=0.8)),
            patch("src.control.live.sleep"),
            redirect_stdout(io.StringIO()) as stdout,
        ):
            capture.return_value.grab_window.side_effect = (
                [first] * 2 + [spent] * 2 + [resolving] * 2 + [spent] * 2
                + [final] * 2 + [resolving] * 2 + [final] * 2 + [banner] * 2 + [rewards] * 3 + [result] * 2
            )
            play_match(reader, Policy.fresh(), execute=True, timeout=40, wait=15)
        drag.assert_called_once_with(window, 0.5, 0.81, 0.25, 0.63)
        self.assertEqual(click.call_count, 3)
        click.assert_called_with(window, 0.89, 0.941, hold_sec=0.14)
        self.assertIn("Match finished: VICTORY", stdout.getvalue())
        capture.return_value.close.assert_called_once()
