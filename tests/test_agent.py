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
from src.core.policy import (
    FEATURE_COUNT, OPPONENT_FEATURE_VERSION, ORDER_FEATURE_VERSION, Observation, Play, Policy, action_features,
    has_high_power_target, high_power_targets,
)
from src.core.state import GamePhase, HandCard, RevealedCard
from src.core.training import OrderDrill, ShangChiDrill, evaluate, train
from src.core.window import WindowRect
from src.vision.screen_reader import ScreenState


class AgentTests(unittest.TestCase):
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
        np.testing.assert_array_equal(action_features(observations[0]), action_features(observations[1]))
        forward, reverse = (action_features(obs, ORDER_FEATURE_VERSION) for obs in observations)
        self.assertFalse(np.array_equal(forward, reverse))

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
        np.testing.assert_array_equal(action_features(first), action_features(swapped))
        np.testing.assert_array_equal(action_features(first, OPPONENT_FEATURE_VERSION)[:, -1], [1, 0, 0])
        np.testing.assert_array_equal(action_features(swapped, OPPONENT_FEATURE_VERSION)[:, -1], [0, 1, 0])
        for drill in drills:
            for action in drill.plays:
                self.assertEqual(drill.step(action), (1 if action.lane == drill.target_lane else -1, True))

    def test_shang_chi_uses_visible_power_at_the_threshold_even_without_a_card_name(self):
        state = ShangChiDrill(np.random.default_rng(12), (0, 1)).observe()
        for power, expected in ((None, 0), (9, 0), (10, 1)):
            with self.subTest(power=power):
                updated = replace(state, enemy_cards=((RevealedCard(0, None, power),), *state.enemy_cards[1:]))
                features = action_features(updated, OPPONENT_FEATURE_VERSION)
                np.testing.assert_array_equal(features[:, -1], [expected, 0, 0])

    def test_shang_chi_ignores_protected_decoys_in_every_lane_pair(self):
        policy = Policy.fresh(OPPONENT_FEATURE_VERSION)
        policy.weights[-1] = 1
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
        original_weights = baseline.weights.copy()
        policy = baseline.with_opponent_features()
        train(policy, 600, 42, lambda *_: None, ShangChiDrill, trainable_from=FEATURE_COUNT)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "policy-opponent.npz"
            policy.save(path)
            saved = Policy.load(path)
        np.testing.assert_array_equal(baseline.weights, original_weights)
        np.testing.assert_array_equal(saved.weights[:FEATURE_COUNT], original_weights)
        self.assertGreater(saved.weights[-1], 0)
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
