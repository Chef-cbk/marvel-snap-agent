from base64 import b64decode
from dataclasses import replace
from pathlib import Path
import re
from unittest import TestCase
from unittest.mock import patch

from snap import parse_args
from src.control.live import projection_records
from src.core.effects import CARDS, KAZAR_COSTS, ONE_COST_CARDS
from src.core.policy import Observation, Play, Policy, action_projections
from src.core.state import HeldCard, RevealedCard
from src.vision.card_identity import read_card_name


class KaZarTests(TestCase):
    kazar = Play(0, 0, 4, 6, "ka_zar")
    blue = Play(1, 1, 5, 4, "blue_marvel")
    iceman = Play(2, 2, 1, 2, "iceman")
    girl = Play(0, 0, 1, 2, "squirrel_girl")
    blade = Play(0, 0, 1, 3, "blade")
    sword = Play(0, 0, 3, 7, "sword_master")

    def test_user_deck_matches_catalog_and_name_reader(self):
        path = Path(__file__).resolve().parents[1] / "config/kazar-deck.txt"
        lines = path.read_text().splitlines()
        deck = [(read_card_name(label.upper().split()), int(cost))
                for cost, label in re.findall(r"^# \((\d+)\) (.+)$", "\n".join(lines), re.M)]
        self.assertEqual(deck, list(KAZAR_COSTS.items()))
        self.assertEqual(len(deck), 12)
        self.assertTrue(all(name in CARDS and (name in ONE_COST_CARDS) == (cost == 1) for name, cost in deck))
        self.assertEqual(set(b64decode(lines[-1]).decode().split(",")), {
            "BlMrvlA", "KZr5", "Bshp6", "StrngG9", "SwrdMstrB", "Angl6",
            "Snspt7", "AntMn6", "AmrcChvzD", "Icmn6", "SqrrlGrlC", "Bld5",
        })

    def test_cli_and_ocr(self):
        for command in ("inspect", "play"):
            with patch("sys.argv", ["snap.py", command]):
                self.assertEqual(parse_args().deck, "kazar")
            with patch("sys.argv", ["snap.py", command, "--deck", "dino-tempo"]):
                self.assertEqual(parse_args().deck, "dino-tempo")
        for label in ("KA-ZAR", "KAZAR", "KA ZAR"):
            self.assertEqual(read_card_name([label]), "ka_zar")

    def test_buff_changes_which_card_wins_two_lanes_without_changing_the_model(self):
        board = tuple((RevealedCard(0, "iceman", 2), RevealedCard(1, "ant_man", 1)) for _ in range(3))
        bigger = Play(1, 0, 4, 7, None)
        state = Observation(4, 1, (-1, -1, -1), (self.kazar, bigger), my_cards=board, deck="kazar")
        # Only score the middle margin, the deciding lane for a two-lane win.
        policy = Policy.fresh()
        policy.weights[4] = 1
        self.assertEqual(policy.rank(state)[0][0], self.kazar)
        _, choices = action_projections(state)
        self.assertEqual(choices[self.kazar].projected_margins, (7, 1, 1))
        self.assertEqual(choices[bigger].projected_margins, (6, -1, -1))
        old = replace(state, deck="dino-tempo")
        self.assertEqual(action_projections(old)[1], {})
        self.assertEqual(policy.rank(old), policy.rank(replace(old, deck=None)))

    def test_revealed_buff_only_applies_to_new_known_one_cost_allies(self):
        cards = ((RevealedCard(0, "ka_zar", 6),), (RevealedCard(0, "ant_man", 2),), ())
        plays = (replace(self.iceman, cost=0), Play(1, 2, 1, 3, "armor"), Play(2, 2, 1, 2, None))
        state = Observation(2, 2, (6, 2, 0), plays, my_cards=cards, deck="kazar")
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, state.margins)
        self.assertEqual([choices[p].played_power for p in plays], [3, 3, 2])
        self.assertEqual(choices[plays[0]].projected_margins, (6, 2, 3))
        self.assertEqual(projection_records(state)["zoo_projections"][0]["kazar_by_lane"], (0, 0, 1))

    def test_staging_order_and_visible_slots_do_not_double_count(self):
        for first, second in ((self.iceman, self.kazar), (self.kazar, self.iceman)):
            state = Observation(6, 1, (0, 0, 0), (second,), staged=(first,), deck="kazar")
            self.assertEqual(action_projections(state)[1][second].projected_margins, (6, 0, 3))
        state = Observation(5, 1, (0, 0, 0), (self.blue,), staged=(self.kazar, self.iceman),
                            occupied_by_lane=(1, 1, 1), deck="kazar")
        # The middle lane has one revealed ally with an unknown name.
        result = action_projections(state)[1][self.blue]
        self.assertEqual(result.zoo.blue_marvel_by_lane, (1, 1, 1))
        self.assertEqual(result.projected_margins, (7, 5, 4))
        end = replace(state, staged=(*state.staged, self.blue), occupied_by_lane=(1, 2, 1), plays=())
        self.assertEqual(action_projections(end)[0].projected_margins, result.projected_margins)

    def test_silenced_source_does_not_buff_but_target_can_receive_buff(self):
        for location in ("deep_space", "isle_of_silence"):
            state = Observation(4, 1, (0, 0, 0), (self.kazar,), staged=(self.iceman,),
                                locations=(location, None, None), deck="kazar")
            self.assertEqual(action_projections(state)[1][self.kazar].projected_margins, (6, 0, 2))
            state = replace(state, locations=(None, None, location))
            self.assertEqual(action_projections(state)[1][self.kazar].projected_margins, (6, 0, 3))

    def test_dark_dimension_waits_for_the_end_but_reserves_space_immediately(self):
        board = ((), (), (RevealedCard(0, "bishop", 2),))
        state = Observation(5, 2, (0, 0, 2), (self.blue, self.girl, self.blade), deck="kazar",
                            locations=("dark_dimension", None, None), occupied_by_lane=(3, 0, 1),
                            deferred=(self.kazar,), my_cards=board, hand_size=3)
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, state.margins)
        self.assertEqual(choices[self.blue].zoo.blue_marvel_by_lane, (0, 0, 1))
        self.assertEqual(choices[self.girl].projected_margins, state.margins)
        self.assertEqual(choices[self.blade].zoo.hand_max, 2)
        visible = replace(self.girl, lane=1)
        staged = replace(state, staged=(self.girl,), plays=(visible,), occupied_by_lane=(4, 0, 1))
        end, choices = action_projections(staged)
        self.assertEqual(end.projected_margins, state.margins)
        self.assertEqual(choices[visible].zoo.squirrels_by_lane, (0, 0, 1))

    def test_kazar_final_turn_resolves_hidden_plays_once_after_the_current_turn(self):
        # Confirmed placements from 174824, without assuming any new enemy plays.
        hidden = (replace(self.iceman, lane=0), Play(2, 0, 2, 3, "angela"), self.girl, self.kazar)
        board = ((), (), (RevealedCard(0, "ant_man", 2), RevealedCard(1, "blue_marvel", 4)))
        strong = Play(2, 2, 3, 4, "strong_guy")
        chavez = Play(0, 2, 1, 2, "america_chavez")
        state = Observation(2, 1, (0, -17, -3), (), deck="kazar", hand_size=1, my_cards=board,
                            locations=("dark_dimension", None, None), occupied_by_lane=(4, 0, 4),
                            deferred=hidden, staged=(strong, chavez))
        end, _ = action_projections(state)
        self.assertEqual(end.zoo.deferred_power_by_lane, (13, 0, 0))
        self.assertEqual(end.zoo.squirrels_by_lane, (0, 1, 0))
        self.assertEqual(end.zoo.angela_by_lane, (2, 0, 0))
        self.assertEqual(end.zoo.ant_man_by_lane, (0, 0, 4))
        self.assertEqual(end.zoo.strong_guy_by_lane, (0, 0, 6))
        self.assertEqual(end.projected_margins, (21, -14, 17))
        bishop = Play(1, 2, 3, 2, "bishop")
        alternative = replace(state, staged=(bishop, strong))
        self.assertEqual(action_projections(alternative)[0].zoo.bishop_by_lane, (0, 0, 5))

    def test_squirrels_gain_both_buffs_fill_ant_man_but_are_not_plays(self):
        board = ((RevealedCard(0, "ka_zar", 7),),
                 (RevealedCard(0, "ant_man", 3), RevealedCard(1, "angela", 4)),
                 (RevealedCard(0, "bishop", 5), RevealedCard(1, "blue_marvel", 4)))
        state = Observation(1, 1, (0, 0, 0), (self.girl,), deck="kazar", my_cards=board,
                            occupied_by_lane=(1, 3, 2))
        end, choices = action_projections(state)
        self.assertEqual(end.projected_margins, (0, 0, 0))
        result = choices[self.girl]
        self.assertEqual(result.zoo.squirrels_by_lane, (0, 1, 1))
        self.assertEqual(result.zoo.ant_man_by_lane, (0, 4, 0))
        self.assertEqual(result.zoo.angela_by_lane, (0, 0, 0))
        self.assertEqual(result.zoo.bishop_by_lane, (0, 0, 1))
        self.assertEqual(result.projected_margins, (4, 7, 4))
        full = replace(state, occupied_by_lane=(1, 4, 2))
        self.assertEqual(action_projections(full)[1][self.girl].projected_margins, (4, 0, 4))

    def test_tokens_respect_reserved_slots_repeat_reveals_and_lab(self):
        state = Observation(1, 2, (0, 0, 0), (self.girl,), deck="kazar", turn_number=5,
                            locations=("kamar_taj", "miniaturized_lab", "sanctum_sanctorum"),
                            occupied_by_lane=(0, 0, 1))
        def tokens(obs):
            return action_projections(obs)[1][self.girl].zoo.squirrels_by_lane
        self.assertEqual(tokens(state), (0, 0, 2))
        self.assertEqual(tokens(replace(state, turn_number=6)), (0, 2, 2))
        self.assertEqual(tokens(replace(state, staged=(self.iceman,), occupied_by_lane=(0, 0, 4))), (0, 0, 0))
        self.assertEqual(tokens(replace(state, enemy_cards=((RevealedCard(0, "cosmo", 3),), (), ()))), (0, 0, 0))
        self.assertEqual(tokens(replace(state, locations=("knowhere", None, None))), (0, 0, 0))

    def test_bishop_and_angela_only_receive_subsequent_plays(self):
        bishop, angela = Play(0, 0, 3, 2, "bishop"), Play(0, 2, 2, 3, "angela")
        state = Observation(0, 1, (0, 0, 0), (), deck="kazar", staged=(bishop, angela, self.iceman))
        self.assertEqual(action_projections(state)[0].projected_margins, (4, 0, 6))
        reverse = replace(state, staged=tuple(reversed(state.staged)))
        self.assertEqual(action_projections(reverse)[0].projected_margins, (2, 0, 5))
        silent = replace(state, locations=("deep_space", None, "isle_of_silence"))
        self.assertEqual(action_projections(silent)[0].projected_margins, (2, 0, 6))

    def test_blade_discards_after_staging_and_strong_guy_only_gains_once(self):
        cards = ((RevealedCard(0, "strong_guy", 4),), (), ())
        hand = (HeldCard("blue_marvel", 5), HeldCard("ka_zar", 4), HeldCard("iceman", 1))
        state = Observation(1, 1, (0, 0, 0), (self.iceman,), deck="kazar", my_cards=cards,
                            staged=(self.blade,), hand_size=3, hand_cards=hand)
        end, choices = action_projections(state)
        self.assertEqual(end.zoo.discard_candidates, ("iceman",))
        self.assertEqual(end.zoo.strong_guy_by_lane, (0, 0, 0))
        self.assertEqual(choices[self.iceman].zoo.discard_candidates, ("ka_zar",))
        self.assertEqual(choices[self.iceman].zoo.strong_guy_by_lane, (6, 0, 0))
        active = replace(state, staged=(), hand_size=1, hand_cards=hand[-1:], plays=(replace(self.iceman, slot=0),))
        self.assertEqual(action_projections(active)[1][active.plays[0]].zoo.strong_guy_by_lane, (0, 0, 0))

    def test_sword_master_targets_odd_costs_without_guessing_unclear_outcomes(self):
        cards = ((), (RevealedCard(0, "strong_guy", 4),), ())
        hand = (HeldCard("blue_marvel", 5), HeldCard("ka_zar", 4))
        state = Observation(0, 1, (0, 0, 0), (), deck="kazar", staged=(self.sword,), my_cards=cards,
                            hand_size=2, hand_cards=hand)
        end = action_projections(state)[0].zoo
        self.assertEqual(end.discard_candidates, ("blue_marvel",))
        self.assertEqual(end.strong_guy_by_lane, (0, 6, 0))
        hidden = replace(state, hand_cards=(HeldCard(None, None), hand[-1]))
        result = action_projections(hidden)[0].zoo
        self.assertEqual((result.hand_min, result.hand_max), (1, 2))
        self.assertEqual(result.strong_guy_by_lane, (0, 0, 0))
        blocked = replace(state, locations=("knowhere", None, None))
        self.assertEqual(action_projections(blocked)[0].zoo.discard_candidates, ())
        both = replace(state, hand_cards=(hand[0], HeldCard("bishop", 3)))
        self.assertEqual(action_projections(both)[0].zoo.discard_candidates, ("bishop", "blue_marvel"))

    def test_turn_plan_preserves_key_cards_early_and_respects_slot_shifts(self):
        policy = Policy.fresh()
        state = Observation(1, 6, (0, 0, 0), (self.blade,), deck="kazar", hand_size=2,
                            hand_cards=(HeldCard("blade", 1), HeldCard("ka_zar", 4)))
        self.assertIsNone(policy.rank(state)[0][0])
        bishop = Play(1, 1, 3, 2, "bishop")
        hand = (HeldCard("blade", 1), HeldCard("bishop", 3))
        final = replace(state, energy=4, remaining_turns=1, plays=(self.blade, bishop), hand_cards=hand)
        ranked, plan = policy.rank_with_plan(final)
        self.assertEqual(ranked[0][0], bishop)
        self.assertEqual([m["slot"] for m in plan["moves"]], [2, 1])
        self.assertEqual(plan["discard_candidates"], ())
        self.assertEqual(plan["projected_margins"], (3, 3, 0))
        tight = replace(final, occupied_by_lane=(3, 0, 0), plays=(self.blade, replace(bishop, lane=0)))
        self.assertLessEqual(len(policy.rank_with_plan(tight)[1]["moves"]), 1)
        self.assertIsNone(policy.rank_with_plan(replace(state, deck="dino-tempo"))[1])
