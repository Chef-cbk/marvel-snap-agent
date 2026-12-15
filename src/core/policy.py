from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.core.effects import CARDS, LOCATIONS, LocationBonus
from src.core.kazar import ZooProjection, plan_turn, zoo_projection
from src.core.state import HeldCard, RevealedCard


@dataclass(frozen=True)
class Play:
    slot: int
    lane: int
    cost: int | None
    power: int | None
    card_id: str | None = None


END_TURN = None
Action = Play | None


@dataclass(frozen=True)
class Observation:
    energy: int
    remaining_turns: int
    margins: tuple[int, int, int]
    plays: tuple[Play, ...]
    staged: tuple[Play, ...] = ()
    locations: tuple[str | None, str | None, str | None] = (None, None, None)
    hand_size: int = 0
    revealed_allies: int = 0
    enemy_cards: tuple[tuple[RevealedCard, ...], ...] = ((), (), ())
    my_cards: tuple[tuple[RevealedCard, ...], ...] = ((), (), ())
    location_bonuses: tuple[LocationBonus, ...] = ()
    occupied_by_lane: tuple[int, int, int] | None = None
    deck: str | None = None
    hand_cards: tuple[HeldCard, ...] = ()
    turn_number: int | None = None
    # Confirmed placements from earlier turns that have not revealed yet.
    deferred: tuple[Play, ...] = ()

    def waits_for_end(self, lane: int) -> bool:
        return self.deck == "kazar" and self.remaining_turns > 1 and self.locations[lane] == "dark_dimension"

    @property
    def actions(self) -> tuple[Action, ...]:
        return (*self.plays, END_TURN)

    def reveal_count(self, lane: int, earlier: tuple[Play, ...]) -> int:
        return 0 if _reveal_blocked(self, lane, earlier) else _reveal_repeats(self, lane, earlier)

    def ongoing_enabled(self, lane: int) -> bool:
        return _location_kind(self, lane) not in ("suppress_ongoing", "disable_card_text")

    def capacity(self, lane: int) -> int:
        location = LOCATIONS.get(self.locations[lane])
        return location.effect.limit if location and location.effect.kind == "limit_board_slots" else 4

    def revealed_count(self, lane: int) -> int:
        count = len(self.my_cards[lane])
        if self.occupied_by_lane is not None:
            count = max(count, self.occupied_by_lane[lane] - sum(p.lane == lane for p in self.staged))
        return count


FEATURE_VERSION = 1
FEATURE_COUNT = 16
ORDER_FEATURE_VERSION = 3
PREVIOUS_ORDER_FEATURE_VERSION = 2
OPPONENT_FEATURE_VERSION = 4
STAGED_FEATURE_LIMIT = 7
HAND_LIMIT = 7

# These columns carry existing weights. Keep their order independent of the catalog.
CARD_KINDS = (
    "afflict_enemy_lane", "buff_deck", "buff_deck_top", "buff_revealed_allies",
    "copy_opponent_hand", "copy_own_hand", "destroy_high_power_enemy", "draw_from_opponent",
    "generate_hand", "power_per_hand_card", "power_per_unused_energy", "preview_locations",
    "replace_location", "tax_opponent_hand",
)
LOCATION_KINDS = (
    "add_tokens", "banish_enemy_deck_top", "buff_created_cards", "buff_front_row", "buff_hands",
    "buff_highest_power", "buff_location_cards", "buff_no_ability", "copy_last_draw", "copy_to_other_lane",
    "deny_expensive", "deny_placement", "discount_hand_cards", "grant_energy", "limit_board_slots",
    "lock_after_turn", "lock_on_turn", "merge_allies", "repeat_on_reveal", "suppress_on_reveal",
)
ADDED_LOCATION_KINDS = ("copy_play_to_hand", "drain_location_power", "destroy_lower_cost_allies")
PREVIOUS_ORDER_FEATURE_COUNT = (
    FEATURE_COUNT + len(CARD_KINDS) + len(LOCATION_KINDS)
    + STAGED_FEATURE_LIMIT * (len(CARD_KINDS) + 3) + 14
)
FEATURE_COUNTS = {
    FEATURE_VERSION: FEATURE_COUNT,
    ORDER_FEATURE_VERSION: PREVIOUS_ORDER_FEATURE_COUNT + len(ADDED_LOCATION_KINDS),
    OPPONENT_FEATURE_VERSION: FEATURE_COUNT + 1,
}


@dataclass(frozen=True)
class DinosaurProjection:
    hand_size_after: int
    revealed_power_change: tuple[int, int, int]
    staged_power: tuple[int, int, int]
    played_power: int | None


def _location_kind(state: Observation, lane: int) -> str | None:
    location = LOCATIONS.get(state.locations[lane])
    return location.effect.kind if location else None


def _ongoing_kind(state: Observation, lane: int, card_id: str | None) -> str | None:
    card = CARDS.get(card_id)
    if card and card.effect.timing == "ongoing" and state.ongoing_enabled(lane):
        return card.effect.kind
    return None


def _reveal_blocked(state: Observation, lane: int, earlier: tuple[Play, ...]) -> bool:
    if _location_kind(state, lane) in ("suppress_on_reveal", "disable_card_text"):
        return True
    prior = (*state.my_cards[lane], *state.enemy_cards[lane], *(p for p in earlier if p.lane == lane))
    return any(_ongoing_kind(state, lane, p.card_id) == "suppress_on_reveal" for p in prior)


def _reveal_repeats(state: Observation, lane: int, earlier: tuple[Play, ...]) -> int:
    """Count triggers for an unblocked reveal at the time it resolves."""
    location = LOCATIONS.get(state.locations[lane])
    if (location and location.effect.kind == "repeat_on_reveal"
            and not any(p.lane == lane and p.card_id == "scarlet_witch" for p in earlier)):
        return location.effect.amount
    return 1


def _continuous_drain(state: Observation, lane: int) -> int:
    location = LOCATIONS.get(state.locations[lane])
    if location and location.effect.kind == "drain_location_power" and location.effect.timing == "continuous":
        return location.effect.amount
    return 0


def _placement_change(state: Observation, play: Play, queue: tuple[Play, ...]) -> int:
    """Only new cards need the location adjustment. Revealed badges already include it."""
    amount = _continuous_drain(state, play.lane)
    if not amount or play.power is None or _ongoing_kind(state, play.lane, play.card_id) == "protect_self":
        return 0
    # A replacement removes the continuous effect even for cards placed before it.
    for index, placed in enumerate(queue):
        card = CARDS.get(placed.card_id)
        if (placed.lane == play.lane and card and card.effect.kind == "replace_location"
                and not _reveal_blocked(state, placed.lane, queue[:index])):
            return 0
    return amount


def _hand_after_reveals(state: Observation, action: Action) -> int:
    # Placements leave the hand before any reveals. Only count known additions this turn.
    size = state.hand_size - int(action is not None)
    queue = state.staged if action is None else (*state.staged, action)
    replaced = set()
    for index, play in enumerate(queue):
        lane = play.lane
        if lane in replaced:
            continue
        location = LOCATIONS.get(state.locations[lane])
        kind = location.effect.kind if location else None
        card = CARDS.get(play.card_id)
        if card and card.effect.kind in ("generate_hand", "copy_own_hand", "replace_location"):
            if not _reveal_blocked(state, lane, queue[:index]):
                if card.effect.kind == "replace_location":
                    replaced.add(lane)
                    continue
                repeats = location.effect.amount if kind == "repeat_on_reveal" else 1
                for _ in range(repeats):
                    size += size if card.effect.kind == "copy_own_hand" else card.effect.limit
        if kind == "copy_play_to_hand":
            size += location.effect.limit
        size = min(HAND_LIMIT, size)
    return size


def devil_dinosaur_projections(state: Observation) -> dict[Action, DinosaurProjection]:
    """Estimate this turn relative to the hand size already priced into each badge."""
    start = state.hand_size + len(state.staged)
    if not 0 < start <= HAND_LIMIT or (state.hand_size == 0 and state.plays):
        return {}
    dino = "devil_dinosaur"
    amount = CARDS[dino].effect.amount
    counts = tuple(
        sum(c.card_id == dino for c in cards) if _ongoing_kind(state, lane, dino) else 0
        for lane, cards in enumerate(state.my_cards)
    )
    pending = [
        (p, start - i - 1) for i, p in enumerate(state.staged) if p.card_id == dino and p.power is not None
    ]

    def power(play: Play, after_placement: int, final: int, queue: tuple[Play, ...]) -> int:
        # Gold hand badges exclude the card itself and may include unrelated buffs.
        assert play.power is not None
        counted = final if _ongoing_kind(state, play.lane, dino) else 0
        return play.power + amount * (counted - after_placement) + _placement_change(state, play, queue)

    results = {}
    for action in state.actions:
        playing = action is not None and action.card_id == dino and action.power is not None
        if not (playing or pending or any(counts)):
            continue
        final = _hand_after_reveals(state, action)
        queue = state.staged if action is None else (*state.staged, action)
        # Revealed badges and lane scores stay at the start-of-turn values during staging.
        changes = tuple(n * amount * (final - start) for n in counts)
        staged = [0, 0, 0]
        for play, after_placement in pending:
            staged[play.lane] += power(play, after_placement, final, queue)
        played = power(action, state.hand_size - 1, final, queue) if playing else None
        results[action] = DinosaurProjection(final, changes, tuple(staged), played)
    return results


@dataclass(frozen=True)
class SunspotProjection:
    unspent_energy: int | None
    bonus_by_lane: tuple[int, int, int]
    played_bonus: int


def sunspot_projections(state: Observation) -> dict[Action, SunspotProjection]:
    """Add only this turn's gain for each active friendly Sunspot."""
    active = tuple(_location_kind(state, lane) not in ("disable_card_text", "delay_reveal") for lane in range(3))
    counts = [
        sum(card.card_id == "sunspot" for card in cards) if active[lane] else 0
        for lane, cards in enumerate(state.my_cards)
    ]
    for play in state.staged:
        if play.card_id == "sunspot" and active[play.lane]:
            counts[play.lane] += 1

    present = any(counts)
    results = {}
    for action in state.actions:
        playing = action is not None and action.card_id == "sunspot" and active[action.lane]
        if not present and not playing:
            continue
        # The energy badge already reflects staged plays. An unknown cost
        # cannot guarantee any remaining energy, even for other lanes.
        cost = action.cost if action else 0
        left = state.energy - cost if cost is not None and 0 <= cost <= state.energy else None
        gain = (left or 0) * CARDS["sunspot"].effect.amount
        bonuses = [n * gain for n in counts]
        if playing:
            bonuses[action.lane] += gain
        results[action] = SunspotProjection(left, tuple(bonuses), gain if playing else 0)
    return results


@dataclass(frozen=True)
class IronheartReveal:
    order: int
    lane: int
    eligible_by_lane: tuple[int, int, int]
    triggers: int
    random_targets: bool
    unlocated_allies: int


@dataclass(frozen=True)
class IronheartOutcome:
    bonus_by_lane: tuple[int, int, int]
    ways: int
    projected_margins: tuple[float, float, float]


@dataclass(frozen=True)
class IronheartProjection:
    reveals: tuple[IronheartReveal, ...]
    outcomes: tuple[IronheartOutcome, ...]

    @property
    def guaranteed_bonus_by_lane(self) -> tuple[int, int, int]:
        return tuple(min(o.bonus_by_lane[i] for o in self.outcomes) for i in range(3))

    @property
    def expected_bonus_by_lane(self) -> tuple[float, float, float]:
        total = sum(o.ways for o in self.outcomes)
        return tuple(sum(o.ways * o.bonus_by_lane[i] for o in self.outcomes) / total for i in range(3))


def _ironheart_reveals(state: Observation, queue: tuple[Play, ...]) -> tuple[IronheartReveal, ...]:
    counts = [state.revealed_count(lane) for lane in range(3)]
    unlocated = 0
    if state.occupied_by_lane is None:
        # An aggregate count alone cannot tell us which lane receives a buff.
        unlocated = max(0, state.revealed_allies - sum(counts))
    reveals = []
    for index, play in enumerate(queue):
        lane = play.lane
        if play.card_id == "ironheart":
            earlier = queue[:index]
            triggers = state.reveal_count(lane, earlier)
            random = triggers > 0 and sum(counts) + unlocated > CARDS["ironheart"].effect.limit
            reveals.append(IronheartReveal(index + 1, lane, tuple(counts), triggers, random, unlocated))
        counts[lane] += 1
    return tuple(reveals)


def _ironheart_rolls(reveals: tuple[IronheartReveal, ...]) -> Counter[tuple[int, int, int]]:
    """Count equally likely target sets, merging those with identical lane gains."""
    effect = CARDS["ironheart"].effect
    distribution = Counter({(0, 0, 0): 1})
    for reveal in reveals:
        if not reveal.triggers:
            continue
        targets = [i for i, count in enumerate(reveal.eligible_by_lane) for _ in range(count)]
        targets.extend([-1] * reveal.unlocated_allies)
        # Distinct cards per reveal. A repeat may hit the same card again.
        rolls = Counter(tuple(group.count(i) * effect.amount for i in range(3))
                        for group in combinations(targets, min(len(targets), effect.limit)))
        for _ in range(reveal.triggers):
            combined = Counter()
            for prior, ways in distribution.items():
                for gain, n in rolls.items():
                    combined[tuple(a + b for a, b in zip(prior, gain))] += ways * n
            distribution = combined
    return distribution


@dataclass(frozen=True)
class ActionProjection:
    projected_margins: tuple[float, float, float]
    margin_change_per_other_lane: float | None = None
    destroyed_enemy_power: int = 0
    reduced_enemy_power: int = 0
    dinosaur: DinosaurProjection | None = None
    played_power: int | None = None
    location_power_change: int = 0
    staged_location_changes: tuple[int, int, int] = (0, 0, 0)
    sunspot: SunspotProjection | None = None
    ironheart: IronheartProjection | None = None
    zoo: ZooProjection | None = None
    staged_reductions_by_lane: tuple[int, int, int] = (0, 0, 0)
    staged_destroyed_power_by_lane: tuple[int, int, int] = (0, 0, 0)


def _known_baxter_play(play: Play) -> bool:
    card = CARDS.get(play.card_id)
    return play.power is not None and not (card and card.effect.kind == "replace_location")


def _confirmed_baxter(state: Observation) -> LocationBonus | None:
    # Two sources could change each other's leader. Don't infer a chain of bonuses.
    if len(state.location_bonuses) != 1:
        return None
    bonus = state.location_bonuses[0]
    lane = bonus.source_lane
    if (bonus.location_id != "baxter_building" or state.locations[lane] != bonus.location_id
            or bonus.leader is None or bonus.power_per_lane is None
            or any(p.lane == lane and not _known_baxter_play(p) for p in state.staged)):
        return None
    return bonus


def _enemy_losses(state: Observation, play: Play) -> tuple[int, int]:
    targets = high_power_targets(state, play, require_unique=True)
    destroyed = targets[0].power if targets and targets[0].power is not None else 0
    return destroyed, enemy_power_reduction(state, play)


def _signed_bonus(bonus: LocationBonus, margin: float) -> int:
    amount = LOCATIONS[bonus.location_id].effect.amount
    return amount if margin > 0 else -amount if margin < 0 else 0


def _baxter_value(bonus: LocationBonus, projection: ActionProjection) -> float:
    lane = bonus.source_lane
    if not projection.ironheart:
        return _signed_bonus(bonus, projection.projected_margins[lane])
    outcomes = projection.ironheart.outcomes
    return (sum(o.ways * _signed_bonus(bonus, o.projected_margins[lane]) for o in outcomes)
            / sum(o.ways for o in outcomes))


def action_projections(state: Observation) -> tuple[ActionProjection, dict[Play, ActionProjection]]:
    """Apply this turn's effects and resolve Baxter separately for each possible result."""
    bonus = _confirmed_baxter(state)
    dinos = devil_dinosaur_projections(state)
    sunspots = sunspot_projections(state)
    ironhearts = {p for p in state.plays if p.card_id == "ironheart"}
    if any(p.card_id == "ironheart" for p in state.staged):
        ironhearts = set(state.actions)
    enemy_effects = ("spider_woman", "shang_chi")
    losses = {p: _enemy_losses(state, p) for p in state.plays if p.card_id in enemy_effects}
    pending_loss = any(p.card_id in enemy_effects for p in state.staged)
    drain_lanes = {lane for lane in range(3) if _continuous_drain(state, lane)}
    zoo = state.deck == "kazar"
    include_queue = bool(zoo or dinos or sunspots or ironhearts or losses or pending_loss)
    if not (bonus or drain_lanes or include_queue):
        return ActionProjection(state.margins), {}

    source = bonus.source_lane if bonus else None
    base = list(state.margins)
    staged_reductions = [0, 0, 0]
    staged_destroyed = [0, 0, 0]
    for index, play in enumerate(state.staged):
        if state.waits_for_end(play.lane):
            continue
        if play.card_id in enemy_effects:
            # Later reveals cannot block or change the targets of an earlier play.
            prior = replace(state, staged=state.staged[:index])
            destroyed, reduced = _enemy_losses(prior, play)
            staged_destroyed[play.lane] += destroyed
            staged_reductions[play.lane] += reduced
            base[play.lane] += destroyed + reduced
        if play.power is None or (play.card_id == "devil_dinosaur" and END_TURN in dinos):
            continue  # Each choice uses its own final hand for pending Dinosaurs.
        if include_queue or play.lane == source or play.lane in drain_lanes:
            base[play.lane] += play.power

    # Compare the same card's other clear targets on the same scale as Baxter.
    baxter_plays = {p for p in state.plays if p.lane == source and _known_baxter_play(p)}
    hit_slots = {p.slot for p, (destroyed, _) in losses.items()
                 if p in baxter_plays and (destroyed or p.card_id == "spider_woman")}
    baxter_plays.update(p for p, hit in losses.items() if p.slot in hit_slots and p.power is not None and any(hit))

    def project(action: Action, baseline: ActionProjection | None = None) -> ActionProjection:
        margins = base.copy()
        dino = dinos.get(action)
        queue = state.staged if action is None else (*state.staged, action)
        staged_changes = [0, 0, 0]
        for play in state.staged:
            delta = _placement_change(state, play, queue)
            staged_changes[play.lane] += delta
            if not (dino and play.card_id == "devil_dinosaur"):
                margins[play.lane] += delta
        if dino:
            for lane in range(3):
                margins[lane] += dino.revealed_power_change[lane] + dino.staged_power[lane]
        destroyed, reduced = losses.get(action, (0, 0))
        adjustment = _placement_change(state, action, queue) if action else 0
        power = None
        # A missing badge still changes hand size. Keep the model's cost-based
        # estimate out of the totals both before and after staging that play.
        if action is not None and not state.waits_for_end(action.lane):
            if action.power is not None:
                power = dino.played_power if dino and dino.played_power is not None else action.power + adjustment
                margins[action.lane] += power
            # A flat reduction only needs the enemy count, even when our badge is unreadable.
            # A confirmed removal likewise uses the target's own Power.
            margins[action.lane] += destroyed + reduced
        sunspot = sunspots.get(action)
        if sunspot:
            for lane, gain in enumerate(sunspot.bonus_by_lane):
                margins[lane] += gain
            if power is not None:
                power += sunspot.played_bonus

        buffs = zoo_projection(state, queue, action) if zoo else None
        if buffs:
            for lane, gain in enumerate(buffs.bonus_by_lane):
                margins[lane] += gain
            if power is not None:
                power += buffs.played_bonus

        original = _signed_bonus(bonus, state.margins[source]) if bonus else 0
        before = _baxter_value(bonus, baseline) if bonus and baseline else original
        certain = action is None or action.lane != source or action in baxter_plays

        def resolve(gain: tuple[int, int, int]) -> tuple[float, float, float]:
            row = [a + b for a, b in zip(margins, gain)]
            if bonus:
                # Displayed totals include the original bonus. An estimated badge or
                # replacement at Baxter cannot establish a new leader.
                after = _signed_bonus(bonus, row[source]) if certain else before
                if not certain and baseline.ironheart and action.card_id != "ironheart":
                    prior = next(o for o in baseline.ironheart.outcomes if o.bonus_by_lane == gain)
                    after = _signed_bonus(bonus, prior.projected_margins[source])
                for lane in bonus.target_lanes:
                    row[lane] += after - original
            return tuple(row)

        ironheart = None
        if action in ironhearts:
            reveals = _ironheart_reveals(state, queue)
            rolls = _ironheart_rolls(reveals)
            outcomes = tuple(IronheartOutcome(gain, ways, resolve(gain)) for gain, ways in rolls.items())
            ironheart = IronheartProjection(reveals, outcomes)
            total = sum(rolls.values())
            final = tuple(sum(o.ways * o.projected_margins[i] for o in outcomes) / total for i in range(3))
        else:
            final = resolve((0, 0, 0))
        result = ActionProjection(
            final, None, destroyed, reduced, dino, played_power=power, ironheart=ironheart, zoo=buffs,
            location_power_change=adjustment, staged_location_changes=tuple(staged_changes), sunspot=sunspot,
            staged_reductions_by_lane=tuple(staged_reductions),
            staged_destroyed_power_by_lane=tuple(staged_destroyed),
        )
        if bonus and baseline and certain:
            change = _baxter_value(bonus, result) - before
            if action in baxter_plays or change or final[source] != baseline.projected_margins[source]:
                return replace(result, margin_change_per_other_lane=change)
        return result

    baseline = project(None)
    # Even an unreadable Scarlet Witch can remove the penalty on a pending play.
    affected = {p for p in state.plays if p.lane in drain_lanes
                and (p.power is not None or baseline.staged_location_changes[p.lane])}
    return baseline, {
        p: project(p, baseline) for p in state.plays
        if (zoo or pending_loss or p in losses or p in baxter_plays or p in dinos
            or p in sunspots or p in ironhearts or p in affected)
    }


def baxter_projections(state: Observation) -> tuple[tuple[float, float, float], dict[Play, ActionProjection]]:
    baseline, choices = action_projections(state)
    return baseline.projected_margins, {
        p: result for p, result in choices.items() if result.margin_change_per_other_lane is not None
    }


def _margin_features(margins: np.ndarray, ironheart: IronheartProjection | None):
    # Sort and score each possible board first. Averages can hide a lane flip.
    if ironheart is None or len(ironheart.outcomes) == 1:
        return np.tanh(np.sort(margins) / 10), np.tanh(margins / 5), np.tanh(margins / 10)
    boards = np.asarray([o.projected_margins for o in ironheart.outcomes], dtype=float)
    weights = np.asarray([o.ways for o in ironheart.outcomes], dtype=float)
    weights /= weights.sum()
    return (weights @ np.tanh(np.sort(boards, axis=1) / 10),
            weights @ np.tanh(boards / 5), weights @ np.tanh(boards / 10))


def action_features(state: Observation, version: int = FEATURE_VERSION) -> np.ndarray:
    baseline, projections = action_projections(state)
    margins = np.asarray(baseline.projected_margins, dtype=float)
    end_scores, end_values, end_targets = _margin_features(margins, baseline.ironheart)
    progress = 1 / max(1, state.remaining_turns)
    rows = []
    for action in state.actions:
        worst, middle, best = end_scores
        cost = 0
        power = 0
        target = 0
        improvement = 0
        known = 1
        if action is not None:
            cost = action.cost if action.cost is not None else min(state.energy, 2)
            power = action.power if action.power is not None else max(1, cost + 1)
            known = int(action.power is not None and action.cost is not None)
            target = end_targets[action.lane]
            projection = projections.get(action)
            if projection:
                projected = np.asarray(projection.projected_margins, dtype=float)
                if projection.played_power is not None:
                    power = projection.played_power
            else:
                projected = margins.copy()
                projected[action.lane] += power
            scores, values, _ = _margin_features(projected, projection.ironheart if projection else None)
            worst, middle, best = scores
            improvement = values[action.lane] - end_values[action.lane]
        rows.append([
            1, progress, min(state.energy, 10) / 10, worst, middle, best,
            middle * progress, int(action is None),
            min(state.energy, 10) / 10 if action is None else 0,
            min(cost, 10) / 10, np.tanh(power / 8), improvement,
            improvement * progress, target,
            int(action is None and bool(state.plays)), known,
        ])
    base = np.asarray(rows)
    if version == ORDER_FEATURE_VERSION:
        return np.column_stack((base, order_features(state)))
    if version == OPPONENT_FEATURE_VERSION:
        # The learned target bonus is a fallback when removal isn't already in the margins.
        target_flags = [
            not (action in projections and projections[action].destroyed_enemy_power)
            and has_high_power_target(state, action)
            for action in state.actions
        ]
        return np.column_stack((base, target_flags))
    return base


def _reduction_per_card(state: Observation, play: Play, earlier: tuple[Play, ...]) -> int:
    card = CARDS.get(play.card_id)
    if not card or card.effect.kind != "afflict_enemy_lane":
        return 0
    return -card.effect.amount * _reveal_repeats(state, play.lane, earlier)


def _vulnerable_enemies(state: Observation, lane: int, *, destruction: bool) -> tuple[RevealedCard, ...]:
    """Resolve earlier reveals in this lane without modifying the observed cards."""
    location_kind = _location_kind(state, lane)
    if location_kind in ("suppress_on_reveal", "disable_card_text"):
        return ()

    enemies = state.enemy_cards[lane]
    # A blocker applies to the whole lane even if its own Power is unreadable.
    ongoing = {_ongoing_kind(state, lane, card.card_id) for card in (*enemies, *state.my_cards[lane])}
    if "suppress_on_reveal" in ongoing:
        return ()
    protected = location_kind == "prevent_destruction" or "prevent_destruction" in ongoing
    vulnerable = tuple(enemy for enemy in enemies if _ongoing_kind(state, lane, enemy.card_id) != "protect_self")
    unresolved_removals = 0
    for index, play in enumerate(state.staged):
        if play.lane != lane:
            continue
        kind = _ongoing_kind(state, lane, play.card_id)
        if kind == "suppress_on_reveal":
            return ()
        if kind == "prevent_destruction":
            protected = True
        reduction = _reduction_per_card(state, play, state.staged[:index])
        if reduction:
            vulnerable = tuple(
                replace(enemy, power=enemy.power - reduction) if enemy.power is not None else enemy
                for enemy in vulnerable
            )
        card = CARDS.get(play.card_id)
        if card and card.effect.kind == "destroy_high_power_enemy" and not protected:
            targets = [enemy for enemy in vulnerable if enemy.power is not None and enemy.power >= card.effect.limit]
            # A flat reduction needs only the surviving count. Never guess which
            # Power was removed when evaluating another destruction effect.
            hits = min(len(targets), _reveal_repeats(state, lane, state.staged[:index]))
            if destruction and hits < len(targets):
                unresolved_removals += hits
            elif hits:
                removed = {enemy.slot_index for enemy in targets[:hits]}
                vulnerable = tuple(enemy for enemy in vulnerable if enemy.slot_index not in removed)
    if unresolved_removals:
        # Spider-Woman may have lowered all but one possible target below 10.
        # The earlier Shang-Chi could already have taken that remaining card.
        threshold = CARDS["shang_chi"].effect.limit
        if sum(c.power is not None and c.power >= threshold for c in vulnerable) <= unresolved_removals:
            return ()
    return () if destruction and protected else vulnerable


def enemy_power_reduction(state: Observation, play: Play) -> int:
    """Power lost by visible enemies. Unreadable Power still counts for a flat reduction."""
    amount = _reduction_per_card(state, play, state.staged)
    if not amount:
        return 0
    return amount * len(_vulnerable_enemies(state, play.lane, destruction=False))


def high_power_targets(
    state: Observation, action: Action, *, require_unique: bool = False,
) -> tuple[RevealedCard, ...]:
    """Visible enemies the play can destroy, assuming the current location stays in effect."""
    if action is None:
        return ()
    card = CARDS.get(action.card_id)
    if card is None or card.effect.kind != "destroy_high_power_enemy":
        return ()
    vulnerable = _vulnerable_enemies(state, action.lane, destruction=True)
    targets = tuple(enemy for enemy in vulnerable if enemy.power is not None and enemy.power >= card.effect.limit)
    # Unreadable Power on another vulnerable card could hide a second target.
    if require_unique and (len(targets) != 1 or any(enemy.power is None for enemy in vulnerable)):
        return ()
    return targets


def has_high_power_target(state: Observation, action: Action) -> bool:
    return bool(high_power_targets(state, action))


def order_features(state: Observation) -> np.ndarray:
    staged_context = []
    for play in state.staged[:STAGED_FEATURE_LIMIT]:
        placed = CARDS.get(play.card_id)
        staged_context.extend(int(placed is not None and placed.effect.kind == kind) for kind in CARD_KINDS)
        staged_context.extend(int(play.lane == lane) for lane in range(3))
    staged_context.extend(
        [0] * ((STAGED_FEATURE_LIMIT - min(len(state.staged), STAGED_FEATURE_LIMIT)) * (len(CARD_KINDS) + 3))
    )
    prior_allies = min(4, state.revealed_allies + len(state.staged)) / 4
    rows = []
    for action in state.actions:
        card = CARDS.get(action.card_id) if action is not None else None
        effect = card.effect if card else None
        location = LOCATIONS.get(state.locations[action.lane]) if action is not None else None
        location_effect = location.effect if location else None
        rows.append([
            *(int(effect is not None and effect.kind == kind) for kind in CARD_KINDS),
            *staged_context,
            *(int(location_effect is not None and location_effect.kind == kind) for kind in LOCATION_KINDS),
            effect.amount / 6 if effect else 0,
            location_effect.amount / 6 if location_effect else 0,
            effect.limit / 10 if effect else 0,
            location_effect.limit / 10 if location_effect else 0,
            min(HAND_LIMIT, state.hand_size) / HAND_LIMIT,
            len(state.staged) / 7,
            sum(placed.lane == action.lane for placed in state.staged) / 4 if action is not None else 0,
            prior_allies,
            int(effect is not None and effect.timing == "on_reveal"),
            int(effect is not None and effect.timing == "ongoing"),
            int(effect is not None and effect.kind == "buff_revealed_allies" and prior_allies > 0),
            int(action is None and bool(state.staged)),
            int(action is None and state.hand_size == 0),
            int(action is not None and effect is None),
            *(int(location_effect is not None and location_effect.kind == kind) for kind in ADDED_LOCATION_KINDS),
        ])
    return np.asarray(rows)


@dataclass
class Policy:
    weights: np.ndarray
    episodes: int = 0
    feature_version: int = FEATURE_VERSION

    @classmethod
    def fresh(cls, feature_version: int = FEATURE_VERSION) -> Policy:
        return cls(np.zeros(FEATURE_COUNTS[feature_version]), feature_version=feature_version)

    def with_opponent_features(self) -> Policy:
        if self.feature_version != FEATURE_VERSION:
            raise ValueError("Opponent drill requires the allocation policy as its base.")
        return Policy(np.pad(self.weights, (0, 1)), self.episodes, OPPONENT_FEATURE_VERSION)

    @classmethod
    def load(cls, path: Path) -> Policy:
        with np.load(path, allow_pickle=False) as saved:
            version = int(saved["version"].item())
            weights = saved["weights"]
            episodes = int(saved["episodes"].item())
        if version == PREVIOUS_ORDER_FEATURE_VERSION and weights.shape == (PREVIOUS_ORDER_FEATURE_COUNT,):
            weights = np.pad(weights, (0, len(ADDED_LOCATION_KINDS)))
            version = ORDER_FEATURE_VERSION
        if weights.shape != (FEATURE_COUNTS.get(version),):
            raise ValueError(f"Incompatible policy checkpoint: {path}")
        if not np.isfinite(weights).all() or episodes < 0:
            raise ValueError(f"Invalid policy checkpoint: {path}")
        return cls(weights, episodes, version)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as temporary:
            temp_path = Path(temporary.name)
            try:
                np.savez(temporary, version=self.feature_version, weights=self.weights, episodes=self.episodes)
                temporary.flush()
                temp_path.replace(path)
            finally:
                temp_path.unlink(missing_ok=True)

    def rank_with_plan(self, state: Observation) -> tuple[list[tuple[Action, float]], dict | None]:
        values = action_features(state, self.feature_version) @ self.weights
        ranked = sorted(zip(state.actions, map(float, values)), key=lambda item: item[1], reverse=True)
        if state.deck == "kazar":
            return plan_turn(state, ranked, action_projections)
        return ranked, None

    def rank(self, state: Observation) -> list[tuple[Action, float]]:
        return self.rank_with_plan(state)[0]
