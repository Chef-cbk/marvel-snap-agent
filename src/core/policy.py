from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from src.core.effects import CARDS, LOCATIONS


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

    @property
    def actions(self) -> tuple[Action, ...]:
        return (*self.plays, END_TURN)


FEATURE_VERSION = 1
FEATURE_COUNT = 16
ORDER_FEATURE_VERSION = 3
PREVIOUS_ORDER_FEATURE_VERSION = 2
STAGED_FEATURE_LIMIT = 7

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
}


def action_features(state: Observation, version: int = FEATURE_VERSION) -> np.ndarray:
    margins = np.asarray(state.margins, dtype=float)
    progress = 1 / max(1, state.remaining_turns)
    rows = []
    for action in state.actions:
        projected = margins.copy()
        cost = 0
        power = 0
        target = 0
        known = 1
        if action is not None:
            cost = action.cost if action.cost is not None else min(state.energy, 2)
            power = action.power if action.power is not None else max(1, cost + 1)
            known = int(action.power is not None and action.cost is not None)
            target = margins[action.lane]
            projected[action.lane] += power
        worst, middle, best = np.tanh(np.sort(projected) / 10)
        improvement = np.tanh((target + power) / 5) - np.tanh(target / 5)
        rows.append([
            1, progress, min(state.energy, 10) / 10, worst, middle, best,
            middle * progress, int(action is None),
            min(state.energy, 10) / 10 if action is None else 0,
            min(cost, 10) / 10, np.tanh(power / 8), improvement,
            improvement * progress, np.tanh(target / 10),
            int(action is None and bool(state.plays)), known,
        ])
    base = np.asarray(rows)
    if version == ORDER_FEATURE_VERSION:
        return np.column_stack((base, order_features(state)))
    return base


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
            min(7, state.hand_size) / 7,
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

    def rank(self, state: Observation) -> list[tuple[Action, float]]:
        values = action_features(state, self.feature_version) @ self.weights
        return sorted(zip(state.actions, map(float, values)), key=lambda item: item[1], reverse=True)
