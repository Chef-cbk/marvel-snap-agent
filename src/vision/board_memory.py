from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.core.effects import LOCATIONS
from src.core.kazar import zoo_projection
from src.core.policy import Play
from src.core.state import GamePhase, RevealedCard
from src.vision.opponent_board import BADGE_Y_OFFSETS, board_art_signature, board_badge
from src.vision.screen_reader import ScreenReader, ScreenState, board_image


Slot = tuple[int, int]  # Lane and slot, both zero-based.


@dataclass(frozen=True)
class _Track:
    card: RevealedCard
    art: np.ndarray | None
    staged: bool = False


def _art(area: np.ndarray) -> np.ndarray | None:
    # Keep just the inner 28 px square, away from the shield and nameplate.
    patch = area[24:52, 12:40]
    # A constant template gives a perfect normalized match even on an empty board.
    if patch.shape[:2] != (28, 28) or patch.std(axis=(0, 1)).max() < 10:
        return None
    return patch.copy()


def _similarity(art: np.ndarray | None, area: np.ndarray) -> float:
    if art is None or area.shape[:2] != (76, 52):
        return 0.0
    return float(cv2.matchTemplate(area, art, cv2.TM_CCOEFF_NORMED).max())


def _unique_matches(pairs: list[tuple[Slot, Slot]]) -> dict[Slot, Slot]:
    """Keep target-to-source links only when both ends are unambiguous."""
    return {
        target: source for source, target in pairs
        if sum(s == source or t == target for s, t in pairs) == 1
    }


def _associate(previous: dict[Slot, _Track], cards: dict[Slot, RevealedCard],
               areas: dict[Slot, np.ndarray]) -> dict[Slot, Slot]:
    """Keep stationary copies in place, then accept only unambiguous moves."""
    matches: dict[Slot, Slot] = {}
    for key in previous.keys() & cards.keys():
        old, new = previous[key], cards[key]
        if old.card.card_id and new.card_id and old.card.card_id != new.card_id:
            continue
        if _similarity(old.art, areas[key]) >= 0.85:
            matches[key] = key

    moves: list[tuple[Slot, Slot]] = []
    for source, track in previous.items():
        if source in matches:
            continue
        for target, card in cards.items():
            if source == target or target in matches:
                continue
            if track.card.card_id and card.card_id and track.card.card_id != card.card_id:
                continue
            if _similarity(track.art, areas[target]) >= 0.88:
                moves.append((source, target))

    matches.update(_unique_matches(moves))
    return matches


class BoardMemory:
    """Track opponent cards and confirmed friendly placements within one match."""

    def __init__(self, reader: ScreenReader) -> None:
        self.reader = reader
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[Slot, _Track] = {}
        self._next_id = 1
        self._allies: dict[Slot, _Track] = {}
        self._next_ally_id = 1
        self._counts: dict[int, int] = {}
        self._locations: dict[int, str | None] = {}
        self._staged: tuple[Play, ...] = ()
        self._deferred: tuple[Play, ...] = ()
        self._expected_squirrels = (0, 0, 0)
        self._turn: int | None = None
        self._final = False

    def _match_copies(
        self, current: dict[Slot, _Track], areas: dict[Slot, np.ndarray],
        matches: dict[Slot, Slot], added: set[Slot], copy_lanes: set[int],
    ) -> dict[Slot, Slot]:
        # A move consumes the original. A copy needs a newly revealed original
        # that survived in place and a new, independently visible destination.
        sources = [
            key for key, old in self._allies.items()
            if old.staged and key[0] in copy_lanes and matches.get(key) == key
        ]
        pairs = []
        for target in added:
            for source in sources:
                if source[0] == target[0]:
                    continue
                # Compare both ways to avoid assigning a name from a partial
                # match with an adjacent card or a shared visual effect.
                if (
                    _similarity(current[source].art, areas[target]) >= 0.90
                    and _similarity(current[target].art, areas[source]) >= 0.90
                ):
                    pairs.append((source, target))
        return _unique_matches(pairs)

    def _ally_shield(self, frame: np.ndarray, lane: int, slot: int) -> tuple[int, int]:
        height, width = frame.shape[:2]
        nx, ny = self.reader.config["lanes"][lane]["my_card_slots"][slot]
        # Board signatures are anchored on the upper-right shield. Friendly
        # slots give the card center at the normalized 631 px board width.
        return round(nx * width) + 25, round(ny * height) - 32

    def _ally_power(self, frame: np.ndarray, lane: int, slot: int) -> int | None:
        board = self.reader.opponent_board
        if board is None:
            return None
        x, y = self._ally_shield(frame, lane, slot)
        patch = frame[y - 25:y + 26, x - 28:x + 29]
        if patch.shape[:2] != (51, 57):
            return None
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        cx, cy = patch.shape[1] // 2, patch.shape[0] // 2
        badge = board_badge(hsv, cx, cy)
        if badge is not None and not badge.negative:
            power = board.power(badge, min_margin=0.05)
            if power is not None:
                return power
        # A nameplate above a rear slot can resemble a minus sign.
        strict = board_badge(hsv, cx, cy, strict=True)
        if strict is not None:
            power = board.power(strict)
            if power is not None or strict.negative:
                return power
        if self.reader.templates is None:
            return None
        return self.reader.templates.read_ally_shield(patch, hsv, cx, cy)

    def _match_tokens(self, blurred: np.ndarray, added: set[Slot], token_id: str, per_lane: int) -> list[Slot]:
        board = self.reader.opponent_board
        if board is None:
            return []
        by_lane: dict[int, list[Slot]] = {}
        for lane, slot in sorted(added):
            x, y = self._ally_shield(blurred, lane, slot)
            offsets = range(-4, 5, 2)
            signatures = np.stack([
                board_art_signature(blurred, x + dx, y + dy) for dx in offsets for dy in offsets
            ])
            name = board.identities.match_signatures(signatures, min_score=0.90, min_margin=0.20)
            if name == token_id:
                by_lane.setdefault(lane, []).append((lane, slot))
        # Central Park can add only one Squirrel per lane.
        # Savage Land needs two independent matches in its own lane.
        return [key for slots in by_lane.values() if len(slots) == per_lane for key in slots]

    def _track_generated_cards(
        self, current: dict[Slot, _Track], areas: dict[Slot, np.ndarray], blurred: np.ndarray,
        matches: dict[Slot, Slot], counts: dict[int, int], locations: dict[int, str | None],
    ) -> None:
        opening = not self._counts and self._turn == 1 and not self._final
        growth = {
            lane: count - self._counts.get(lane, 0)
            for lane, count in counts.items() if opening or lane in self._counts
        }
        added = {
            key for key in current.keys() - self._allies.keys()
            if key not in matches and growth.get(key[0], 0) > 0
        }
        if not added:
            return
        copy_lanes = set()
        tokens = []
        for lane, location_id in locations.items():
            location = LOCATIONS.get(location_id)
            if location is None or lane not in growth:
                continue
            if location_id == self._locations.get(lane):
                if location.effect.kind == "copy_to_other_lane":
                    copy_lanes.add(lane)
                continue
            if not location.token_id:
                continue
            amount = location.effect.amount
            if location.tokens_each_lane:
                if opening:
                    continue
                candidates = added
            else:
                # Without a previous board, require the complete opening pair.
                if growth[lane] != amount:
                    continue
                candidates = {key for key in added if key[0] == lane}
            tokens.append((location_id, location.token_id, amount, candidates))

        copies = self._match_copies(current, areas, matches, added, copy_lanes)
        for target, source in sorted(copies.items()):
            original = current[source].card
            card = RevealedCard(
                target[1], original.card_id, None, track_id=self._next_ally_id,
                remembered_name=True, copied_from_track_id=original.track_id,
            )
            self._next_ally_id += 1
            current[target] = replace(current[target], card=card)
        for location_id, token_id, amount, candidates in tokens:
            for target in self._match_tokens(blurred, candidates - copies.keys(), token_id, amount):
                card = RevealedCard(
                    target[1], token_id, None, track_id=self._next_ally_id, generated_by_location_id=location_id,
                )
                self._next_ally_id += 1
                current[target] = replace(current[target], card=card)

        # A prediction alone cannot identify a card. Require new slots with
        # matching art, and never overwrite a tracked copy or location token.
        for lane, amount in enumerate(self._expected_squirrels):
            if not amount:
                continue
            candidates = {key for key in added if key[0] == lane and current[key].card.card_id is None}
            for target in self._match_tokens(blurred, candidates, "squirrel", amount):
                card = RevealedCard(target[1], "squirrel", None, track_id=self._next_ally_id,
                                    generated_by_card_id="squirrel_girl")
                self._next_ally_id += 1
                current[target] = replace(current[target], card=card)

    def _update_allies(
        self, state: ScreenState, frame: np.ndarray, blurred: np.ndarray, new_turn: bool,
    ) -> ScreenState:
        assert state.observation is not None
        height, width = blurred.shape[:2]
        areas = {}
        cards = {}
        for lane in state.lanes:
            for slot in lane.visible_ally_slots:
                key = (lane.lane_id, slot)
                nx, ny = self.reader.config["lanes"][lane.lane_id]["my_card_slots"][slot]
                # Match the upper artwork, away from the nameplate and drag cursor.
                x, y = round(nx * width) + 2, round(ny * height) - 10
                areas[key] = blurred[y - 38:y + 38, x - 26:x + 26]
                cards[key] = RevealedCard(slot, None, None)

        # A confirmed drag must add exactly one visible slot in the chosen lane.
        # The hand slot is unrelated to the position on the board.
        staged = state.observation.staged
        continued = staged[:len(self._staged)] == self._staged
        counts = {lane.lane_id: lane.my_card_count for lane in state.lanes}
        placed = None
        if not new_turn and continued and len(staged) == len(self._staged) + 1:
            lane_id = staged[-1].lane
            added = [key for key in cards.keys() - self._allies.keys() if key[0] == lane_id]
            if len(added) == 1 and lane_id in self._counts and counts[lane_id] == self._counts[lane_id] + 1:
                placed = added[0]

        matches = _associate(self._allies, cards, areas)
        current = {}
        for key, card in sorted(cards.items()):
            art = _art(areas[key])
            pending = False
            if key in matches:
                old = self._allies[matches[key]]
                if not old.staged or new_turn or continued:
                    card = replace(old.card, slot_index=key[1])
                    pending = old.staged and not new_turn
            elif key == placed and art is not None and staged[-1].card_id:
                card = replace(card, card_id=staged[-1].card_id, track_id=self._next_ally_id, remembered_name=True)
                self._next_ally_id += 1
                pending = True
            current[key] = _Track(card, art, pending)
        locations = {lane.lane_id: lane.location_id for lane in state.lanes}
        # Dark Dimension hides the artwork on the next turn. Keep only
        # confirmed plays while the same lane still has enough hidden slots.
        if new_turn:
            self._deferred += self._staged
        hidden_lanes = {
            lane.lane_id for lane in state.lanes
            if state.observation.deck == "kazar" and lane.location_id == "dark_dimension"
            and self._locations.get(lane.lane_id) == lane.location_id
            and lane.my_card_count - len(lane.visible_ally_slots)
            >= sum(p.lane == lane.lane_id for p in self._deferred)
        }
        self._deferred = tuple(p for p in self._deferred if p.lane in hidden_lanes)
        if new_turn and not staged:
            self._track_generated_cards(current, areas, blurred, matches, counts, locations)
        self._locations = locations
        self._allies, self._counts, self._staged = current, counts, staged

        # Only identity persists in memory. Read each revealed card's current
        # Power independently, including copies and cards that changed slots.
        allies = tuple(
            tuple(
                replace(track.card, power=self._ally_power(frame, index, slot))
                for (index, slot), track in current.items()
                if index == lane.lane_id and not track.staged and track.card.card_id is not None
            )
            for lane in state.lanes
        )
        lanes = tuple(replace(lane, my_cards=own) for lane, own in zip(state.lanes, allies, strict=True))
        observation = replace(state.observation, my_cards=allies, deferred=self._deferred)
        self._expected_squirrels = (0, 0, 0)
        if observation.deck == "kazar" and any(p.card_id == "squirrel_girl" for p in staged):
            self._expected_squirrels = zoo_projection(observation, staged, None).squirrels_by_lane
        return replace(state, lanes=lanes, observation=observation)

    def _search_areas(
        self, frame: np.ndarray, blurred: np.ndarray, cards: dict[Slot, RevealedCard],
    ) -> dict[Slot, np.ndarray]:
        """Recheck missing shields only where the previous card is still visible."""
        assert self.reader.opponent_board is not None
        height, width = frame.shape[:2]
        areas = {}
        hsv = None
        for index, lane in enumerate(self.reader.config["lanes"]):
            for slot, (nx, ny) in enumerate(lane.get("enemy_card_slots", ())):
                key = (index, slot)
                x, y = round(nx * width), round(ny * height)
                # Allow the card to shift under a neighboring card or a reveal effect.
                areas[key] = blurred[y - 6:y + 70, x - 54:x - 2]
                if key in cards or key not in self._tracks:
                    continue
                if _similarity(self._tracks[key].art, areas[key]) < 0.88:
                    continue
                # Artwork alone cannot resurrect a destroyed or face-down card.
                # Require a visible Power shield in the current frame.
                if hsv is None:
                    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                for dy in BADGE_Y_OFFSETS:
                    badge, power = self.reader.opponent_board.read_badge(hsv, x, y + dy)
                    if badge is not None:
                        cards[key] = RevealedCard(slot, None, power, rechecked_badge=True)
                        break
        return areas

    def update(self, state: ScreenState, image: np.ndarray) -> ScreenState:
        """Consume one confirmed frame. Ignore lightweight and resolving reads."""
        if state.phase in (GamePhase.MAIN_MENU, GamePhase.GAME_OVER):
            self.reset()
        if state.phase != GamePhase.MY_TURN or not state.lanes or state.observation is None:
            return state
        if state.turn is not None:
            if self._final or (self._turn is not None and state.turn not in (self._turn, self._turn + 1)):
                self.reset()
        new_turn = (self._turn, self._final) != (state.turn, state.final_turn)
        self._turn, self._final = state.turn, state.final_turn

        frame = board_image(image)
        blurred = cv2.GaussianBlur(frame, (5, 5), 1)
        state = self._update_allies(state, frame, blurred, new_turn)
        if self.reader.opponent_board is None:
            return state
        cards = {(lane.lane_id, c.slot_index): c for lane in state.lanes for c in lane.enemy_cards}
        areas = self._search_areas(frame, blurred, cards)
        matches = _associate(self._tracks, cards, areas)
        current = {}
        for key, card in sorted(cards.items()):
            if key in matches:
                old = self._tracks[matches[key]].card
                # Power may change even when the artwork stays identical.
                card = replace(card, track_id=old.track_id, card_id=card.card_id or old.card_id,
                               remembered_name=card.card_id is None and old.card_id is not None)
            else:
                card = replace(card, track_id=self._next_id)
                self._next_id += 1
            current[key] = _Track(card, _art(areas[key]))
        self._tracks = current

        enemies = tuple(
            tuple(track.card for (index, _), track in current.items() if index == lane.lane_id)
            for lane in state.lanes
        )
        lanes = tuple(replace(lane, enemy_cards=enemy, enemy_card_count=len(enemy))
                      for lane, enemy in zip(state.lanes, enemies, strict=True))
        return replace(state, lanes=lanes, observation=replace(state.observation, enemy_cards=enemies))
