from __future__ import annotations

from dataclasses import dataclass, replace

import cv2
import numpy as np

from src.core.policy import Play
from src.core.state import GamePhase, RevealedCard
from src.vision.opponent_board import BADGE_Y_OFFSETS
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

    for source, target in moves:
        if sum(s == source or t == target for s, t in moves) == 1:
            matches[target] = source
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
        self._staged: tuple[Play, ...] = ()
        self._turn: int | None = None
        self._final = False

    def _update_allies(self, state: ScreenState, blurred: np.ndarray, new_turn: bool) -> ScreenState:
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
        self._allies, self._counts, self._staged = current, counts, staged

        allies = tuple(
            tuple(t.card for (index, _), t in current.items()
                  if index == lane.lane_id and not t.staged and t.card.card_id is not None)
            for lane in state.lanes
        )
        lanes = tuple(replace(lane, my_cards=own) for lane, own in zip(state.lanes, allies, strict=True))
        return replace(state, lanes=lanes, observation=replace(state.observation, my_cards=allies))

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
        state = self._update_allies(state, blurred, new_turn)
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
