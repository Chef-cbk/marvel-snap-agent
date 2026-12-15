from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal


class GamePhase(str, Enum):
    UNKNOWN = "unknown"
    MAIN_MENU = "main_menu"
    MY_TURN = "my_turn"
    RESOLVING = "resolving"
    GAME_OVER = "game_over"


@dataclass
class HandCard:
    slot_index: int
    center_norm: tuple[float, float]
    bbox_norm: tuple[float, float, float, float]
    playable: bool
    cost: int | None = None
    power: int | None = None
    card_id: str | None = None


@dataclass(frozen=True)
class HeldCard:
    card_id: str | None
    cost: int | None


@dataclass(frozen=True)
class CardPlayRestriction:
    stat: Literal["cost", "power"]
    comparison: Literal["at_most", "at_least", "equal"]
    limit: int

    def blocks(self, card: HandCard) -> bool:
        value = card.cost if self.stat == "cost" else card.power
        if value is None:
            return False
        if self.comparison == "at_most":
            return value <= self.limit
        if self.comparison == "at_least":
            return value >= self.limit
        return value == self.limit


@dataclass(frozen=True)
class RevealedCard:
    slot_index: int
    card_id: str | None
    power: int | None
    track_id: int | None = None
    remembered_name: bool = False
    rechecked_badge: bool = False
    copied_from_track_id: int | None = None
    generated_by_location_id: str | None = None
    generated_by_card_id: str | None = None


@dataclass
class LaneState:
    lane_id: int
    my_power: int = 0
    enemy_power: int = 0
    my_card_count: int = 0
    enemy_card_count: int = 0
    locked: bool = False
    capacity: int = 4
    location_id: str | None = None
    location_title_read: str | None = None
    location_rule_read: str | None = None
    card_play_restriction: CardPlayRestriction | None = None
    enemy_cards: tuple[RevealedCard, ...] = ()
    # Visible artwork includes staged plays. my_cards contains confirmed
    # revealed cards, verified copies and location tokens.
    visible_ally_slots: tuple[int, ...] = ()
    my_cards: tuple[RevealedCard, ...] = ()

    def blocks_card(self, card: HandCard) -> bool:
        return self.card_play_restriction is not None and self.card_play_restriction.blocks(card)

    @property
    def block_reason(self) -> str | None:
        if self.locked:
            return "locked"
        if self.my_card_count >= self.capacity:
            return "full"
        return None


@dataclass
class GameState:
    phase: GamePhase = GamePhase.UNKNOWN
    turn: int = 1
    max_turn: int = 6
    energy: int = 1
    cubes: int = 1
    hand: list[HandCard] = field(default_factory=list)
    lanes: list[LaneState] = field(default_factory=lambda: [LaneState(0), LaneState(1), LaneState(2)])
