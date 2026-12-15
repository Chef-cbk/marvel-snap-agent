"""Turn projections for the Ka-Zar hand supplied in config/kazar-deck.txt."""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import tanh
from typing import TYPE_CHECKING

from src.core.effects import CARDS, KAZAR_COSTS, LOCATIONS, ONE_COST_CARDS
from src.core.state import HeldCard

if TYPE_CHECKING:
    from src.core.policy import Action, ActionProjection, Observation, Play

Lanes = tuple[int, int, int]


@dataclass(frozen=True)
class ZooProjection:
    kazar_by_lane: Lanes
    blue_marvel_by_lane: Lanes
    squirrels_by_lane: Lanes
    squirrel_power_by_lane: Lanes
    ant_man_by_lane: Lanes
    angela_by_lane: Lanes
    bishop_by_lane: Lanes
    strong_guy_by_lane: Lanes
    played_bonus: int
    hand_min: int
    hand_max: int
    discard_candidates: tuple[str, ...]
    deferred_power_by_lane: Lanes

    @property
    def bonus_by_lane(self) -> Lanes:
        return tuple(map(sum, zip(
            self.kazar_by_lane, self.blue_marvel_by_lane, self.squirrel_power_by_lane,
            self.ant_man_by_lane, self.angela_by_lane, self.bishop_by_lane, self.strong_guy_by_lane,
            self.deferred_power_by_lane,
        )))


def _discard(hands: set[tuple[HeldCard, ...]], rightmost: bool, targets: set[str]) -> set[tuple[HeldCard, ...]]:
    """Branch on odd targets and unread Cost badges instead of guessing a discard."""
    outcomes = set()
    for hand in hands:
        if not hand:
            outcomes.add(hand)
            continue
        if rightmost:
            indices = [len(hand) - 1]
        else:
            indices = [i for i, card in enumerate(hand) if card.cost is None or card.cost % 2]
            if not any(card.cost is not None and card.cost % 2 for card in hand):
                outcomes.add(hand)
        for i in indices:
            targets.add(hand[i].card_id or "unknown")
            outcomes.add(hand[:i] + hand[i + 1:])
    return outcomes


def _reveals(state: Observation, queue: tuple[Play, ...], action: Action, spaces: list[int]):
    # All cards staged this turn have left the hand before the first reveal.
    hand = state.hand_cards
    if len(hand) != state.hand_size:
        hand = (HeldCard(None, None),) * state.hand_size
    if action is not None and hand:
        hand = hand[:action.slot] + hand[action.slot + 1:] if 0 <= action.slot < len(hand) else hand[:-1]
    hands = {hand}
    targets = set()
    tokens = [0, 0, 0]
    for index, play in enumerate(queue):
        if play.card_id in ("squirrel_girl", "blade", "sword_master"):
            triggers = state.reveal_count(play.lane, queue[:index])
            if play.card_id == "squirrel_girl":
                for lane in range(3):
                    lab = state.locations[lane] == "miniaturized_lab" and state.turn_number in (3, 4, 5)
                    if lane != play.lane and not lab:
                        tokens[lane] = min(spaces[lane], tokens[lane] + triggers)
            else:
                for _ in range(triggers):
                    hands = _discard(hands, play.card_id == "blade", targets)
        if state.locations[play.lane] == "cloning_vats":
            copy = HeldCard(play.card_id, play.cost)
            hands = {(*cards, copy) if len(cards) < 7 else cards for cards in hands}
    return tokens, min(map(len, hands)), max(map(len, hands)), tuple(sorted(targets))


def zoo_projection(state: Observation, queue: tuple[Play, ...], action: Action) -> ZooProjection:
    """Compute changes relative to displayed scores, which include old Ongoing buffs."""
    old = [state.revealed_count(i) for i in range(3)]
    # Reserve physical slots before separating face-down cards from reveals.
    spaces = [max(0, state.capacity(i) - old[i] - sum(p.lane == i for p in queue)) for i in range(3)]
    delayed = {i for i, location in enumerate(state.locations) if location == "dark_dimension"}
    deferred_power = [0, 0, 0]
    if delayed:
        for i in delayed:
            old[i] = len(state.my_cards[i])
        immediate = tuple(p for p in queue if p.lane not in delayed)
        if state.remaining_turns == 1:
            earlier = tuple(p for p in state.deferred if p.lane in delayed)
            for play in earlier:
                deferred_power[play.lane] += play.power or 0
            # Previous turns' cards have already left the hand. Resolve them
            # after ordinary plays, before this turn's face-down cards.
            queue = immediate + earlier + tuple(p for p in queue if p.lane in delayed)
        else:
            queue = immediate
    tokens, low, high, targets = _reveals(state, queue, action, spaces)
    active = [state.ongoing_enabled(i) for i in range(3)]

    def sources(card_id: str) -> tuple[int, int]:
        existing = sum(c.card_id == card_id for i, cards in enumerate(state.my_cards) if active[i] for c in cards)
        new = sum(p.card_id == card_id and active[p.lane] for p in queue)
        return existing + new, new

    kazar, new_kazar = sources("ka_zar")
    blue, new_blue = sources("blue_marvel")
    ka_gain, blue_gain, token_power = [], [], []
    angela, bishop, ant, strong = [], [], [], []
    played_bonus = 0
    small = CARDS["strong_guy"].effect
    start_size = state.hand_size + len(state.staged)
    for lane in range(3):
        revealed = [card.card_id for card in state.my_cards[lane]]
        placed = [p.card_id for p in queue if p.lane == lane]
        visible_tokens = 0 if state.waits_for_end(lane) else tokens[lane]
        count = len(placed) + visible_tokens
        one_cost = sum(name in ONE_COST_CARDS for name in placed) + visible_tokens
        ka_gain.append(CARDS["ka_zar"].effect.amount * (
            new_kazar * sum(name in ONE_COST_CARDS for name in revealed) + kazar * one_cost
        ))
        self_buffs = placed.count("blue_marvel") if active[lane] else 0
        blue_gain.append(CARDS["blue_marvel"].effect.amount * (new_blue * old[lane] + blue * count - self_buffs))
        location = LOCATIONS.get(state.locations[lane])
        drain = (location.effect.amount if location and location.effect.kind == "drain_location_power"
                 and location.effect.timing == "continuous" else 0)
        token_power.append(visible_tokens * (CARDS["squirrel_girl"].effect.amount + drain))

        # Tokens occupy slots but never count as plays. Only cards revealed
        # before a play can receive its Angela or Bishop trigger.
        here = anywhere = 0
        if state.locations[lane] != "deep_space":
            here = revealed.count("angela") * len(placed)
            here += sum(len(placed) - j - 1 for j, name in enumerate(placed) if name == "angela")
            anywhere = revealed.count("bishop") * len(queue)
            anywhere += sum(len(queue) - j - 1 for j, p in enumerate(queue)
                            if p.lane == lane and p.card_id == "bishop")
        angela.append(here * CARDS["angela"].effect.amount)
        bishop.append(anywhere * CARDS["bishop"].effect.amount)

        full = active[lane] and old[lane] + count >= state.capacity(lane)
        just_filled = full and old[lane] < state.capacity(lane)
        ant.append(CARDS["ant_man"].effect.amount * (
            revealed.count("ant_man") * just_filled + placed.count("ant_man") * full
        ))
        # Credit a new Strong Guy buff only if it holds in every discard branch.
        on = active[lane] and high <= small.limit
        was_on = active[lane] and start_size <= small.limit
        strong.append(small.amount * (revealed.count("strong_guy") * (int(on) - int(was_on))
                                      + placed.count("strong_guy") * on))
        if action and action.lane == lane and not state.waits_for_end(lane):
            played_bonus = (kazar * CARDS["ka_zar"].effect.amount if action.card_id in ONE_COST_CARDS else 0)
            played_bonus += (blue - int(action.card_id == "blue_marvel" and active[lane])) * CARDS["blue_marvel"].effect.amount
            if action.card_id == "ant_man" and full:
                played_bonus += CARDS["ant_man"].effect.amount
            if action.card_id == "strong_guy" and on:
                played_bonus += small.amount

    return ZooProjection(tuple(ka_gain), tuple(blue_gain), tuple(tokens), tuple(token_power), tuple(ant),
                         tuple(angela), tuple(bishop), tuple(strong), played_bonus, low, high, targets,
                         tuple(deferred_power))


def _stage(state: Observation, play: Play) -> Observation:
    """Stage one placement, deferring discards and generated cards until End Turn."""
    energy = state.energy - play.cost
    counts = [state.revealed_count(i) + sum(p.lane == i for p in state.staged) for i in range(3)]
    counts[play.lane] += 1
    remaining = tuple(
        replace(p, slot=p.slot - int(p.slot > play.slot))
        for p in state.plays if p.slot != play.slot and p.cost is not None and p.cost <= energy
        and counts[p.lane] < state.capacity(p.lane)
    )
    return replace(state, staged=(*state.staged, play), energy=energy, plays=remaining,
                   hand_size=state.hand_size - 1, occupied_by_lane=tuple(counts),
                   hand_cards=state.hand_cards[:play.slot] + state.hand_cards[play.slot + 1:])


def _setup(state: Observation, play: Play) -> float:
    """Small early-turn preferences in the search score, never in the displayed Power."""
    lane = play.lane
    if state.remaining_turns <= 1 or state.locations[lane] in ("deep_space", "dark_dimension"):
        return 0.0
    # Keep cheap plays available for the next payoff card. An early Squirrel
    # takes a slot without triggering either Angela or Bishop on a later turn.
    cheap = sum(c.card_id in ONE_COST_CARDS for c in state.hand_cards)
    future = min(3, state.remaining_turns - 1)
    if play.card_id == "angela":
        occupied = state.revealed_count(lane) + sum(p.lane == lane for p in state.staged)
        return 0.28 * max(0, state.capacity(lane) - occupied - 1)
    if play.card_id == "bishop":
        return 0.4 * future + 0.12 * cheap
    if play.card_id in ("ka_zar", "blue_marvel") and state.ongoing_enabled(lane):
        return 0.9 + 0.18 * cheap
    if play.card_id == "squirrel_girl":
        return -0.27 * future
    if play.card_id in ("america_chavez", "iceman"):
        return 0.18 if state.reveal_count(lane, state.staged) else 0.0
    return 0.16 * future if play.card_id == "sunspot" else 0.0


def _score(state: Observation, result: ActionProjection, setup: float) -> float:
    margins = result.projected_margins
    middle = sorted(margins)[1]
    # Reward securing two lanes while retaining total Power as the tiebreak.
    score = 1.6 * tanh(middle / 7) + sum(tanh(m / 10) for m in margins) + 0.04 * sum(margins)
    if state.remaining_turns == 1:
        wins = sum(m > 0 for m in margins) - sum(m < 0 for m in margins)
        lead = wins or sum(margins)
        return score + 6 * ((lead > 0) - (lead < 0))
    targets = result.zoo.discard_candidates
    if targets:
        # A random Sword Master target is a risk, not a guaranteed safe discard.
        risk = 2.5 if {"ka_zar", "blue_marvel", "bishop"}.intersection(targets) else 0.55
        score -= risk
    return score + setup


def plan_turn(state: Observation, ranked: list[tuple[Action, float]], project):
    """Keep a bounded set of promising prefixes. Only the first move will be sent."""
    if (not state.plays or not state.hand_cards or len(state.hand_cards) != state.hand_size
            or not any(c.card_id in KAZAR_COSTS for c in state.hand_cards)
            or any(not 0 <= p.slot < state.hand_size for p in state.plays)):
        return ranked, None
    q = dict(ranked)
    best = {}
    frontier = [(state, (), 0.0)]
    while frontier:
        candidates = []
        for current, path, setup in frontier:
            end, choices = project(current)
            if not path:
                best[None] = (_score(state, end, 0.0) + 0.12 * tanh(q[None]), (), end)
            for play, projection in choices.items():
                moves = (*path, play)
                first = moves[0]
                preference = setup + _setup(current, play)
                score = _score(state, projection, preference) + 0.12 * tanh(q[first])
                if first not in best or score > best[first][0]:
                    best[first] = (score, moves, projection)
                if play.cost is not None and play.power is not None and current.hand_size > 1:
                    candidates.append((score, current, moves, preference))
        frontier = []
        for _, current, moves, preference in sorted(candidates, key=lambda row: row[0], reverse=True):
            child = _stage(current, moves[-1])
            if child.plays:
                frontier.append((child, moves, preference))
            if len(frontier) == 24:
                break
    # Keep the checkpoint's Q values intact for comparison with the decision log.
    ordered = sorted(ranked, key=lambda pair: best[pair[0]][0], reverse=True)
    score, moves, result = best[ordered[0][0]]
    return ordered, {
        "score": score,
        "moves": [{"slot": p.slot + 1, "lane": p.lane + 1, "card_id": p.card_id} for p in moves],
        "projected_margins": result.projected_margins,
        "discard_candidates": result.zoo.discard_candidates,
        "hand_min": result.zoo.hand_min, "hand_max": result.zoo.hand_max,
    }
