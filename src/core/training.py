from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from src.core.effects import CARDS
from src.core.policy import Action, Observation, Play, Policy, action_features


@dataclass(frozen=True)
class Card:
    slot: int
    cost: int
    power: int


class AllocationDrill:
    """Allocate resources across three sectors while incoming pressure shifts each wave."""

    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng
        self.waves = int(rng.integers(2, 6))
        self.margins = rng.integers(-6, 5, size=3)
        self.capacity = rng.integers(2, 6, size=3)
        self.hand: list[Card] = []
        self.next_slot = 0
        self.energy = 0
        self._prepare_wave()

    def _prepare_wave(self) -> None:
        self.energy = int(self.rng.integers(2, 8))
        size = int(self.rng.integers(3, 6))
        for _ in range(size):
            cost = int(self.rng.integers(0, 7))
            power = int(self.rng.integers(max(1, cost - 1), 2 * cost + 4))
            if len(self.hand) < 7:
                self.hand.append(Card(self.next_slot, cost, power))
            self.next_slot += 1

    def observe(self) -> Observation:
        plays = tuple(
            Play(card.slot, lane, card.cost, card.power)
            for card in self.hand if card.cost <= self.energy
            for lane in range(3) if self.capacity[lane] > 0
        )
        a, b, c = map(int, self.margins)
        return Observation(self.energy, self.waves, (a, b, c), plays)

    def step(self, action: Action) -> tuple[float, bool]:
        if action is not None:
            card = next(card for card in self.hand if card.slot == action.slot)
            if card.cost > self.energy or self.capacity[action.lane] <= 0:
                raise ValueError("Illegal allocation")
            self.energy -= card.cost
            self.capacity[action.lane] -= 1
            self.margins[action.lane] += card.power
            self.hand.remove(card)
            return 0.0, False

        pressure = int(self.rng.integers(2, 13))
        pattern = self.rng.dirichlet([1.0, 1.0, 1.0])
        self.margins -= self.rng.multinomial(pressure, pattern)
        self.waves -= 1
        if self.waves == 0:
            decisive_margin = sorted(self.margins)[1]
            return float(np.sign(decisive_margin)), True
        self._prepare_wave()
        return 0.0, False


class OrderDrill:
    """Resolve a two-card queue into an empty scoring lane when the turn ends."""

    def __init__(self, rng: np.random.Generator) -> None:
        lane = int(rng.integers(3))
        slots = rng.permutation(2)
        self.hand = [
            Play(int(slots[0]), lane, 1, 2, "america_chavez"),
            Play(int(slots[1]), lane, 3, 0, "ironheart"),
        ]
        self.hand.sort(key=lambda play: play.slot)
        self.target_lane = lane
        self.target_power = int(rng.integers(3, 5))
        self.energy = int(rng.integers(4, 7))
        self.staged: list[Play] = []
        self.resolved_power = 0

    def observe(self) -> Observation:
        margins = [0, 0, 0]
        margins[self.target_lane] = -self.target_power
        return Observation(
            self.energy, 1, tuple(margins), tuple(self.hand),
            staged=tuple(self.staged), hand_size=len(self.hand),
        )

    def step(self, action: Action) -> tuple[float, bool]:
        if action is not None:
            self.hand.remove(action)
            self.staged.append(action)
            self.energy -= action.cost or 0
            return 0.0, False

        revealed = []
        for play in self.staged:
            effect = CARDS[play.card_id].effect
            if effect.kind == "buff_revealed_allies":
                for index in range(min(effect.limit, len(revealed))):
                    revealed[index] += effect.amount
            revealed.append(play.power or 0)
        self.resolved_power = sum(revealed)
        return float(np.sign(self.resolved_power - self.target_power)), True


DRILLS = {"allocation": AllocationDrill, "order": OrderDrill}


def train(
    policy: Policy, episodes: int, seed: int, report: Callable[[int, list[float]], None],
    drill_type: type[AllocationDrill] | type[OrderDrill] = AllocationDrill,
) -> None:
    rng = np.random.default_rng(np.random.SeedSequence([seed, policy.episodes]))
    discount = 0.98
    recent = []
    for _ in range(episodes):
        drill = drill_type(rng)
        epsilon = max(0.08, 0.7 / (1 + policy.episodes / 400))
        rate = 0.035 / (1 + policy.episodes / 4000)
        traces = np.zeros_like(policy.weights)

        def choose(state: Observation) -> tuple[int, np.ndarray]:
            features = action_features(state, policy.feature_version)
            if rng.random() < epsilon:
                return int(rng.integers(len(features))), features
            return int(np.argmax(features @ policy.weights)), features

        state = drill.observe()
        index, features = choose(state)
        while True:
            current = features[index]
            reward, done = drill.step(state.actions[index])
            error = reward - current @ policy.weights
            if not done:
                state = drill.observe()
                index, features = choose(state)
                error += discount * (features[index] @ policy.weights)
            traces = discount * 0.8 * traces + current
            policy.weights += rate * np.clip(error, -2.0, 2.0) * traces
            if done:
                break

        policy.episodes += 1
        recent.append(reward)
        if len(recent) == 500:
            report(policy.episodes, recent)
            recent = []
    if recent:
        report(policy.episodes, recent)


def evaluate(
    policy: Policy | None, episodes: int, seed: int,
    drill_type: type[AllocationDrill] | type[OrderDrill] = AllocationDrill,
) -> list[float]:
    scenarios = np.random.SeedSequence(seed).spawn(episodes)
    random_actions = np.random.default_rng(seed)
    results = []
    for scenario in scenarios:
        drill = drill_type(np.random.default_rng(scenario))
        while True:
            state = drill.observe()
            if policy is None:
                action = state.actions[int(random_actions.integers(len(state.actions)))]
            else:
                action = policy.rank(state)[0][0]
            reward, done = drill.step(action)
            if done:
                results.append(reward)
                break
    return results
