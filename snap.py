from __future__ import annotations

import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

import numpy as np

from src.core.effects import CARDS, DECK_NAMES, DEFAULT_DECK
from src.core.policy import (
    FEATURE_COUNT, FEATURE_VERSION, OPPONENT_FEATURE_VERSION, ORDER_FEATURE_VERSION, Policy,
)
from src.core.training import DRILLS, OrderDrill, ShangChiDrill, evaluate, train


ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL = ROOT / "runs/policy.npz"
DRILL_MODELS = {"order": ROOT / "runs/policy-order.npz", "shang-chi": ROOT / "runs/policy-opponent.npz"}
DRILL_VERSIONS = {"order": ORDER_FEATURE_VERSION, "shang-chi": OPPONENT_FEATURE_VERSION}


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def seed_value(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative seed")
    return number


def summary(results: list[float]) -> str:
    counts = Counter(results)
    return f"{counts[1]} wins, {counts[-1]} losses, {counts[0]} draws ({counts[1] / len(results):.1%} wins)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and run the SNAP card placement agent on macOS.")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train offline with an allocation, placement order, or Shang-Chi drill")
    training.add_argument("--episodes", type=positive, default=3000)
    training.add_argument("--seed", type=seed_value, default=42)
    training.add_argument("--resume", action="store_true", help="Continue from the saved policy")
    evaluation = commands.add_parser("eval", help="Compare the checkpoint against random placement on unseen drills")
    evaluation.add_argument("--episodes", type=positive, default=500)
    evaluation.add_argument("--seed", type=seed_value, default=2026)
    inspect = commands.add_parser("inspect", help="Read a saved screenshot and optionally score its actions")
    inspect.add_argument("--image", type=Path, default=ROOT / "assets/debug_captures/snap_raw.png")
    play = commands.add_parser("play", help="Preview a move or play the current SNAP match")
    play.add_argument("--execute", action="store_true", help="Send mouse input until the result screen")
    play.add_argument("--queue", action="store_true", help="Start one new match from the menu or previous results")
    play.add_argument("--trace-dir", type=Path, help="Save decision log and hand, energy and lane captures in a new folder")
    play.add_argument("--timeout", type=positive, default=480, help="Overall timeout in seconds")
    play.add_argument("--wait", type=positive, default=45,
                      help="Seconds without progress before stopping (doubled during confirmed turn resolution)")
    for command in (training, evaluation, inspect, play):
        command.add_argument("--model", type=Path)
    for command in (training, evaluation):
        command.add_argument("--drill", choices=DRILLS, default="allocation")
    for command in (inspect, play):
        command.add_argument("--config", type=Path, default=ROOT / "config/rois.yaml")
        command.add_argument("--deck", choices=DECK_NAMES, default=DEFAULT_DECK,
                             help="Bot strategy only. Select the same deck in SNAP before playing.")
    args = parser.parse_args()
    if args.model is None:
        args.model = DRILL_MODELS.get(getattr(args, "drill", None), DEFAULT_MODEL)
    if args.command == "play" and args.queue and not args.execute:
        parser.error("play --queue requires --execute")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "train":
        if args.model.exists() and not args.resume:
            raise ValueError(f"Checkpoint already exists: {args.model}. Use --resume or choose another --model path.")
        version = DRILL_VERSIONS.get(args.drill, FEATURE_VERSION)
        if args.resume:
            policy = Policy.load(args.model)
        elif args.drill == "shang-chi":
            policy = Policy.load(DEFAULT_MODEL).with_opponent_features()
        else:
            policy = Policy.fresh(version)
        if policy.feature_version != version:
            raise ValueError(f"Checkpoint uses incompatible policy features for the {args.drill} drill.")
        train(
            policy, args.episodes, args.seed,
            lambda count, batch: print(f"Episode {count}: {summary(batch)}", flush=True),
            DRILLS[args.drill], trainable_from=FEATURE_COUNT if args.drill == "shang-chi" else 0,
        )
        policy.save(args.model)
        print(f"Saved {policy.episodes} trained episodes to {args.model}")
        return
    if args.command == "eval":
        policy = Policy.load(args.model)
        drill_type = DRILLS[args.drill]
        if drill_type is OrderDrill:
            for order in (("america_chavez", "ironheart"), ("ironheart", "america_chavez")):
                drill = OrderDrill(np.random.default_rng(args.seed))
                for card_id in order:
                    drill.step(next(play for play in drill.hand if play.card_id == card_id))
                drill.step(None)
                names = " then ".join(CARDS[card_id].name for card_id in order)
                print(f"{names} = {drill.resolved_power} Power (target above {drill.target_power})")
        if drill_type is ShangChiDrill:
            baseline = Policy.load(DEFAULT_MODEL)
            protected_results = []
            partial_results = []
            for target, decoy in permutations(range(3), 2):
                state = ShangChiDrill(np.random.default_rng(args.seed), (target, decoy)).observe()
                original_action = baseline.rank(state)[0][0]
                trained_action = policy.rank(state)[0][0]
                original = f"lane {original_action.lane + 1}" if original_action else "End Turn"
                trained = f"lane {trained_action.lane + 1}" if trained_action else "End Turn"
                print(
                    f"12 Power in lane {target + 1}, 4+4+4 Power in lane {decoy + 1}"
                    f" | original: {original} | trained: {trained}"
                )
                partial = ShangChiDrill(np.random.default_rng(args.seed), (target, decoy), hidden_badge=True)
                action = policy.rank(partial.observe())[0][0]
                partial_results.append(action is not None and action.lane == target)
                for protection in ShangChiDrill.PROTECTIONS:
                    drill = ShangChiDrill(np.random.default_rng(args.seed), (target, decoy), protection=protection)
                    action = policy.rank(drill.observe())[0][0]
                    protected_results.append(action is not None and action.lane == target)
            print(f"Chose the unprotected target in {sum(protected_results)}/{len(protected_results)} cases")
            print(f"Chose the target with a second unreadable badge in {sum(partial_results)}/{len(partial_results)} cases")
            print(f"Original: {summary(evaluate(baseline, args.episodes, args.seed, drill_type))}")
        print(f"Policy:  {summary(evaluate(policy, args.episodes, args.seed, drill_type))}")
        print(f"Random:  {summary(evaluate(None, args.episodes, args.seed, drill_type))}")
        return

    import yaml

    from src.control.live import (
        card_record, describe_action, lane_access_record, location_bonus_records, play_match, projection_records,
    )
    from src.vision.badges import BadgeTemplates
    from src.vision.card_identity import CardIdentity
    from src.vision.opponent_board import OpponentBoardReader
    from src.vision.screen_reader import ScreenReader

    templates = BadgeTemplates(ROOT / "config/badges.npz")
    with args.config.open(encoding="utf-8") as config_file:
        reader = ScreenReader(
            yaml.safe_load(config_file), templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
            OpponentBoardReader(ROOT / "config/opponent_signatures.npz"), deck=args.deck,
        )
    if args.command == "play":
        play_match(
            reader, Policy.load(args.model), execute=args.execute, timeout=args.timeout, wait=args.wait,
            queue=args.queue, trace_dir=args.trace_dir,
        )
        return

    import cv2

    image = cv2.imread(str(args.image))
    if image is None:
        raise ValueError(f"Cannot read screenshot: {args.image}")
    state = reader.read(image)
    observation = state.observation
    report = {
        "deck": args.deck,
        "phase": state.phase.value, "button": state.button, "turn": state.turn,
        "max_turn": state.max_turn, "final_turn": state.final_turn, "result": state.result,
        "energy": observation.energy if observation else None,
        "lane_scores_single_frame": [{"mine": mine, "enemy": enemy} for mine, enemy in state.lane_scores],
        "estimated_lane_margins": observation.margins if observation else None,
        "location_bonuses": location_bonus_records(observation) if observation else [],
        **projection_records(observation),
        "lane_access": lane_access_record(state.lanes),
        "hand": [
            {"slot": c.slot_index + 1, "playable": c.playable, "cost": c.cost, "power": c.power,
             "location_blocked_lanes": [lane.lane_id + 1 for lane in state.lanes if lane.blocks_card(c)],
             "eligible_lanes": [p.lane + 1 for p in observation.plays if p.slot == c.slot_index] if observation else [],
             **card_record(c.card_id)}
            for c in state.hand
        ],
    }
    if observation and args.model.is_file():
        ranked, plan = Policy.load(args.model).rank_with_plan(observation)
        action, score = ranked[0]
        report["proposal"] = {"action": describe_action(action), "value": round(score, 3)}
        if plan is not None:
            report["kazar_plan"] = plan
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None
