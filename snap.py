from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

from src.core.effects import CARDS
from src.core.policy import FEATURE_VERSION, ORDER_FEATURE_VERSION, Policy
from src.core.training import DRILLS, OrderDrill, evaluate, train


ROOT = Path(__file__).resolve().parent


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
    training = commands.add_parser("train", help="Train offline with an allocation or placement order drill")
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
    play.add_argument("--wait", type=positive, default=45, help="Stop after this many seconds without progress")
    for command in (training, evaluation, inspect, play):
        command.add_argument("--model", type=Path)
    for command in (training, evaluation):
        command.add_argument("--drill", choices=DRILLS, default="allocation")
    for command in (inspect, play):
        command.add_argument("--config", type=Path, default=ROOT / "config/rois.yaml")
    args = parser.parse_args()
    if args.model is None:
        name = "policy-order.npz" if getattr(args, "drill", None) == "order" else "policy.npz"
        args.model = ROOT / "runs" / name
    if args.command == "play" and args.queue and not args.execute:
        parser.error("play --queue requires --execute")
    return args


def main() -> None:
    args = parse_args()
    if args.command == "train":
        if args.model.exists() and not args.resume:
            raise ValueError(f"Checkpoint already exists: {args.model}. Use --resume or choose another --model path.")
        version = ORDER_FEATURE_VERSION if args.drill == "order" else FEATURE_VERSION
        policy = Policy.load(args.model) if args.resume else Policy.fresh(version)
        if policy.feature_version != version:
            raise ValueError(f"Checkpoint uses incompatible policy features for the {args.drill} drill.")
        train(
            policy, args.episodes, args.seed,
            lambda count, batch: print(f"Episode {count}: {summary(batch)}", flush=True),
            DRILLS[args.drill],
        )
        policy.save(args.model)
        print(f"Saved {policy.episodes} trained episodes to {args.model}")
        return
    if args.command == "eval":
        policy = Policy.load(args.model)
        drill_type = DRILLS[args.drill]
        if drill_type is OrderDrill:
            import numpy as np

            for order in (("america_chavez", "ironheart"), ("ironheart", "america_chavez")):
                drill = OrderDrill(np.random.default_rng(args.seed))
                for card_id in order:
                    drill.step(next(play for play in drill.hand if play.card_id == card_id))
                drill.step(None)
                names = " then ".join(CARDS[card_id].name for card_id in order)
                print(f"{names} = {drill.resolved_power} Power (target above {drill.target_power})")
        print(f"Policy:  {summary(evaluate(policy, args.episodes, args.seed, drill_type))}")
        print(f"Random:  {summary(evaluate(None, args.episodes, args.seed, drill_type))}")
        return

    import yaml

    from src.control.live import card_record, describe_action, lane_access_record, play_match
    from src.vision.badges import BadgeTemplates
    from src.vision.card_identity import CardIdentity
    from src.vision.screen_reader import ScreenReader

    templates = BadgeTemplates(ROOT / "config/badges.npz")
    with args.config.open(encoding="utf-8") as config_file:
        reader = ScreenReader(
            yaml.safe_load(config_file), templates, CardIdentity(ROOT / "config/deck_signatures.npz"),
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
        "phase": state.phase.value, "button": state.button, "turn": state.turn,
        "max_turn": state.max_turn, "final_turn": state.final_turn, "result": state.result,
        "energy": observation.energy if observation else None,
        "lane_scores_single_frame": [{"mine": mine, "enemy": enemy} for mine, enemy in state.lane_scores],
        "estimated_lane_margins": observation.margins if observation else None,
        "lane_access": lane_access_record(state.lanes),
        "hand": [
            {"slot": c.slot_index + 1, "playable": c.playable, "cost": c.cost, "power": c.power,
             **card_record(c.card_id)}
            for c in state.hand
        ],
    }
    if observation and args.model.is_file():
        action, score = Policy.load(args.model).rank(observation)[0]
        report["proposal"] = {"action": describe_action(action), "value": round(score, 3)}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        raise SystemExit(str(exc)) from exc
    except KeyboardInterrupt:
        raise SystemExit(130) from None
