from __future__ import annotations

from dataclasses import asdict, replace
import json
from pathlib import Path
from time import monotonic, sleep

import Cocoa
import cv2
import numpy as np
import Quartz

from src.control.mouse_macos import click_norm, move_norm, smooth_drag_norm
from src.core.effects import CARD_NAMES, CARDS, LOCATIONS, location_bonuses
from src.core.policy import Action, Observation, Play, Policy, action_projections, has_high_power_target
from src.core.state import GamePhase, LaneState, RevealedCard
from src.core.window import WindowRect, find_snap_window, list_visible_windows
from src.vision.board_memory import BoardMemory
from src.vision.capture import ScreenCapturer
from src.vision.ocr import require_vision
from src.vision.screen_reader import TERMINAL, LaneScore, ScreenReader, ScreenState, crop, read_text, wide_score_crop


def save_match_result(trace: Path, image: np.ndarray, result: str) -> None:
    if not cv2.imwrite(str(trace / "finish.png"), image):
        raise RuntimeError(f"Could not save match result in {trace}")
    # A result banner alone does not tell us the stake.
    record = {"result": result, "cube_delta": None, "evidence": "finish.png"}
    (trace / "result.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def describe_action(action: Action) -> str:
    if action is None:
        return "End Turn"
    return f"Play slot {action.slot + 1} in lane {action.lane + 1}"


def card_record(card_id: str | None) -> dict:
    card = CARDS.get(card_id)
    return {"card_id": card_id, "name": CARD_NAMES.get(card_id), "ability": asdict(card.effect) if card else None}


def _ally_record(card: RevealedCard) -> dict:
    record = {"slot": card.slot_index + 1, "track_id": card.track_id, "power": card.power, **card_record(card.card_id)}
    if card.copied_from_track_id is not None:
        record["copied_from_track_id"] = card.copied_from_track_id
    if card.generated_by_location_id is not None:
        record["generated_by_location_id"] = card.generated_by_location_id
    if card.generated_by_card_id is not None:
        record["generated_by_card_id"] = card.generated_by_card_id
    return record


def lane_access_record(lanes: tuple[LaneState, ...]) -> list[dict]:
    rows = []
    for lane in lanes:
        location = LOCATIONS.get(lane.location_id)
        rows.append({
            "lane": lane.lane_id + 1, "detected_cards": lane.my_card_count,
            "capacity": lane.capacity, "blocked": lane.block_reason, "location_id": lane.location_id,
            "location": location.name if location else lane.location_title_read,
            "location_ocr": lane.location_title_read,
            "effect": asdict(location.effect) if location else None,
            "effect_ocr": lane.location_rule_read,
            "card_play_restriction": asdict(lane.card_play_restriction) if lane.card_play_restriction else None,
            "my_cards": [_ally_record(card) for card in lane.my_cards],
            "enemy_cards": [
                {"slot": card.slot_index + 1, "card_id": card.card_id,
                 "name": CARD_NAMES.get(card.card_id), "power": card.power,
                 **({"track_id": card.track_id, "remembered_name": card.remembered_name,
                     "rechecked_badge": card.rechecked_badge} if card.track_id is not None else {})}
                for card in lane.enemy_cards
            ],
        })
    return rows


def location_bonus_records(observation: Observation) -> list[dict]:
    return [
        {**asdict(bonus), "source_lane": bonus.source_lane + 1,
         "target_lanes": [lane + 1 for lane in bonus.target_lanes]}
        for bonus in observation.location_bonuses
    ]


def projection_records(observation: Observation | None) -> dict:
    records = {
        "baxter_projections": [], "devil_dinosaur_projections": [],
        "location_power_projections": [], "sunspot_projections": [], "ironheart_projections": [],
        "spider_woman_projections": [], "shang_chi_projections": [], "zoo_projections": [],
    }
    if observation is None:
        return records
    baseline, choices = action_projections(observation)
    pending_spider = any(p.card_id == "spider_woman" for p in observation.staged)
    pending_shang = any(p.card_id == "shang_chi" for p in observation.staged)
    for play, projection in (*choices.items(), (None, baseline)):
        record = {"slot": play.slot + 1 if play else None, "lane": play.lane + 1 if play else None,
                  "projected_margins": projection.projected_margins}
        if pending_spider or (play and play.card_id == "spider_woman"):
            records["spider_woman_projections"].append({
                **record, "played_power": projection.played_power,
                "reduced_enemy_power": projection.reduced_enemy_power,
                "staged_reductions_by_lane": projection.staged_reductions_by_lane,
            })
        if pending_shang or (play and play.card_id == "shang_chi"):
            records["shang_chi_projections"].append({
                **record, "played_power": projection.played_power,
                "destroyed_enemy_power": projection.destroyed_enemy_power,
                "staged_destroyed_power_by_lane": projection.staged_destroyed_power_by_lane,
            })
        if projection.dinosaur:
            records["devil_dinosaur_projections"].append({**record, **asdict(projection.dinosaur)})
        if projection.zoo:
            records["zoo_projections"].append({
                **record, **asdict(projection.zoo), "bonus_by_lane": projection.zoo.bonus_by_lane,
                "played_power": projection.played_power,
            })
        if projection.sunspot:
            records["sunspot_projections"].append({
                **record, **asdict(projection.sunspot), "played_power": projection.played_power,
            })
        if projection.ironheart:
            buff = projection.ironheart
            records["ironheart_projections"].append({
                **record, "reveals": [{**asdict(r), "lane": r.lane + 1} for r in buff.reveals],
                "guaranteed_bonus_by_lane": buff.guaranteed_bonus_by_lane,
                "expected_bonus_by_lane": buff.expected_bonus_by_lane,
                "outcomes": [asdict(o) for o in buff.outcomes],
            })
        if (projection.location_power_change or projection.staged_location_changes != baseline.staged_location_changes
                or (play is None and any(projection.staged_location_changes))):
            records["location_power_projections"].append({
                **record, "location_id": observation.locations[play.lane] if play else None,
                "power_change": projection.location_power_change, "played_power": projection.played_power,
                "staged_power_changes": projection.staged_location_changes,
            })
        if play is None or projection.margin_change_per_other_lane is None:
            continue
        record["margin_change_per_other_lane"] = projection.margin_change_per_other_lane
        if projection.destroyed_enemy_power:
            record["destroyed_enemy_power"] = projection.destroyed_enemy_power
        if play.card_id == "spider_woman":
            record["reduced_enemy_power"] = projection.reduced_enemy_power
        records["baxter_projections"].append(record)
    return records


def decision_record(
    state: ScreenState, ranked: list[tuple[Action, float]], retry: bool,
    lane_score_reads: list[tuple[LaneScore, ...]] | None = None,
) -> dict:
    observation = state.observation
    assert observation is not None
    action, score = ranked[0]
    offered_plays = [play for play, _ in ranked if play is not None]
    best_play = next(((describe_action(play), value) for play, value in ranked if play is not None), None)
    if retry:
        reason = "retry_end_turn"
    elif action is not None:
        reason = "policy_preferred_play"
    elif offered_plays:
        reason = "policy_preferred_end_turn"
    elif not state.hand:
        reason = "no_cards_detected"
    elif not any(card.playable for card in state.hand):
        reason = "no_playable_badges_detected"
    elif not observation.plays:
        affordable = any(
            card.playable and (card.cost is None or card.cost <= observation.energy) for card in state.hand
        )
        reason = "all_lanes_unavailable" if affordable and state.lanes else "energy_filter_excluded_plays"
    else:
        reason = "all_detected_placements_blocked"

    return {
        "deck": observation.deck,
        "turn": "final" if state.final_turn else state.turn,
        "turn_number": observation.turn_number,
        "remaining_turns": observation.remaining_turns,
        "button_ocr": state.button,
        "energy_read": state.energy_from_ui,
        "energy_used": observation.energy,
        "energy_source": state.energy_source,
        "lane_margins": observation.margins,
        "lane_scores": [
            {"mine": mine, "enemy": enemy, "status": "confirmed" if mine is not None else "uncertain"}
            for mine, enemy in state.lane_scores
        ],
        "lane_score_reads": lane_score_reads or [],
        "location_bonuses": location_bonus_records(observation),
        **projection_records(replace(observation, plays=tuple(offered_plays))),
        "lane_access": lane_access_record(state.lanes),
        "deferred_plays": [
            {"lane": placed.lane + 1, "power_at_placement": placed.power, **card_record(placed.card_id)}
            for placed in observation.deferred
        ],
        "staged_plays": [
            {"order": order, "lane": placed.lane + 1, "slot_at_placement": placed.slot + 1,
             "cost_at_placement": placed.cost, "power_at_placement": placed.power,
             **card_record(placed.card_id)}
            for order, placed in enumerate(observation.staged, start=1)
        ],
        "detected_cards": [
            {
                "slot": card.slot_index + 1,
                **card_record(card.card_id),
                "center_x": round(card.center_norm[0], 3),
                "cost": card.cost,
                "power": card.power,
                "playable_badge": card.playable,
                "location_blocked_lanes": [lane.lane_id + 1 for lane in state.lanes if lane.blocks_card(card)],
                "eligible_lanes": [play.lane + 1 for play in observation.plays if play.slot == card.slot_index],
                "offered_lanes": [play.lane + 1 for play in offered_plays if play.slot == card.slot_index],
                **({"target_lanes": [
                    play.lane + 1 for play in observation.plays
                    if play.slot == card.slot_index and has_high_power_target(observation, play)
                ]} if card.card_id == "shang_chi" else {}),
            }
            for card in state.hand
        ],
        "action": describe_action(action),
        "reason": reason,
        "chosen_q": score,
        "end_turn_q": next(value for play, value in ranked if play is None),
        "best_play": None if best_play is None else {"action": best_play[0], "q": best_play[1]},
    }


def screen_key(state: ScreenState) -> tuple:
    observation = state.observation
    return (
        state.phase, state.turn, state.final_turn, state.result, state.results_open,
        None if observation is None else observation.energy,
        tuple((round(card.center_norm[0], 2), card.playable) for card in state.hand),
    )


def current_window(expected: WindowRect) -> WindowRect:
    active = Cocoa.NSWorkspace.sharedWorkspace().frontmostApplication()
    if active is None or active.processIdentifier() != expected.pid:
        raise RuntimeError("SNAP lost focus. No further input sent.")
    window = find_snap_window()
    if window is None or (window.pid, window.window_id) != (expected.pid, expected.window_id):
        raise RuntimeError("SNAP window changed. Restart play from the current match.")
    return window


def confirm_lane_scores(
    reader: ScreenReader, capturer: ScreenCapturer, window: WindowRect,
    baseline: ScreenState, detailed: ScreenState,
    evidence_frames: list[np.ndarray] | None = None,
) -> tuple[ScreenState, list[tuple[LaneScore, ...]]] | None:
    if not detailed.lane_scores:
        return detailed, []

    assert baseline.observation is not None and detailed.observation is not None
    key = screen_key(baseline)
    reads = [detailed.lane_scores]
    previous_colors = baseline.observation.margins
    for attempt in range(3):
        sleep(0.16)
        if current_window(window) != window:
            return None
        frame = capturer.grab_window(window)
        fresh = reader.read(frame, details=False)
        if screen_key(fresh) != key or fresh.observation is None:
            return None

        latest = reader.read_lane_scores(frame)
        confirmed = tuple(
            current if current == previous and None not in current else (None, None)
            for previous, current in zip(reads[-1], latest)
        )
        reads.append(latest)
        if evidence_frames is not None:
            evidence_frames.append(frame)
        colors = fresh.observation.margins
        margins = tuple(
            mine - enemy if mine is not None and enemy is not None else (color if color == prior_color else 0)
            for (mine, enemy), color, prior_color in zip(confirmed, colors, previous_colors)
        )
        if all(mine is not None for mine, _ in confirmed):
            break
        if attempt == 0:
            print("Lane scores uncertain. Reading another frame.", flush=True)
        previous_colors = colors

    observation = replace(
        detailed.observation, margins=margins,
        location_bonuses=location_bonuses(detailed.observation.locations, confirmed),
    )
    return replace(detailed, observation=observation, lane_scores=confirmed), reads


def lane_evidence(frames: list[np.ndarray], lanes: list[dict]) -> np.ndarray:
    # Rows follow confirmation order. Columns hold own and opponent badges for each lane.
    rows = [[wide_score_crop(frame, lane[side]) for lane in lanes for side in ("my_power", "enemy_power")]
            for frame in frames]
    height = max(badge.shape[0] for row in rows for badge in row)
    width = max(badge.shape[1] for row in rows for badge in row)
    return np.vstack([
        np.hstack([
            cv2.copyMakeBorder(badge, 2, height - badge.shape[0] + 2, 2, width - badge.shape[1] + 2,
                               cv2.BORDER_CONSTANT)
            for badge in row
        ])
        for row in rows
    ])


def assert_input_target(expected: WindowRect, points: tuple[tuple[float, float], ...]) -> None:
    window = current_window(expected)
    if (window.x, window.y, window.width, window.height) != (expected.x, expected.y, expected.width, expected.height):
        raise RuntimeError("SNAP window moved or resized after capture.")
    windows = list_visible_windows()
    for nx, ny in points:
        x, y = expected.to_screen_xy(nx, ny)
        top = next((w for w in windows if w.x <= x < w.x + w.width and w.y <= y < w.y + w.height), None)
        if top is None or top.window_id != expected.window_id:
            raise RuntimeError("Another window covers the input target.")


def queue_screen(image: np.ndarray, ui: dict) -> str:
    """Identify actionable controls separately from the animated news panel."""
    labels = {text.strip().rstrip("!.") for text in read_text(image, scale=1)}
    if any(text == "SEARCHING" or "SEARCHING FOR" in text for text in labels):
        return "searching"
    if "RETREAT" in labels and any("END TURN" in text or "END TURM" in text for text in labels):
        return "in_match"

    def button(box, label):
        area = crop(image, box)
        return any(text.strip().rstrip("!.") == label
                   for scale in (2, 3) for text in read_text(area, scale=scale))

    if TERMINAL.intersection(labels):
        return "next" if "NEXT" in labels or button(ui["results_next_button"], "NEXT") else "results"
    if labels.intersection({"CANCEL", "RETREAT", "COLLECT REWARDS", "NEXT"}):
        return "other"
    if "MAIN" in labels or button(ui.get("main_tab_label", (0.435, 0.955, 0.565, 0.995)), "MAIN"):
        return "play" if button(ui["main_play_button"], "PLAY") else "main"
    # Skip the full-screen OCR dependency when the first turn appears quickly.
    if button(ui["retreat_button"], "RETREAT"):
        turn = read_text(crop(image, ui["end_turn_button"]), scale=3)
        if {"END TURN", "END TURM"}.intersection(turn):
            return "in_match"
    return "other"


def queue_match(capturer: ScreenCapturer, window: WindowRect, ui: dict, wait: int,
                trace_dir: Path | None = None) -> None:
    deadline = monotonic() + wait
    attempts = {"next": 0, "play": 0}
    targets = {"next": "results_next_click", "play": "main_play_click"}
    last_click = float("-inf")
    previous = None
    visible_since = 0.0
    image = None

    while monotonic() < deadline:
        active = current_window(window)
        image = capturer.grab_window(active)
        screen = queue_screen(image, ui)
        now = monotonic()
        if screen != previous:
            print(f"Queue screen: {screen}", flush=True)
            previous = screen
            visible_since = now
        if screen in ("searching", "in_match"):
            if not attempts["play"]:
                raise RuntimeError("Matchmaking or a match was already active before this run.")
            print("Matchmaking confirmed", flush=True)
            return
        # Play becomes visible before the post-match transition accepts clicks.
        # Require fresh, consecutive observations, including for a single retry.
        if screen in targets and not (screen == "next" and attempts["play"]):
            delay = 3.0 if attempts[screen] else 1.5
            if now - visible_since >= 0.8 and now - last_click >= delay:
                if attempts[screen] >= 2:
                    break
                point = tuple(ui[targets[screen]])
                assert_input_target(active, (point,))
                click_norm(active, *point, hold_sec=0.16)
                move_norm(active, 0.50, 0.69)
                attempts[screen] += 1
                last_click = monotonic()
                visible_since = last_click
                print(f"Queue clicked {screen.upper()} ({attempts[screen]}/2)", flush=True)
        sleep(0.3)
    if trace_dir is not None and image is not None:
        cv2.imwrite(str(trace_dir / "queue-timeout.png"), crop(image, (0.0, 0.72, 1.0, 1.0)))
    raise RuntimeError(f"Matchmaking did not start. Last screen: {previous}, "
                       f"NEXT clicks: {attempts['next']}, PLAY clicks: {attempts['play']}.")


@require_vision()
def play_match(
    reader: ScreenReader, policy: Policy, *, execute: bool, timeout: int, wait: int, queue: bool = False,
    trace_dir: Path | None = None,
) -> None:
    missing = []
    if not Quartz.CGPreflightScreenCaptureAccess():
        missing.append("Screen Recording")
    if execute and not Quartz.CGPreflightPostEventAccess():
        missing.append("Accessibility")
    if missing:
        if Quartz.CGSessionCopyCurrentDictionary() is None:
            raise RuntimeError(
                f"No macOS desktop session visible to this process ({', '.join(missing)} unavailable). "
                "Run the command in Terminal on the logged-in desktop. "
                "For one live match, open Play-SNAP.command in Finder."
            )
        raise RuntimeError(f"This process lacks macOS access: {', '.join(missing)}. "
                           "Run from a local terminal with the required permissions.")
    window = find_snap_window()
    if window is None:
        raise RuntimeError("No visible SNAP window in this desktop session. Bring SNAP to the front.")
    if queue:
        window.focus(wait_sec=0.85)
    current_window(window)
    if trace_dir is not None:
        trace_dir.mkdir(parents=True)

    capturer = ScreenCapturer()
    board_memory = BoardMemory(reader)
    decision_number = 0
    submitted_turn = None
    submit_time = None
    submit_attempts = 0
    submit_acknowledged = False
    last_turn = None
    blocked_plays: set[tuple[int, int]] = set()
    staged: list[Play] = []
    previous_key = None
    stable_since = None
    pending_drag = None
    opened_results = False
    deadline = monotonic() + timeout
    stalled_since = monotonic()
    try:
        if queue:
            queue_match(capturer, window, reader.config["ui"], wait, trace_dir)
            stalled_since = monotonic()
        while monotonic() < deadline:
            active = current_window(window)
            image = capturer.grab_window(active)
            state = reader.read(image, details=False)
            key = screen_key(state)
            stable = key == previous_key
            previous_key = key
            now = monotonic()
            if not stable or stable_since is None:
                stable_since = now
            # Opponent thinking time and serial card reveals can both occur
            # after one End Turn. Give them one extra, bounded wait interval.
            stall_limit = 2 * wait if submit_acknowledged and not opened_results else wait
            if now - stalled_since > stall_limit:
                raise RuntimeError(f"No confirmed progress for {stall_limit} seconds. Last button: {state.button!r}")
            if not stable or now - stable_since < 0.75:
                sleep(0.20)
                continue
            if state.phase is GamePhase.GAME_OVER:
                if state.result is not None and (state.results_open or not execute):
                    if execute and trace_dir is not None and decision_number and state.results_open:
                        save_match_result(trace_dir, image, state.result)
                    print(f"Match finished: {state.result}", flush=True)
                    return
                if not execute:
                    print("Match finished. The result is available on the rewards screen.", flush=True)
                    return
                if not opened_results and "COLLECT REWARDS" in state.button:
                    point = tuple(reader.config["ui"]["collect_rewards_click"])
                    assert_input_target(active, (point,))
                    click_norm(active, *point, hold_sec=0.14)
                    opened_results = True
                    stalled_since = now
                    print("Opened match rewards", flush=True)
                sleep(0.25)
                continue
            observation = state.observation
            if observation is None:
                if submitted_turn is not None and submitted_turn == last_turn and state.phase is GamePhase.RESOLVING:
                    submit_acknowledged = True
                sleep(0.25)
                continue
            turn = (state.turn, state.final_turn)
            if last_turn is not None and not state.final_turn and (state.turn or 0) < (last_turn[0] or 0):
                raise RuntimeError("Turn number went backward. Stopped at a possible round or match reset.")
            if turn != last_turn:
                blocked_plays.clear()
                staged.clear()
                last_turn = turn
                pending_drag = None
                stalled_since = now
                submit_attempts = 0
                submit_acknowledged = False
            if turn == submitted_turn:
                if submit_acknowledged or now - submit_time < 3:
                    sleep(0.25)
                    continue
                if submit_attempts >= 2:
                    raise RuntimeError("End Turn stayed active after two clicks. The submission could not be confirmed.")
                print(f"End Turn is still active. Retrying turn {state.turn or 'final'} once.", flush=True)
            if pending_drag is not None:
                action, before_key, before_energy, before_cards, sent_at = pending_drag
                if observation.energy < before_energy or len(state.hand) < before_cards:
                    if blocked_plays:
                        if len(state.hand) != before_cards - 1:
                            if now - sent_at < 3:
                                sleep(0.20)
                                continue
                            raise RuntimeError("Could not match blocked card slots after the hand changed.")
                        # SNAP closes the gap left by the played card while keeping hand order.
                        blocked_plays = {
                            (slot - (slot > action.slot), lane) for slot, lane in blocked_plays if slot != action.slot
                        }
                    print(f"Placement confirmed: {describe_action(action)}", flush=True)
                    staged.append(action)
                    stalled_since = now
                    pending_drag = None
                elif now - sent_at < 3:
                    sleep(0.20)
                    continue
                elif observation.energy != before_energy or len(state.hand) != before_cards or any(
                    abs(before[0] - after[0]) > 0.03 for before, after in zip(before_key[-1], key[-1])
                ):
                    raise RuntimeError("Board changed after drag, but placement could not be confirmed.")
                else:
                    print(f"Placement not confirmed: {describe_action(action)}", flush=True)
                    blocked_plays.add((action.slot, action.lane))
                    pending_drag = None

            final_turn_hint = None
            if state.final_turn and submitted_turn is not None and submitted_turn[0] is not None:
                final_turn_hint = submitted_turn[0] + 1
            detailed = reader.read(image, final_turn_hint=final_turn_hint)
            if screen_key(detailed) != key or detailed.observation is None:
                raise RuntimeError("OCR could not confirm the current turn and hand.")
            score_frames = [image] if trace_dir is not None and detailed.lane_scores else None
            verified = confirm_lane_scores(reader, capturer, active, state, detailed, score_frames)
            if verified is None:
                previous_key = None
                continue
            detailed, lane_score_reads = verified
            assert detailed.observation is not None
            revealed_allies = sum(
                max(0, lane.my_card_count - sum(play.lane == lane.lane_id for play in staged))
                for lane in detailed.lanes
            )
            detailed = replace(detailed, observation=replace(
                detailed.observation, staged=tuple(staged), revealed_allies=revealed_allies,
            ))
            detailed = board_memory.update(detailed, image)
            candidates = () if turn == submitted_turn else tuple(
                p for p in detailed.observation.plays if (p.slot, p.lane) not in blocked_plays
            )
            decision_state = replace(detailed.observation, plays=candidates)
            plan = None
            if decision_state.deck == "kazar":
                ranked, plan = policy.rank_with_plan(decision_state)
            else:
                ranked = policy.rank(decision_state)
            action, score = ranked[0]
            turn_label = "final" if state.final_turn else str(state.turn)
            print(f"Turn {turn_label}, energy {observation.energy}: {describe_action(action)} (Q={score:.3f})", flush=True)
            decision_number += 1
            record = decision_record(detailed, ranked, turn == submitted_turn, lane_score_reads)
            if plan is not None:
                record["kazar_plan"] = plan
                record["reason"] = "kazar_turn_plan"
            record["decision"] = decision_number
            record["blocked_card_lane_pairs"] = [
                {"slot": slot + 1, "lane": lane + 1} for slot, lane in sorted(blocked_plays)
            ]
            if trace_dir is not None:
                # Save the hand and controls from the same frame that fed this decision.
                evidence_path = trace_dir / f"decision-{decision_number:03}.png"
                hand_top = max(0, reader.config["hand"]["band"][1] - 0.04)
                if not cv2.imwrite(str(evidence_path), crop(image, (0, hand_top, 1, 1))):
                    raise RuntimeError(f"Could not save decision evidence at {evidence_path}")
                record["evidence"] = evidence_path.name
                if detailed.lanes:
                    lane_configs = reader.config["lanes"]
                    board_box = (
                        min(lane["my_cards_area"][0] for lane in lane_configs) - 0.02,
                        min(lane["location_card"][1] for lane in lane_configs),
                        max(lane["my_cards_area"][2] for lane in lane_configs) + 0.02,
                        reader.config["hand"]["band"][1],
                    )
                    board_path = trace_dir / f"decision-{decision_number:03}-board.png"
                    if not cv2.imwrite(str(board_path), crop(image, board_box)):
                        raise RuntimeError(f"Could not save board evidence at {board_path}")
                    record["lane_access_evidence"] = board_path.name
                    areas = [lane["enemy_cards_area"] for lane in lane_configs if "enemy_cards_area" in lane]
                    if reader.opponent_board is not None and areas:
                        enemy_box = (
                            min(area[0] for area in areas), min(area[1] for area in areas),
                            max(area[2] for area in areas), max(area[3] for area in areas),
                        )
                        enemy_path = trace_dir / f"decision-{decision_number:03}-opponent.png"
                        if not cv2.imwrite(str(enemy_path), crop(image, enemy_box)):
                            raise RuntimeError(f"Could not save opponent evidence at {enemy_path}")
                        record["opponent_cards_evidence"] = enemy_path.name
                if score_frames is not None:
                    score_path = trace_dir / f"decision-{decision_number:03}-lanes.png"
                    if not cv2.imwrite(str(score_path), lane_evidence(score_frames, reader.config["lanes"])):
                        raise RuntimeError(f"Could not save score evidence at {score_path}")
                    record["lane_score_evidence"] = score_path.name
                with (trace_dir / "decisions.jsonl").open("a", encoding="utf-8") as trace:
                    trace.write(json.dumps(record) + "\n")
            print(f"Decision {json.dumps(record)}", flush=True)
            if not execute:
                return
            if action is None:
                point = tuple(reader.config["ui"]["end_turn_click"])
                assert_input_target(active, (point,))
                click_norm(active, *point)
                move_norm(active, 0.50, 0.69)
                submitted_turn = turn
                submit_attempts += 1
                submit_time = monotonic()
                stalled_since = submit_time
            else:
                card = state.hand[action.slot]
                point = tuple(reader.config["lanes"][action.lane]["drop_point"])
                assert_input_target(active, (card.center_norm, point))
                smooth_drag_norm(active, *card.center_norm, *point)
                pending_drag = (action, key, observation.energy, len(state.hand), monotonic())
            previous_key = None
            sleep(0.25)
        raise RuntimeError(f"Match did not finish within {timeout} seconds.")
    finally:
        capturer.close()
