from __future__ import annotations

from dataclasses import dataclass
import re

import cv2
import numpy as np

from src.core.effects import LOCATION_CARD_RESTRICTIONS, LOCATIONS, location_bonuses, name_key
from src.core.policy import Observation, Play
from src.core.state import GamePhase, HandCard, HeldCard, LaneState
from src.vision.badges import BadgeTemplates, energy_pair, gold_power_ink, green_power_ink, has_white_power_ink
from src.vision.card_identity import CardIdentity, read_card_name
from src.vision.ocr import end_turn_text, location_text, read_text, retreat_text
from src.vision.opponent_board import OpponentBoardReader


def crop(image: np.ndarray, box: list[float] | tuple[float, ...]) -> np.ndarray:
    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    return image[round(y1 * height):round(y2 * height), round(x1 * width):round(x2 * width)]


def board_image(image: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    if width == 631:
        return image
    return cv2.resize(image, (631, round(height * 631 / width)), interpolation=cv2.INTER_AREA)


def number(image: np.ndarray, low: int, high: int, scale: int = 3) -> int | None:
    for line in read_text(image, scale):
        if re.fullmatch(r"-?[0-9]{1,3}", line) and low <= int(line) <= high:
            return int(line)
    return None


def badge_scores(mask: np.ndarray, radius: int) -> np.ndarray:
    border = radius + 3
    y, x = np.ogrid[-border:border + 1, -border:border + 1]
    distance = np.hypot(x, y)
    disk = distance <= radius
    ring = (distance > radius + 1) & (distance <= radius + 3)
    kernel = disk / disk.sum() - 0.55 * ring / ring.sum()
    return cv2.filter2D(mask.astype(np.float32) / 255, -1, kernel.astype(np.float32))


def badge_peaks(scores: np.ndarray, radius: int, threshold: float) -> list[tuple[float, int, int]]:
    diameter = radius * 2 + 1
    maxima = scores == cv2.dilate(scores, np.ones((diameter, diameter), dtype=np.uint8))
    return sorted(
        ((float(scores[y, x]), int(x), int(y)) for y, x in zip(*np.where(maxima & (scores > threshold)))),
        reverse=True,
    )


def read_hand(
    image: np.ndarray, config: dict, *, read_numbers: bool, templates: BadgeTemplates | None = None,
) -> tuple[HandCard, ...]:
    # Analyze badges at a fixed resolution so Retina captures use the same filters.
    if image.shape[1] != 631:
        scale = 631 / image.shape[1]
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        image = cv2.resize(image, (631, round(image.shape[0] * scale)), interpolation=interpolation)
    height, width = image.shape[:2]
    left, top, right, bottom = config["hand"]["band"]
    x0, y0 = round(left * width), round(top * height)
    badge_band = crop(image, (left, top, right, min(bottom, top + 0.074)))
    if badge_band.size == 0:
        return ()
    hsv = cv2.cvtColor(badge_band, cv2.COLOR_BGR2HSV)
    # Both blue and dimmed Cost badges locate cards. Playability is read after locating the full hand.
    blue = cv2.inRange(hsv, (109, 123, 212), (123, 255, 255))
    dim_blue = cv2.inRange(hsv, (114, 65, 85), (125, 155, 120))
    cost_mask = cv2.bitwise_or(blue, dim_blue)
    cost_scores = np.maximum(badge_scores(cost_mask, 5), badge_scores(cost_mask, 7))

    def cost_peak_score(peak: tuple[float, int, int]) -> float:
        # A blue glow can score just above the badge. Break near ties in favor
        # of a center containing white, green or red ink.
        score, x, y = peak
        center = badge_band[max(0, y - 2):y + 3, max(0, x - 2):x + 3, 1:]
        return score if np.count_nonzero(center > 100) >= 3 else score * 0.98

    centers: list[tuple[int, int]] = []
    peaks = [
        (score, x, y) for score, x, y in badge_peaks(cost_scores, 8, 0.30)
        if 0.135 * width <= x0 + x <= 0.84 * width and 8 <= y < cost_mask.shape[0] - 8
    ]
    for score, x, y in sorted(peaks, key=cost_peak_score, reverse=True):
        if score > 0.32 and all(abs(x - cx) > width * 0.060 for cx, _ in centers):
            centers.append((x, y))
    centers.sort()
    if not 1 <= len(centers) <= 7:
        return ()

    gaps = [rx - lx for (lx, _), (rx, _) in zip(centers, centers[1:]) if rx - lx < width * 0.18]
    gap = float(np.median(gaps)) if gaps else width * 0.144
    # A crowded Cost badge can be faint. Only accept a weaker peak if it
    # fills a double gap in an otherwise evenly spaced full hand.
    if len(centers) == 6 and len(gaps) == 4 and all(abs(g - gap) <= 6 for g in gaps):
        (lx, ly), (rx, ry) = max(zip(centers, centers[1:]), key=lambda pair: pair[1][0] - pair[0][0])
        if abs(rx - lx - 2 * gap) <= 6:
            for _, x, y in peaks:
                if abs(x - (lx + rx) / 2) <= 6 and abs(y - (ly + ry) / 2) <= 6:
                    centers.append((x, y))
                    centers.sort()
                    break
    badge_spacing = float(np.clip(gap * 0.75, width * 0.060, width * 0.115))
    radius = round(np.clip(gap * 0.108, 6, 10))
    orange = cv2.inRange(hsv, (4, 125, 190), (22, 255, 255))
    dim_orange = cv2.inRange(hsv, (0, 32, 51), (12, 100, 85))
    power_mask = cv2.bitwise_or(orange, dim_orange)
    power_scores = np.maximum(badge_scores(power_mask, 5), badge_scores(power_mask, 7))
    cards = []
    for slot, (x, y) in enumerate(centers):
        cx, cy = badge_center(cost_mask, x, y, radius)
        top_y, bottom_y = max(0, cy - radius), cy + radius + 1
        left_x, right_x = cx - radius, cx + radius + 1
        active = cv2.countNonZero(blue[top_y:bottom_y, left_x:right_x])
        inactive = cv2.countNonZero(dim_blue[top_y:bottom_y, left_x:right_x])
        playable = active > inactive

        expected_x = round(cx + badge_spacing)
        search_x = max(0, expected_x - 12)
        peak = power_scores[top_y:bottom_y, search_x:expected_x + 13]
        px, py = expected_x, cy
        if peak.size:
            dy, dx = np.unravel_index(peak.argmax(), peak.shape)
            # In a fanned hand the Power badge tilts up on the left and
            # down on the right. Orange art on the opposite side can win narrowly.
            left_half = x0 + expected_x < width / 2
            offset = top_y + int(dy) - cy
            if (offset if left_half else -offset) > radius / 2:
                start, stop = (0, cy - top_y + 1) if left_half else (cy - top_y, len(peak))
                aligned = peak[start:stop]
                ay, ax = np.unravel_index(aligned.argmax(), aligned.shape)
                if aligned[ay, ax] >= max(0.32, 0.9 * peak[dy, dx]):
                    dy, dx = start + ay, ax
            if peak[dy, dx] >= 0.32:
                px, py = badge_center(power_mask, search_x + int(dx), top_y + int(dy), radius)
        cards.append(hand_card(image, slot, x0 + cx, y0 + cy, x0 + px, y0 + py, radius, playable,
                               read_numbers, templates))
    return tuple(cards)


def badge_center(mask: np.ndarray, x: int, y: int, radius: int) -> tuple[int, int]:
    left, top = max(0, x - radius - 4), max(0, y - radius - 2)
    area = mask[top:y + radius + 3, left:x + radius + 5]
    ys, xs = np.nonzero(area)
    if not len(xs):
        return x, y
    return left + round(float(xs.mean())), top + round(float(ys.mean()))


def hand_card(image: np.ndarray, slot: int, cx: float, cy: float, px: float, py: float, radius: int,
              playable: bool, read_numbers: bool, templates: BadgeTemplates | None) -> HandCard:
    height, width = image.shape[:2]
    left_x, right_x = cx / width, px / width
    card_top = py / height
    center = ((left_x + right_x) / 2, min(card_top + 0.048, 0.866))
    bbox = (max(0, left_x - 0.014), card_top - 0.01, min(1, right_x + 0.014), min(0.9, card_top + 0.106))
    cost = power = None
    if read_numbers:
        cost = badge_number(image, cx, cy, radius, "cost", 0, 10, templates, use_ocr=playable)
        power = badge_number(image, px, py, radius, "power", -9, 40, templates, use_ocr=playable)
    return HandCard(slot, center, bbox, playable, cost, power)


def badge_number(image: np.ndarray, x: float, y: float, radius: int, name: str, low: int, high: int,
                 templates: BadgeTemplates | None, *, use_ocr: bool = True) -> int | None:
    h, w = image.shape[:2]
    x, y = round(x), round(y)
    margin = radius + 2
    badge = image[max(0, y - margin):min(h, y + margin + 1), max(0, x - margin):min(w, x + margin + 1)]
    if templates is not None:
        # Tilted hands can put the baseline below the usual square. Keep the
        # horizontal padding small to avoid the next card's Cost badge.
        wider = None
        dx, dy = margin + 2, margin + 6
        if name == "power" and templates.lane_digits is not None and dy <= y < h - dy and dx <= x < w - dx:
            wider = image[y - dy:y + dy + 1, x - dx:x + dx + 1]
        value = templates.read(badge, name, wider=wider)
        if value is not None:
            return value
        # A cropped OCR retry can turn a partially covered 20 into a confident 0.
        if use_ocr and name == "power" and templates.lane_digits is not None and badge.size:
            shield = badge if wider is None else wider
            if (gold_power_ink(shield, allow_partial=True) is not None or green_power_ink(shield) is not None
                    or has_white_power_ink(shield)):
                return None
    return number(badge, low, high, scale=4) if use_ocr else None


LaneScore = tuple[int | None, int | None]


def wide_score_crop(image: np.ndarray, box: list[float]) -> np.ndarray:
    left, top, right, bottom = box
    return crop(image, (max(0, left - 0.005), top, min(1, right + 0.005), bottom))


LOCATION_NAMES = {name_key(location.name): key for key, location in LOCATIONS.items()}
LOCATION_NAMES.update({
    "THEBIGHAUSE": "the_big_house",
    "SPACETHRONE": "the_space_throne",
    "PANAPTICHRON": "panoptichron",
    "MONSTERMETRAPALIS": "monster_metropolis",
})


def location_identity(lines: list[str]) -> tuple[str | None, str | None, str | None]:
    words = [line for line in lines if name_key(line) and not name_key(line).isdigit()]
    if not words:
        return None, None, None
    title = words[0]
    rule = " ".join(words[1:])
    key = name_key(title)
    location_id = LOCATION_NAMES.get(key)
    rule_key = name_key(rule)
    if key == "DIMBO" and re.fullmatch(r"THEREISATUR[NH]7THISGAME", rule_key):
        location_id = "limbo"
    if key == "DATKDIMENSION" and rule_key.endswith("EVEALEDUNTILTHEGAMEENDS"):
        location_id = "dark_dimension"
    if key == "KYLA" and "PLAYCARDSHEREAFTERTURN4" in rule_key:
        location_id = "kyln"
    if key == "SINISTERLAND" and "COPYANOTHERLOCATION" in rule_key:
        location_id = "sinister_london"
    # A misread Compound would close two other lanes. Require the turn
    # and the complete placement rule before accepting a noisy title.
    if key in {"AVENGERSCAMPAUND", "AVENGERSCOMPAUND", "AVENGERSCAMPOUND"} and re.fullmatch(
        r"ONTU(?:RN|RO|MN)5W?ALLCARDSMUSTBEPLAYEDHERE", rule_key
    ):
        location_id = "avengers_compound"
    if key in {"MINIATURIZEDLAH", "MINIATURTZEDLAB", "MINTATURIZEDLAB"} and re.fullmatch(
        r"ONTURNS34L?AND5NOCARDSCANBEADDEDHERE", rule_key
    ):
        location_id = "miniaturized_lab"
    # Require the destination as well as the noisy title. Sinister London
    # starts with the same rule but sends its copy to another location.
    if key in {"ELONINGVATS", "GLONINGVATS", "HLONINGVATS"} and re.fullmatch(
        r"A[FT]TERYOUPLAYACARDHEREADDACOPYTOYOURHAND", rule_key
    ):
        location_id = "cloning_vats"
    if key in {"THIEWISKELIAN", "THEWISKELIAN"} and rule_key == "FILLEACHPLAYERSHANDWITHRANDOMCARDS":
        location_id = "the_triskelion"
    if key == "SAVAGELAAD" and rule_key == "ADDTWORAPTORSONEACHSIDEOFTHISLOCATION":
        location_id = "savage_land"
    if key == "BAXTARBUILDING" and re.search(r"\+\s*4\b", rule) and re.fullmatch(
        r"WH[OD]EVERISWINNINGTHISLOCATIONGETS4POWERA[TR]THEOTHERS", rule_key
    ):
        location_id = "baxter_building"
    return location_id, title, rule or None


def location_restrictions(lines: list[str], turn: int | None) -> tuple[int, bool]:
    normalized = [re.sub(r"[^A-Z0-9]+", " ", line.replace("'", "").replace("’", "")).strip() for line in lines]
    words = [line for line in normalized if line]
    while words and words[0].isdigit():
        words.pop(0)
    if not words:
        return 4, False

    title = words[0]
    description = " ".join(words[1:])
    capacity = 1 if title in {"THE SPACE THRONE", "SPACE THRONE"} else 4
    denial = r"(?:YOU (?:CANT|CAN NOT|CANNOT) PLAY CARDS HERE|CARDS (?:CANT|CAN NOT|CANNOT) BE PLAYED HERE|NO CARDS CAN BE PLAYED HERE)"
    if title in {"FLOODED", "SANCTUM SANCTORUM"} and re.fullmatch(denial, description):
        return capacity, True
    if turn in (3, 4, 5) and location_identity(lines)[0] == "miniaturized_lab":
        return capacity, True

    after_turn = re.fullmatch(fr"{denial} AFTER TURN ([1-9])", description)
    on_turn = re.fullmatch(fr"ON TURN ([1-9]) {denial}", description)
    locked = turn is not None and (
        (after_turn is not None and turn > int(after_turn[1]))
        or (on_turn is not None and turn == int(on_turn[1]))
    )
    return capacity, locked


def board_occupancy(
    image: np.ndarray, card_badges: np.ndarray, slots: list[list[float]],
) -> tuple[int, tuple[int, ...]]:
    count = 0
    visible = []
    for slot, (cx, cy) in enumerate(slots):
        body = crop(image, (cx - 0.032, cy - 0.025, cx + 0.032, cy + 0.025))
        if not body.size:
            continue
        # An orange highlight above an empty slot can come from the card in the previous row.
        edges = cv2.Canny(cv2.cvtColor(body, cv2.COLOR_BGR2GRAY), 45, 100)
        if cv2.countNonZero(edges) / edges.size < 0.20:
            continue

        badge = crop(card_badges, (cx + 0.023, cy - 0.049, cx + 0.061, cy - 0.021))
        if badge.size and badge.max() >= 0.52:
            count += 1
            visible.append(slot)
            continue

        # The standard blue SNAP back covers the slot even before the card has a visible power badge.
        hsv = cv2.cvtColor(body, cv2.COLOR_BGR2HSV)
        blue = cv2.inRange(hsv, (102, 120, 120), (155, 255, 255))
        pale = cv2.inRange(hsv, (0, 0, 185), (179, 94, 255))
        if cv2.countNonZero(blue) / blue.size > 0.42 and cv2.countNonZero(pale) / pale.size > 0.18:
            count += 1
    return count, tuple(visible)


def board_card_count(image: np.ndarray, card_badges: np.ndarray, slots: list[list[float]]) -> int:
    return board_occupancy(image, card_badges, slots)[0]


def lane_color_margin(image: np.ndarray, lane: dict) -> int:
    mine, theirs = (crop(image, lane[key]) for key in ("my_power", "enemy_power"))
    # The brighter orange badge identifies the side ahead when the digits are unreadable.
    def orange_fraction(badge: np.ndarray) -> float:
        if badge.size == 0:
            return 0.0
        hsv = cv2.cvtColor(badge, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, (4, 125, 130), (32, 255, 255))
        return cv2.countNonZero(mask) / mask.size

    difference = orange_fraction(mine) - orange_fraction(theirs)
    return 4 if difference > 0.08 else -4 if difference < -0.08 else 0


@dataclass(frozen=True)
class ScreenState:
    phase: GamePhase
    button: tuple[str, ...]
    turn: int | None = None
    max_turn: int | None = None
    observation: Observation | None = None
    hand: tuple[HandCard, ...] = ()
    result: str | None = None
    final_turn: bool = False
    results_open: bool = False
    energy_from_ui: int | None = None
    energy_source: str | None = None
    lane_scores: tuple[LaneScore, ...] = ()
    lanes: tuple[LaneState, ...] = ()


TERMINAL = {"VICTORY", "DEFEAT", "DEFEATED", "TIE", "DRAW", "ESCAPED", "RETREATED", "ROUND WON", "ROUND LOST"}


class ScreenReader:
    def __init__(self, config: dict, templates: BadgeTemplates | None = None,
                 card_identity: CardIdentity | None = None, opponent_board: OpponentBoardReader | None = None,
                 *, deck: str | None = None) -> None:
        self.config = config
        self.templates = templates
        self.card_identity = card_identity
        self.opponent_board = opponent_board
        self.deck = deck

    def identify_hand(self, image: np.ndarray, hand: tuple[HandCard, ...]) -> None:
        for card in hand:
            if self.card_identity is not None:
                card.card_id = self.card_identity.read(image, card)
            if card.card_id is None:
                left, top, right, bottom = card.bbox_norm
                nameplate = crop(
                    image, (max(0, left - 0.009), top + 0.085, min(1, right + 0.010), min(0.91, bottom + 0.035)),
                )
                card.card_id = read_card_name(read_text(nameplate, scale=2))
                if card.card_id is None:
                    # A tilted card can place its name above the normal nameplate crop.
                    raised_nameplate = crop(
                        image, (max(0, left - 0.010), top + 0.061, min(1, right + 0.013), min(0.90, bottom + 0.025)),
                    )
                    card.card_id = read_card_name(read_text(raised_nameplate, scale=3))

    def read_lane_scores(self, image: np.ndarray) -> tuple[LaneScore, ...]:
        templates = self.templates
        if templates is None:
            return ((None, None),) * len(self.config["lanes"])

        def score(box: list[float]) -> int | None:
            return templates.read_lane_score(crop(image, box), wider=wide_score_crop(image, box))

        return tuple((score(lane["my_power"]), score(lane["enemy_power"])) for lane in self.config["lanes"])

    def read_lane_access(self, image: np.ndarray, turn: int | None) -> tuple[LaneState, ...]:
        image = board_image(image)
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        orange = cv2.inRange(hsv, (3, 118, 153), (27, 255, 255))
        card_badges = np.maximum(badge_scores(orange, 4), badge_scores(orange, 6))
        result = []
        for index, lane in enumerate(self.config["lanes"]):
            left, top, right, bottom = lane["location_card"]
            panel = crop(image, (left, top + 0.018, right, bottom - 0.030))
            lines = read_text(panel, scale=3, fallback=location_text)
            capacity, locked = location_restrictions(lines, turn)
            location_id, title, rule = location_identity(lines)
            count, visible = board_occupancy(image, card_badges, lane.get("my_card_slots", []))
            enemy_cards = (
                self.opponent_board.read_lane(image, hsv, lane.get("enemy_card_slots", []), read_text)
                if self.opponent_board is not None else ()
            )
            result.append(LaneState(
                index, my_card_count=count, visible_ally_slots=visible, locked=locked, capacity=capacity,
                location_id=location_id, location_title_read=title, location_rule_read=rule,
                card_play_restriction=LOCATION_CARD_RESTRICTIONS.get(location_id),
                enemy_card_count=len(enemy_cards), enemy_cards=enemy_cards,
            ))
        # A full Compound still rules out playing elsewhere. Recompute on
        # every frame so a replacement location or a new turn lifts the lock.
        if turn == LOCATIONS["avengers_compound"].effect.limit and any(
            lane.location_id == "avengers_compound" for lane in result
        ):
            for lane in result:
                if lane.location_id != "avengers_compound":
                    lane.locked = True
        return tuple(result)

    def read(self, image: np.ndarray, *, details: bool = True, final_turn_hint: int | None = None) -> ScreenState:
        ui = self.config["ui"]
        button_image = crop(image, ui["end_turn_button"])
        button = tuple(read_text(button_image, scale=3, fallback=end_turn_text))
        end_turn_labels = {"END TURN", "END TURM"}
        if not end_turn_labels.intersection(button):
            button = tuple(read_text(button_image, scale=2, fallback=end_turn_text))
        if not end_turn_labels.intersection(button):
            center = read_text(crop(image, (0.06, 0.14, 0.94, 0.80)))
            result = next((line.rstrip(".!") for line in center if line.rstrip(".!") in TERMINAL), None)
            phase = GamePhase.GAME_OVER if result or "COLLECT REWARDS" in button else GamePhase.RESOLVING
            results_open = bool(result and "NEXT" in read_text(crop(image, ui["results_next_button"])))
            return ScreenState(phase, button, result=result, results_open=results_open)

        label = crop(image, ui["end_turn_label"])
        hsv = cv2.cvtColor(label, cv2.COLOR_BGR2HSV)
        bright_text = cv2.inRange(hsv, (0, 0, 200), (179, 110, 255))
        if cv2.countNonZero(bright_text) / bright_text.size < 0.08:
            return ScreenState(GamePhase.RESOLVING, button)

        retreat = read_text(crop(image, ui["retreat_button"]), scale=3, fallback=retreat_text)
        if "RETREAT" not in retreat:
            return ScreenState(GamePhase.UNKNOWN, button)

        turn = max_turn = None
        final_turn = "FINAL TURN" in button
        turn_lines = button
        if not final_turn and not any("/" in line for line in button):
            turn_lines += tuple(read_text(crop(image, ui["turn_text"]), scale=3))
            if not any("/" in line for line in turn_lines):
                turn_lines += tuple(read_text(button_image, scale=1, fallback=end_turn_text))
        for line in turn_lines:
            match = re.search(r"(?<!\d)([1-9])\s*/\s*([1-9BВ])(?!\w)", line)
            if match:
                turn = int(match[1])
                max_turn = 6 if match[2] in {"B", "В"} else int(match[2])
                # OCR can confuse the small denominator with 5 or 8. Only
                # correct it when the full visual fraction agrees on the turn.
                visual = end_turn_text(button_image)
                if len(visual) == 2 and visual[1].startswith(f"{turn}/"):
                    max_turn = int(visual[1].split("/")[1])
                if turn <= max_turn:
                    break
                turn = max_turn = None

        energy_box = crop(image, ui["energy_digit"])
        left, top, right, bottom = ui["energy_digit"]
        padding = (right - left) / 4
        wide = crop(image, (max(0, left - padding), top, min(1, right + padding), bottom))
        energy = self.templates.read(energy_box, "energy", wider=wide) if self.templates else None
        energy_source = "badge_template"
        if energy is None:
            low = 10 if energy_pair(wide) else 0
            if low:
                energy_box = wide
            energy = number(energy_box, low, 30, scale=1)
            energy_source = "vision_ocr_1x"
            if energy is None:
                energy = number(energy_box, low, 30, scale=3)
                energy_source = "vision_ocr_3x"
        energy_from_ui = energy
        if energy is None or (turn is None and not final_turn):
            return ScreenState(
                GamePhase.UNKNOWN, button, turn, max_turn, final_turn=final_turn,
                energy_from_ui=energy_from_ui, energy_source=None if energy is None else energy_source,
            )

        hand = read_hand(image, self.config, read_numbers=details, templates=self.templates)
        if details:
            self.identify_hand(image, hand)
        margins = tuple(lane_color_margin(image, lane) for lane in self.config["lanes"])
        lane_scores = self.read_lane_scores(image) if details else ()
        if lane_scores:
            margins = tuple(
                mine - enemy if mine is not None and enemy is not None else color_margin
                for (mine, enemy), color_margin in zip(lane_scores, margins)
            )
        current_turn = final_turn_hint if turn is None and final_turn else turn
        lanes = self.read_lane_access(image, current_turn) if details else ()
        available_lanes = [lane.lane_id for lane in lanes if lane.block_reason is None] if details else range(len(margins))
        plays = tuple(
            Play(card.slot_index, lane, card.cost, card.power, card.card_id) for card in hand
            if card.playable and (card.cost is None or card.cost <= energy)
            for lane in available_lanes if not lanes or not lanes[lane].blocks_card(card)
        )
        remaining = 1 if final_turn else max_turn - turn + 1
        locations = tuple(lane.location_id for lane in lanes) if lanes else (None, None, None)
        state = Observation(
            energy, remaining, margins, plays, hand_size=len(hand),
            deck=self.deck, turn_number=current_turn,
            hand_cards=tuple(HeldCard(c.card_id, c.cost) for c in hand) if details else (),
            locations=locations, location_bonuses=location_bonuses(locations, lane_scores),
            revealed_allies=sum(lane.my_card_count for lane in lanes),
            occupied_by_lane=tuple(lane.my_card_count for lane in lanes) if lanes else None,
            enemy_cards=tuple(lane.enemy_cards for lane in lanes) if lanes else ((), (), ()),
        )
        return ScreenState(
            GamePhase.MY_TURN, button, turn, max_turn, state, hand, final_turn=final_turn,
            energy_from_ui=energy_from_ui, energy_source=energy_source, lane_scores=lane_scores, lanes=lanes,
        )
