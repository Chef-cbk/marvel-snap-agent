from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import numpy as np
import yaml


def draw_box(
    img: np.ndarray,
    roi: list[float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        img,
        label,
        (x1 + 2, max(y1 - 4, 14)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def draw_point(
    img: np.ndarray,
    pt: list[float],
    label: str,
    color: tuple[int, int, int],
) -> None:
    h, w = img.shape[:2]
    cx, cy = int(pt[0] * w), int(pt[1] * h)
    cv2.drawMarker(img, (cx, cy), color, cv2.MARKER_CROSS, 16, 2)
    cv2.putText(
        img,
        label,
        (cx + 8, cy - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        color,
        1,
        cv2.LINE_AA,
    )


def render_overlay(img: np.ndarray, cfg: dict) -> np.ndarray:
    out = img.copy()

    # UI boxes (Cyan)
    ui = cfg["ui"]
    for key in ("energy", "end_turn_button", "turn_text", "retreat_button", "snap_cube"):
        draw_box(out, ui[key], key, (255, 255, 0))
    draw_point(out, ui["end_turn_click"], "end_click", (0, 255, 255))

    # Lanes (Green = My Power / Drop, Red = Enemy Power, Blue = Cards Area)
    for lane in cfg["lanes"]:
        lid = lane["id"]
        draw_box(out, lane["enemy_power"], f"L{lid}_enemy", (0, 80, 255))
        draw_box(out, lane["my_power"], f"L{lid}_my", (0, 255, 0))
        draw_box(out, lane["my_cards_area"], f"L{lid}_my_cards", (255, 180, 0))
        draw_point(out, lane["drop_point"], f"drop_L{lid}", (0, 255, 0))

    # Hand band (Magenta) + sample 4-card drag points
    hand = cfg["hand"]
    draw_box(out, hand["band"], "hand_band", (255, 0, 255))
    drag_y = hand["drag_y"]
    for idx, cx in enumerate(hand["slot_centers_by_count"][4]):
        draw_point(out, [cx, drag_y], f"C{idx}", (255, 0, 255))

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="วาดกรอบ ROI จาก config/rois.yaml ทับภาพเกมเพื่อตรวจสอบความแม่นยำ")
    parser.add_argument("--image", default="assets/debug_captures/snap_raw.png", help="พาธภาพต้นฉบับ")
    parser.add_argument("--config", default="config/rois.yaml", help="พาธไฟล์ rois.yaml")
    parser.add_argument("--out", default="assets/debug_captures/snap_rois_preview.png", help="พาธภาพผลลัพธ์")
    args = parser.parse_args()

    img = cv2.imread(args.image)
    if img is None:
        raise FileNotFoundError(f"ไม่พบไฟล์ภาพ: {args.image}")

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preview = render_overlay(img, cfg)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), preview)
    print(f"บันทึกภาพตรวจกรอบ ROI แล้วที่: {out_path}")


if __name__ == "__main__":
    main()
