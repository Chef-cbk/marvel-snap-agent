from __future__ import annotations

import argparse
from pathlib import Path
import time
import cv2
import numpy as np
import yaml

from src.control.mouse_macos import smooth_drag_norm
from src.core.window import find_snap_window, list_visible_windows
from src.vision.capture import ScreenCapturer
from src.vision.hand_detector import detect_hand_cards


def draw_normalized_grid(img: np.ndarray) -> np.ndarray:
    """วาดเส้นกริด 0.1–0.9 ทับภาพ เพื่อใช้อ่านพิกัด ROI จริงสำหรับ rois.yaml"""
    out = img.copy()
    h, w = out.shape[:2]
    for i in range(1, 10):
        ratio = i / 10.0
        x = int(w * ratio)
        y = int(h * ratio)
        cv2.line(out, (x, 0), (x, h), (0, 255, 255), 1)
        cv2.line(out, (0, y), (w, y), (0, 255, 255), 1)
        cv2.putText(out, f"{ratio:.1f}", (x + 4, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(out, f"{ratio:.1f}", (8, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return out


def draw_hand_debug(img: np.ndarray, cards: list) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for c in cards:
        x1, y1, x2, y2 = [int(v) for v in (c.bbox_norm[0] * w, c.bbox_norm[1] * h, c.bbox_norm[2] * w, c.bbox_norm[3] * h)]
        cx, cy = int(c.center_norm[0] * w), int(c.center_norm[1] * h)
        color = (0, 255, 0) if c.playable else (0, 0, 255)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.drawMarker(out, (cx, cy), color, cv2.MARKER_CROSS, 18, 2)
        label = f"S{c.slot_index}: {'PLAY' if c.playable else 'LOCK'}"
        cv2.putText(out, label, (x1, max(y1 - 6, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Marvel Snap macOS Smoke Test")
    parser.add_argument("--list-windows", action="store_true", help="แสดงรายชื่อหน้าต่างทั้งหมดที่เปิดอยู่")
    parser.add_argument("--test-drag", action="store_true", help="ทดสอบลากการ์ด")
    parser.add_argument("--auto-card", action="store_true", help="ให้ Vision หาการ์ดที่ลงได้ในมืออัตโนมัติแล้วลากลงเลน")
    parser.add_argument("--lane", type=int, default=1, choices=[0, 1, 2], help="เลนเป้าหมาย (0=ซ้าย, 1=กลาง, 2=ขวา)")
    parser.add_argument("--start", type=float, nargs=2, default=[0.425, 0.825], metavar=("NX", "NY"))
    parser.add_argument("--end", type=float, nargs=2, default=[0.500, 0.635], metavar=("NX", "NY"))
    args = parser.parse_args()

    if args.list_windows:
        for w in list_visible_windows():
            print(f"[{w.owner_name}] title={w.title!r} pos=({w.x:.0f},{w.y:.0f}) size=({w.width:.0f}x{w.height:.0f})")
        return

    win = find_snap_window()
    if win is None:
        print("ไม่พบหน้าต่างแอป SNAP — ลองเปิดเกมไว้บนจอแล้วรันใหม่")
        return

    print(f"พบหน้าต่าง: {win.owner_name} ({win.width:.0f}x{win.height:.0f} ที่ {win.x:.0f},{win.y:.0f})")

    out_dir = Path("assets/debug_captures")
    out_dir.mkdir(parents=True, exist_ok=True)

    with open("config/rois.yaml", "r", encoding="utf-8") as f:
        rois = yaml.safe_load(f)

    capturer = ScreenCapturer()
    try:
        win.focus(wait_sec=0.35)
        img = capturer.grab_window(win)
        raw_path = out_dir / "snap_raw.png"
        grid_path = out_dir / "snap_grid.png"
        hand_path = out_dir / "snap_hand_preview.png"

        cards = detect_hand_cards(img, rois)
        cv2.imwrite(str(raw_path), img)
        cv2.imwrite(str(grid_path), draw_normalized_grid(img))
        cv2.imwrite(str(hand_path), draw_hand_debug(img, cards))

        print(f"บันทึกภาพแล้ว: {raw_path} ({img.shape[1]}x{img.shape[0]} px)")
        print(f"ตรวจพบการ์ดในมือ {len(cards)} ใบ:")
        for c in cards:
            print(f"  Slot {c.slot_index}: center={c.center_norm} playable={c.playable}")

        if args.test_drag or args.auto_card:
            start_xy = tuple(args.start)
            end_xy = tuple(args.end)

            if args.auto_card:
                playable_cards = [c for c in cards if c.playable]
                if not playable_cards:
                    print("ไม่พบการ์ดที่ลงได้ในมือ (playable=True) ยกเลิกการลาก")
                    return
                chosen = playable_cards[0]
                start_xy = chosen.center_norm
                end_xy = tuple(rois["lanes"][args.lane]["drop_point"])
                print(f"เลือกการ์ดอัตโนมัติ Slot {chosen.slot_index} -> เลน {args.lane}")

            print(f"กำลังลากการ์ดใน 1.5 วินาที: {start_xy} -> {end_xy}")
            time.sleep(1.5)
            win.focus(wait_sec=0.20)
            smooth_drag_norm(win, start_xy[0], start_xy[1], end_xy[0], end_xy[1])
            print("ส่งคำสั่งลากเรียบร้อย")
    finally:
        capturer.close()


if __name__ == "__main__":
    main()
