from __future__ import annotations

import cv2
import numpy as np
from src.core.state import HandCard


def detect_hand_cards(img: np.ndarray, rois: dict) -> list[HandCard]:
    """
    ตรวจจับการ์ดในมือแบบไดนามิกจากภาพจริง (รองรับ 1–7 ใบ):
    - หาวงกลมสีน้ำเงิน (Energy Cost ของการ์ดที่ลงได้) และวงกลมสีส้ม (Power มุมขวาบนของทุกใบ)
    - ใช้ตำแหน่งวงกลม Power สีส้มซึ่งมีอยู่บนการ์ดทุกใบในมือเป็นจุดอ้างอิงหลัก เพื่อหาจุดกึ่งกลางการ์ดแต่ละใบ
    - เช็กว่ามุมซ้ายบนของการ์ดนั้นมีสีน้ำเงินสว่างหรือไม่ เพื่อระบุ playable=True/False
    """
    h, w = img.shape[:2]
    bx1, by1, bx2, by2 = rois["hand"]["band"]
    y_cost1, y_cost2 = rois["hand"]["cost_badge_y"]

    # โฟกัสแถบด้านบนของการ์ดในมือที่มีทั้งวงกลม Cost (ซ้ายบน) และ Power (ขวาบน)
    top_y1 = int(y_cost1 * h)
    top_y2 = int((y_cost2 + 0.015) * h)
    band_x1 = int(bx1 * w)
    band_x2 = int(bx2 * w)

    strip = img[top_y1:top_y2, band_x1:band_x2]
    hsv = cv2.cvtColor(strip, cv2.COLOR_BGR2HSV)

    # 1) หาวงกลม Power สีส้ม (มุมขวาบนของการ์ดทุกใบในมือ ไม่ว่าจะลงได้หรือไม่)
    orange_mask = cv2.inRange(hsv, np.array([8, 120, 120]), np.array([25, 255, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_CLOSE, kernel)
    orange_mask = cv2.morphologyEx(orange_mask, cv2.MORPH_OPEN, kernel)

    # 2) หาวงกลม Cost สีน้ำเงินสว่าง (มุมซ้ายบนของการ์ดที่ Energy พอลงได้)
    blue_mask = cv2.inRange(hsv, np.array([98, 130, 130]), np.array([128, 255, 255]))
    blue_mask = cv2.morphologyEx(blue_mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(orange_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_badge_area = (w * 0.018) * (h * 0.014)
    max_badge_area = (w * 0.070) * (h * 0.055)

    power_centers: list[tuple[float, float]] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if not (min_badge_area <= area <= max_badge_area):
            continue
        x, y, cw, ch = cv2.boundingRect(cnt)
        aspect = cw / max(ch, 1)
        if not (0.55 <= aspect <= 1.65):
            continue
        cx = (band_x1 + x + cw / 2.0) / w
        cy = (top_y1 + y + ch / 2.0) / h
        power_centers.append((cx, cy))

    # เรียงจากซ้ายไปขวา และกรองจุดที่ใกล้กันเกินไปออก
    power_centers.sort(key=lambda p: p[0])
    filtered: list[tuple[float, float]] = []
    for pt in power_centers:
        if not filtered or abs(pt[0] - filtered[-1][0]) > 0.075:
            filtered.append(pt)

    # ความกว้างการ์ดโดยประมาณ ~0.135 ของความกว้างหน้าต่าง; ปุ่ม Power อยู่มุมขวาบนของใบการ์ด
    card_w = 0.135
    card_h = 0.140
    cards: list[HandCard] = []

    for idx, (px, py) in enumerate(filtered):
        cx = max(0.05, min(0.95, px - card_w * 0.42))
        cy = min(0.87, py + 0.060)
        x1 = max(0.0, cx - card_w / 2.0)
        y1 = max(0.0, py - 0.012)
        x2 = min(1.0, cx + card_w / 2.0)
        y2 = min(1.0, y1 + card_h)

        # เช็กสีน้ำเงินบริเวณมุมซ้ายบนของการ์ด (ห่างจากปุ่ม Power ไปทางซ้าย ~0.11 ของความกว้างจอ)
        cost_cx = px - 0.112
        sx1 = max(0, int((cost_cx - 0.025) * w) - band_x1)
        sx2 = min(blue_mask.shape[1], int((cost_cx + 0.025) * w) - band_x1)
        blue_ratio = 0.0
        if sx2 > sx1:
            patch = blue_mask[:, sx1:sx2]
            blue_ratio = float(np.count_nonzero(patch)) / max(patch.size, 1)

        cards.append(
            HandCard(
                slot_index=idx,
                center_norm=(round(cx, 4), round(cy, 4)),
                bbox_norm=(round(x1, 4), round(y1, 4), round(x2, 4), round(y2, 4)),
                playable=blue_ratio > 0.12,
            )
        )

    return cards
