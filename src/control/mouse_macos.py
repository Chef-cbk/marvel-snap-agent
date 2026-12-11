from __future__ import annotations

import time
import Quartz
from src.core.window import WindowRect


def _post_mouse_event(event_type: int, x: float, y: float) -> None:
    event = Quartz.CGEventCreateMouseEvent(
        None,
        event_type,
        (float(x), float(y)),
        Quartz.kCGMouseButtonLeft,
    )
    Quartz.CGEventPost(Quartz.kCGHIDEventTap, event)


def click(x: float, y: float, hold_sec: float = 0.05) -> None:
    _post_mouse_event(Quartz.kCGEventMouseMoved, x, y)
    time.sleep(0.04)
    _post_mouse_event(Quartz.kCGEventLeftMouseDown, x, y)
    try:
        time.sleep(hold_sec)
    finally:
        _post_mouse_event(Quartz.kCGEventLeftMouseUp, x, y)


def smooth_drag(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    duration: float = 0.28,
    steps: int = 28,
    hover_sec: float = 0.12,
    pre_hold: float = 0.14,
    post_hold: float = 0.08,
) -> None:
    """
    ลากเมาส์แบบนุ่มนวลสำหรับแอป iOS/iPadOS บน macOS:
    1) เลื่อนเมาส์ไปวางบนการ์ดแล้วรอ hover_sec ให้เกมรับรู้การชี้
    2) กดค้าง pre_hold แล้วยกขึ้นเล็กน้อยเพื่อให้เกมล็อกการ์ดเข้าสู่โหมดลาก
    3) ลากแบบ smoothstep ไปยังเลนเป้าหมาย แล้วค้างสั้นๆ ก่อนปล่อย
    """
    _post_mouse_event(Quartz.kCGEventMouseMoved, x1, y1)
    time.sleep(hover_sec)
    _post_mouse_event(Quartz.kCGEventLeftMouseDown, x1, y1)
    cx, cy = x1, y1
    try:
        time.sleep(pre_hold)

        # ยกขึ้นเล็กน้อยก่อนเริ่มลากเต็มระยะ เพื่อบังคับให้เกมล็อกการ์ดติดมือ
        lift_y = y1 - 12.0
        cy = lift_y
        _post_mouse_event(Quartz.kCGEventLeftMouseDragged, cx, cy)
        time.sleep(0.03)

        step_delay = duration / max(steps, 1)
        for i in range(1, steps + 1):
            t = i / steps
            ease = t * t * (3.0 - 2.0 * t)
            cx = x1 + (x2 - x1) * ease
            cy = lift_y + (y2 - lift_y) * ease
            _post_mouse_event(Quartz.kCGEventLeftMouseDragged, cx, cy)
            time.sleep(step_delay)

        time.sleep(post_hold)
        cx, cy = x2, y2
    finally:
        _post_mouse_event(Quartz.kCGEventLeftMouseUp, cx, cy)


def click_norm(win: WindowRect, nx: float, ny: float, hold_sec: float = 0.05) -> None:
    x, y = win.to_screen_xy(nx, ny)
    click(x, y, hold_sec=hold_sec)


def move_norm(win: WindowRect, nx: float, ny: float) -> None:
    x, y = win.to_screen_xy(nx, ny)
    _post_mouse_event(Quartz.kCGEventMouseMoved, x, y)


def smooth_drag_norm(
    win: WindowRect,
    nx1: float,
    ny1: float,
    nx2: float,
    ny2: float,
    duration: float = 0.28,
) -> None:
    x1, y1 = win.to_screen_xy(nx1, ny1)
    x2, y2 = win.to_screen_xy(nx2, ny2)
    smooth_drag(x1, y1, x2, y2, duration=duration)
