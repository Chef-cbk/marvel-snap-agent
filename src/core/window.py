from __future__ import annotations

from dataclasses import dataclass
import time
import Cocoa
import Quartz


@dataclass(frozen=True)
class WindowRect:
    x: float
    y: float
    width: float
    height: float
    owner_name: str
    title: str
    pid: int
    window_id: int

    def to_screen_xy(self, nx: float, ny: float) -> tuple[float, float]:
        """แปลงพิกัดสัดส่วน (0.0–1.0) เป็นพิกัดจริงบนหน้าจอ macOS (หน่วย points)"""
        return (self.x + nx * self.width, self.y + ny * self.height)

    def focus(self, wait_sec: float = 0.25) -> bool:
        """ดึงหน้าต่างเกมขึ้นมาอยู่หน้าสุดเพื่อให้รับคำสั่งลากเมาส์ได้"""
        app = Cocoa.NSRunningApplication.runningApplicationWithProcessIdentifier_(self.pid)
        if app is None:
            return False
        ok = bool(app.activateWithOptions_(Cocoa.NSApplicationActivateIgnoringOtherApps))
        if wait_sec > 0:
            time.sleep(wait_sec)
        return ok


def list_visible_windows() -> list[WindowRect]:
    options = (
        Quartz.kCGWindowListOptionOnScreenOnly
        | Quartz.kCGWindowListExcludeDesktopElements
    )
    raw_windows = Quartz.CGWindowListCopyWindowInfo(options, Quartz.kCGNullWindowID) or []
    results: list[WindowRect] = []

    for w in raw_windows:
        if w.get("kCGWindowLayer", 0) != 0:
            continue
        bounds = w.get("kCGWindowBounds") or {}
        width = float(bounds.get("Width", 0))
        height = float(bounds.get("Height", 0))
        if width < 200 or height < 200:
            continue

        results.append(
            WindowRect(
                x=float(bounds.get("X", 0)),
                y=float(bounds.get("Y", 0)),
                width=width,
                height=height,
                owner_name=str(w.get("kCGWindowOwnerName", "")),
                title=str(w.get("kCGWindowName", "")),
                pid=int(w.get("kCGWindowOwnerPID", 0)),
                window_id=int(w.get("kCGWindowNumber", 0)),
            )
        )
    return results


def find_snap_window(owner_names: tuple[str, ...] = ("snap", "marvel snap")) -> WindowRect | None:
    """
    ค้นหาหน้าต่าง Marvel Snap จากชื่อแอป (owner_name) โดยตรง
    ป้องกันไม่ให้ไปจับหน้าต่าง Terminal หรือ Finder ที่เปิดโฟลเดอร์ชื่อ SNAP อยู่
    """
    candidates = [
        win
        for win in list_visible_windows()
        if win.owner_name.strip().lower() in owner_names
    ]
    if not candidates:
        return None
    # เลือกหน้าต่างที่พื้นที่ใหญ่ที่สุด (กันหน้าต่าง popup ย่อย)
    return max(candidates, key=lambda w: w.width * w.height)
