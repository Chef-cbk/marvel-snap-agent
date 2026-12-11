from __future__ import annotations

import cv2
import mss
import numpy as np
from src.core.window import WindowRect


class ScreenCapturer:
    def __init__(self) -> None:
        self._sct = mss.mss()

    def grab_window(self, win: WindowRect) -> np.ndarray:
        """
        แคปภาพหน้าต่างเกมคืนค่าเป็น OpenCV BGR array
        หมายเหตุ: บนจอ Retina ขนาด pixel ของภาพอาจเป็น 2x ของ win.width/height
        ดังนั้นฝั่ง Vision ควรคูณสัดส่วน ROI (0.0–1.0) กับ img.shape เสมอ
        """
        monitor = {
            "left": int(round(win.x)),
            "top": int(round(win.y)),
            "width": int(round(win.width)),
            "height": int(round(win.height)),
        }
        raw = np.asarray(self._sct.grab(monitor))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        self._sct.close()
