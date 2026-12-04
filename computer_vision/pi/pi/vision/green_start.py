"""
vision/green_start.py
---------------------
Detector HSV + RGB rapid (~1 ms) pentru ecranul verde de la Start.
Ruleaza doar in starea WAIT_GREEN pana confirma 3 cadre consecutive verzi.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np


@dataclass
class GreenResult:
    is_green: bool
    confirmed: bool
    area_ratio: float
    streak: int
    bbox: Optional[Tuple[int, int, int, int]] = None


class GreenStartDetector:
    def __init__(self, cfg: Dict[str, Any]):
        self.min_area_ratio: float = float(cfg.get("green_min_area_ratio", 0.015))
        self.confirm_frames: int = int(cfg.get("green_confirm_frames", 3))
        self._streak: int = 0

    def update_config(self, cfg: Dict[str, Any]) -> None:
        if "green_min_area_ratio" in cfg:
            self.min_area_ratio = float(cfg["green_min_area_ratio"])
        if "green_confirm_frames" in cfg:
            self.confirm_frames = int(cfg["green_confirm_frames"])

    def reset(self) -> None:
        self._streak = 0

    def detect(self, bgr_img: np.ndarray) -> GreenResult:
        h, w = bgr_img.shape[:2]
        # Proceseaza la rezolutie redusa (320px) pentru viteza <1 ms
        scale = 320.0 / float(w)
        small = cv2.resize(bgr_img, (320, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        sh, sw = small.shape[:2]

        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        b, g, r = cv2.split(small)
        g_i, r_i, b_i = g.astype(np.int16), r.astype(np.int16), b.astype(np.int16)

        mask_hsv = cv2.inRange(hsv, (36, 70, 55), (88, 255, 255))
        mask_rgb = ((g_i - r_i) > 25) & ((g_i - b_i) > 20) & (g_i > 70)
        mask = cv2.bitwise_and(mask_hsv, (mask_rgb.astype(np.uint8) * 255))

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            self._streak = 0
            return GreenResult(False, False, 0.0, 0, None)

        biggest = max(cnts, key=cv2.contourArea)
        area = cv2.contourArea(biggest)
        ratio = area / float(sh * sw)
        x, y, bw, bh = cv2.boundingRect(biggest)
        extent = area / float(max(bw * bh, 1))

        is_green = (ratio >= self.min_area_ratio) and (extent >= 0.45)
        self._streak = (self._streak + 1) if is_green else 0

        orig_box = (
            int(round(x / scale)),
            int(round(y / scale)),
            int(round(bw / scale)),
            int(round(bh / scale)),
        )
        return GreenResult(
            is_green=is_green,
            confirmed=self._streak >= self.confirm_frames,
            area_ratio=ratio,
            streak=self._streak,
            bbox=orig_box if is_green else None,
        )
