"""
vision/digit_reader.py
----------------------
Citeste cifra din centrul semnului `giratoriu` ({2, 3, 4}) din cadrul original
al camerei (~1 ms pe Raspberry Pi, 100% independent de sensul sagetii circulare).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DIGITS = [2, 3, 4]


class GiratoriuDigitReader:
    def __init__(self, size: int = 32):
        self.size = size
        self._template_mat, self._template_labels = self._build_templates(size)

    @staticmethod
    def _build_templates(size: int) -> Tuple[np.ndarray, np.ndarray]:
        font_paths = [
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/calibri.ttf",
        ]
        fonts = [ImageFont.truetype(fp, 48) for fp in font_paths if Path(fp).exists()]
        templates = []
        labels = []

        def add_norm(bin_img: np.ndarray, digit: int) -> None:
            ys, xs = np.where(bin_img > 127)
            if len(xs) < 10:
                return
            crop = bin_img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
            ch, cw = crop.shape
            side = int(max(ch, cw) * 1.25)
            canvas = np.zeros((side, side), dtype=np.uint8)
            oy, ox = (side - ch) // 2, (side - cw) // 2
            canvas[oy:oy + ch, ox:ox + cw] = crop
            norm = cv2.GaussianBlur(
                cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32),
                (3, 3),
                0.8,
            )
            vec = norm.flatten()
            nrm = np.linalg.norm(vec)
            if nrm > 1e-6:
                templates.append(vec / nrm)
                labels.append(digit)

        for d in DIGITS:
            bases = []
            for fnt in fonts:
                im = Image.new("L", (80, 80), 0)
                ImageDraw.Draw(im).text((18, 10), str(d), fill=255, font=fnt)
                bases.append(np.array(im))
            cv_im = np.zeros((80, 80), dtype=np.uint8)
            cv2.putText(cv_im, str(d), (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 4, cv2.LINE_AA)
            bases.append(cv_im)

            for base in bases:
                for angle in (-10, 0, 10):
                    rot = cv2.warpAffine(base, cv2.getRotationMatrix2D((40, 40), angle, 1.0), (80, 80))
                    add_norm(rot, d)
                    add_norm(cv2.resize(rot, (60, 80), interpolation=cv2.INTER_AREA), d)
                    add_norm(cv2.dilate(rot, np.ones((3, 3), np.uint8), iterations=1), d)

        return np.vstack(templates).astype(np.float32), np.array(labels, dtype=np.int32)

    def read(self, full_bgr: np.ndarray, xyxy: Tuple[float, float, float, float]) -> Tuple[Optional[int], float]:
        h, w = full_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        bw, bh = x2 - x1, y2 - y1
        if bw < 28 or bh < 28:
            return None, 0.0

        gray = cv2.cvtColor(full_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
        yy, xx = np.ogrid[:bh, :bw]
        nx = (xx - bw / 2.0) / max(bw / 2.0, 1.0)
        ny = (yy - bh / 2.0) / max(bh / 2.0, 1.0)
        inner_mask = (nx * nx + ny * ny) <= (0.44 ** 2)

        vals = gray[inner_mask]
        if vals.size < 25 or float(np.percentile(vals, 95) - np.percentile(vals, 25)) < 14.0:
            return None, 0.0

        thr, _ = cv2.threshold(
            vals.reshape(-1, 1).astype(np.uint8),
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU,
        )
        bw_img = ((gray > thr) & inner_mask).astype(np.uint8) * 255

        border_ring = inner_mask & ~((nx * nx + ny * ny) <= (0.40 ** 2))
        num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(bw_img, connectivity=8)
        clean = np.zeros_like(bw_img)
        for idx in range(1, num_lbl):
            if stats[idx, cv2.CC_STAT_AREA] < max(6, int(0.004 * bw * bh)):
                continue
            comp = lbl_map == idx
            if not np.any(comp & border_ring):
                clean[comp] = 255

        ys, xs = np.where(clean > 127)
        if len(xs) < 8:
            return None, 0.0

        dcrop = clean[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        ch, cw = dcrop.shape
        side = int(max(ch, cw) * 1.25)
        canvas = np.zeros((side, side), dtype=np.uint8)
        oy, ox = (side - ch) // 2, (side - cw) // 2
        canvas[oy:oy + ch, ox:ox + cw] = dcrop

        norm = cv2.GaussianBlur(
            cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_AREA).astype(np.float32),
            (3, 3),
            0.8,
        )
        vec = norm.flatten()
        nrm = np.linalg.norm(vec)
        if nrm < 1e-6:
            return None, 0.0

        sims = self._template_mat @ (vec / nrm)
        best_per_digit = {d: float(sims[self._template_labels == d].max()) for d in DIGITS}
        best_d = max(best_per_digit, key=best_per_digit.get)
        return best_d, best_per_digit[best_d]
