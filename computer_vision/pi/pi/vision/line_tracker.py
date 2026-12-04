"""
vision/line_tracker.py
----------------------
Analizeaza rapid (~2-3 ms) 3 fasii orizontale (NEAR, MID, FAR) din imaginea
camerei pentru a extrage:
  - eroarea de pozitie e_near, e_mid, e_far in [-1, +1]
  - curbura |e_far - e_near|
  - detectie de colt ascutit (zig-zag / 90°) + memorarea directiei din NEAR/MID/FAR
  - detectie ramificatie T/Y (pentru giratoriu si intersectii)
  - selectie contur dupa `branch_mode`: CENTER, LEFT, RIGHT, INNER_CW, OUTER_CW
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class BandBlob:
    cx: float          # Centru X in pixeli
    center_norm: float # Eroare normalizata in [-1, +1]
    width_px: float
    area: float


@dataclass
class BandInfo:
    y_center: int
    y1: int
    y2: int
    blobs: List[BandBlob] = field(default_factory=list)
    selected: Optional[BandBlob] = None
    binary: Optional[np.ndarray] = None


@dataclass
class LineObservation:
    near: BandInfo
    mid: BandInfo
    far: BandInfo
    e_near: Optional[float]
    e_mid: Optional[float]
    e_far: Optional[float]
    curvature: float
    tech_zone: bool            # True cand FAR vede >1 contur sau curbura mare (zig-zag / 90°)
    lost_ahead: bool           # True cand ambele FAR si MID au pierdut linia in fata
    wide_near_bar: bool        # True cand NEAR vede o bara orizontala lata (colt 90° / T)
    junction_detected: bool    # True cand apare ramificatie (2+ contururi sau banda lata)
    memorized_turn_dir: int    # -1 stanga, +1 dreapta (extras din componenta conectata 2D a liniei)
    vertex_ahead_frac: float = 0.0  # 0.0 = linia continua sus; ~1.0 = varful a ajuns chiar la NEAR


class LineTracker:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = dict(cfg)
        self._last_e_near: float = 0.0
        self._memorized_dir: int = 1  # -1 stanga, +1 dreapta

    def update_config(self, cfg: Dict[str, Any]) -> None:
        self.cfg.update(cfg)

    def force_turn_dir(self, direction: int) -> None:
        """Suprascrie directia memorata (ex. cand YOLO vede `dreapta` sau `stanga`)."""
        if direction in (-1, 1):
            self._memorized_dir = direction

    def _scan_band(
        self,
        bgr_img: np.ndarray,
        gray: np.ndarray,
        y_frac: float,
        band_h: int,
        thresh: int,
        max_rb_diff: int,
        min_area: int,
    ) -> BandInfo:
        h, w = gray.shape[:2]
        yc = int(round(h * y_frac))
        y1 = max(0, yc - band_h // 2)
        y2 = min(h, y1 + band_h)
        roi_gray = gray[y1:y2, :]
        roi_bgr = bgr_img[y1:y2, :]

        # Prag inversat pe luminozitate + filtru de neutralitate (R - B < max_rb_diff)
        # Umbrele pe parchet raman calde/maronii (R >> B), pe cand banda neagra e neutra (R ≈ B).
        blur = cv2.GaussianBlur(roi_gray, (5, 5), 0)
        _, binary_dark = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY_INV)
        rb_diff = roi_bgr[:, :, 2].astype(np.int16) - roi_bgr[:, :, 0].astype(np.int16)
        neutral_mask = (rb_diff < max_rb_diff).astype(np.uint8) * 255
        binary = cv2.bitwise_and(binary_dark, neutral_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        cnts, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blobs: List[BandBlob] = []
        half_w = w / 2.0
        for c in cnts:
            area = cv2.contourArea(c)
            if area < min_area:
                continue
            x, _y, bw, _bh = cv2.boundingRect(c)
            m = cv2.moments(c)
            cx = (m["m10"] / m["m00"]) if m["m00"] > 0 else (x + bw / 2.0)
            c_norm = (cx - half_w) / max(half_w, 1.0)
            blobs.append(BandBlob(cx=cx, center_norm=float(c_norm), width_px=float(bw), area=float(area)))

        blobs.sort(key=lambda b: b.center_norm)  # De la stanga (-1) la dreapta (+1)
        return BandInfo(y_center=yc, y1=y1, y2=y2, blobs=blobs, binary=binary)

    def _select_blob(self, blobs: List[BandBlob], branch_mode: str, ref_e: float) -> Optional[BandBlob]:
        if not blobs:
            return None
        if len(blobs) == 1:
            return blobs[0]

        if branch_mode in ("LEFT", "OUTER_CW"):
            return blobs[0]
        if branch_mode in ("RIGHT", "INNER_CW"):
            return blobs[-1]

        # CENTER: alege conturul cel mai apropiat de pozitia anterioara (evita saltul pe linii vecine)
        win = float(self.cfg.get("track_window_half", 0.40))
        in_win = [b for b in blobs if abs(b.center_norm - ref_e) <= win]
        pool = in_win if in_win else blobs
        return min(pool, key=lambda b: abs(b.center_norm - ref_e))

    def _update_turn_memory(self, near: BandInfo, mid: BandInfo, far: BandInfo, e_near: float, wide_px: float) -> None:
        # Prioritate 1: a 2-a banda in NEAR langa linia centrata (forma de "V" la zig-zag!)
        if len(near.blobs) >= 2:
            side = max(near.blobs, key=lambda b: abs(b.center_norm - e_near))
            if abs(side.center_norm - e_near) > 0.14:
                self._memorized_dir = 1 if (side.center_norm - e_near) > 0 else -1
                return

        # Prioritate 2: a 2-a banda in MID
        if len(mid.blobs) >= 2:
            side = max(mid.blobs, key=lambda b: abs(b.center_norm - e_near))
            if abs(side.center_norm - e_near) > 0.14:
                self._memorized_dir = 1 if (side.center_norm - e_near) > 0 else -1
                return

        # Prioritate 3: a 2-a banda in FAR
        if len(far.blobs) >= 2:
            side = max(far.blobs, key=lambda b: abs(b.center_norm - e_near))
            if abs(side.center_norm - e_near) > 0.16:
                self._memorized_dir = 1 if (side.center_norm - e_near) > 0 else -1
                return

        # Prioritate 4: banda unica ce se lateste sau coteste clar in MID/FAR (colt 90° / curba)
        for band, thr_diff in ((mid, 0.22), (far, 0.26)):
            if len(band.blobs) == 1:
                b = band.blobs[0]
                diff = b.center_norm - e_near
                if (b.width_px > wide_px * 0.65 or abs(diff) > thr_diff) and abs(diff) > 0.10:
                    self._memorized_dir = 1 if diff > 0 else -1
                    return

        # Prioritate 5 (fallback strict): doar cand NEAR fuge TARE spre margine (|e| > 0.50),
        # ca sa nu suprascrie memoria buna din FAR/MID din cauza unei mici devieri de centru!
        if len(near.blobs) == 1 and len(mid.blobs) == 0 and len(far.blobs) == 0 and abs(near.blobs[0].center_norm) > 0.50:
            self._memorized_dir = 1 if near.blobs[0].center_norm > 0 else -1

    def _analyze_connected_component_2d(
        self,
        bgr_img: np.ndarray,
        gray: np.ndarray,
        near_cx_px: Optional[float],
        y_near_frac: float,
        thresh: int,
        max_rb_diff: int,
    ) -> Tuple[Optional[int], float]:
        """
        Analiza 2D rapida (~1.5 ms la 160x104) pe componenta conectata a benzii curente:
        - Izoleaza DOAR banda pe care se afla robotul (ignora complet dinții vecini / liniile paralele!).
        - Determina cu precizie directia in care pleaca urmatorul colt/varf (stanga vs dreapta)
          masurand intinderea laterala a componentei conectate in jurul varfului.
        - Returneaza: (directie_detectata_sau_None, vertex_ahead_frac in [0, 1]).
        """
        h, w = gray.shape[:2]
        roi_y0 = int(round(h * 0.35))
        roi_bgr = bgr_img[roi_y0:h, :]
        roi_gray = gray[roi_y0:h, :]

        sw = 160
        sh = max(32, int(round(roi_gray.shape[0] * (sw / float(w)))))
        s_gray = cv2.resize(roi_gray, (sw, sh), interpolation=cv2.INTER_AREA)
        s_bgr = cv2.resize(roi_bgr, (sw, sh), interpolation=cv2.INTER_AREA)

        blur = cv2.GaussianBlur(s_gray, (3, 3), 0)
        _, dark = cv2.threshold(blur, thresh, 255, cv2.THRESH_BINARY_INV)
        rb_diff = s_bgr[:, :, 2].astype(np.int16) - s_bgr[:, :, 0].astype(np.int16)
        mask = cv2.bitwise_and(dark, (rb_diff < max_rb_diff).astype(np.uint8) * 255)
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)

        num_lbl, lbl_map, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if num_lbl <= 1:
            return None, 1.0

        # Gaseste componenta conectata care contine banda selectata din NEAR
        seed_y = int(round((y_near_frac - 0.35) / 0.65 * (sh - 1)))
        seed_y = max(0, min(sh - 1, seed_y))
        seed_x = int(round((near_cx_px / float(w)) * (sw - 1))) if near_cx_px is not None else (sw // 2)
        seed_x = max(0, min(sw - 1, seed_x))

        # Cauta label-ul activ intr-o mica fereastra in jurul (seed_x, seed_y)
        y1, y2 = max(0, seed_y - 6), min(sh, seed_y + 7)
        x1, x2 = max(0, seed_x - 10), min(sw, seed_x + 11)
        patch = lbl_map[y1:y2, x1:x2]
        nonzero = patch[patch > 0]
        if nonzero.size == 0:
            return None, 1.0

        # Alege label-ul dominant din zona NEAR
        vals, counts = np.unique(nonzero, return_counts=True)
        active_lbl = int(vals[int(np.argmax(counts))])
        comp_mask = lbl_map == active_lbl

        ys, xs = np.where(comp_mask)
        if xs.size < 15:
            return None, 1.0

        y_top = int(ys.min())
        # Cat de aproape a coborat capatul de sus al benzii fata de linia NEAR (0 = sus, 1 = chiar la NEAR)
        vertex_frac = float(np.clip(y_top / max(float(seed_y), 1.0), 0.0, 1.0))

        # Sterge doar trunchiul drept de sub robot (banda de pe care venim), dar PASTREAZA
        # atat zona de sus (curbe / 90°), cat si aripile laterale de langa/sub NEAR (dinți ascutiti >90°!).
        branch_mask = comp_mask.copy()
        branch_mask[seed_y:, max(0, seed_x - 10) : min(sw, seed_x + 11)] = False
        _uy, ux = np.where(branch_mask)
        if ux.size < 10:
            return None, vertex_frac

        left_reach = float(max(0, seed_x - int(ux.min())))
        right_reach = float(max(0, int(ux.max()) - seed_x))
        left_mass = float(np.sum(ux < (seed_x - 8)))
        right_mass = float(np.sum(ux > (seed_x + 8)))

        left_score = left_reach * 1.4 + left_mass * 0.12
        right_score = right_reach * 1.4 + right_mass * 0.12

        if abs(right_score - left_score) > 8.0 and max(left_reach, right_reach) >= 12.0:
            return (1 if right_score > left_score else -1), vertex_frac

        return None, vertex_frac

    def process(self, bgr_img: np.ndarray, branch_mode: str = "CENTER", lock_turn_memory: bool = False) -> LineObservation:
        gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
        thresh = int(self.cfg.get("thresh_black", 65))
        max_rb_diff = int(self.cfg.get("max_rb_diff", 32))
        band_h = int(self.cfg.get("band_height_px", 28))
        min_area = int(self.cfg.get("min_contour_area", 80))
        wide_px = float(self.cfg.get("wide_corner_px", 185))
        y_near = float(self.cfg.get("y_near", 0.86))

        near = self._scan_band(bgr_img, gray, y_near, band_h, thresh, max_rb_diff, min_area)
        mid = self._scan_band(bgr_img, gray, float(self.cfg.get("y_mid", 0.70)), band_h, thresh, max_rb_diff, min_area)
        far = self._scan_band(bgr_img, gray, float(self.cfg.get("y_far", 0.52)), band_h, thresh, max_rb_diff, min_area)

        near.selected = self._select_blob(near.blobs, branch_mode, self._last_e_near)
        e_near = near.selected.center_norm if near.selected else None
        if e_near is not None:
            self._last_e_near = e_near

        ref_e = e_near if e_near is not None else self._last_e_near
        mid.selected = self._select_blob(mid.blobs, branch_mode, ref_e)
        far.selected = self._select_blob(far.blobs, branch_mode, ref_e)

        e_mid = mid.selected.center_norm if mid.selected else None
        e_far = far.selected.center_norm if far.selected else None

        # Analiza 2D pe componenta conectata a benzii curente (imuna la dinti vecini!)
        near_cx = near.selected.cx if near.selected is not None else None
        cc_dir, vertex_frac = self._analyze_connected_component_2d(
            bgr_img, gray, near_cx, y_near, thresh, max_rb_diff
        )

        if not lock_turn_memory:
            if cc_dir is not None:
                self._memorized_dir = cc_dir
            else:
                self._update_turn_memory(near, mid, far, ref_e, wide_px)

        curvature = abs((e_far if e_far is not None else ref_e) - ref_e)
        lost_ahead = (len(far.blobs) == 0) and (len(mid.blobs) == 0)
        wide_near_bar = (near.selected is not None) and (near.selected.width_px >= wide_px)
        tech_zone = (len(far.blobs) != 1) or (curvature > 0.28) or (vertex_frac > 0.25)
        # Ramificatia (T/Y) se detecteaza STRICT pe NEAR (aproape de bot), NU pe MID,
        # ca sa nu declanseze intrarea in giratoriu cu 35cm prea devreme si sa nu numere arcul opus al cercului!
        near_central = [b for b in near.blobs if abs(b.center_norm) < 0.78]
        junction_detected = (len(near_central) >= 2) or (near.selected is not None and near.selected.width_px >= wide_px * 0.72)

        return LineObservation(
            near=near,
            mid=mid,
            far=far,
            e_near=e_near,
            e_mid=e_mid,
            e_far=e_far,
            curvature=curvature,
            tech_zone=tech_zone,
            lost_ahead=lost_ahead,
            wide_near_bar=wide_near_bar,
            junction_detected=junction_detected,
            memorized_turn_dir=self._memorized_dir,
            vertex_ahead_frac=vertex_frac,
        )

    @staticmethod
    def draw_overlay(vis: np.ndarray, obs: LineObservation) -> None:
        h, w = vis.shape[:2]
        # Linie verticala de referinta (centrul imaginii W/2)
        cv2.line(vis, (w // 2, obs.far.y1), (w // 2, h), (200, 200, 200), 1, cv2.LINE_AA)

        specs = [
            (obs.far, (0, 180, 255), "FAR"),
            (obs.mid, (255, 200, 0), "MID"),
            (obs.near, (255, 100, 0), "NEAR"),
        ]
        for band, color, name in specs:
            cv2.rectangle(vis, (2, band.y1), (w - 3, band.y2), color, 1)
            cv2.putText(vis, f"{name}({len(band.blobs)})", (6, band.y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
            for b in band.blobs:
                rad = 6 if b is band.selected else 3
                thick = -1 if b is band.selected else 1
                cv2.circle(vis, (int(b.cx), band.y_center), rad, color, thick)

        # Mini-preview binarizat in coltul stanga-jos (pentru reglaj THRESH_BLACK live!)
        if obs.near.binary is not None and obs.far.binary is not None:
            pw, ph = 160, 22
            f_bin = cv2.cvtColor(cv2.resize(obs.far.binary, (pw, ph)), cv2.COLOR_GRAY2BGR)
            n_bin = cv2.cvtColor(cv2.resize(obs.near.binary, (pw, ph)), cv2.COLOR_GRAY2BGR)
            vis[h - 2 * ph - 10:h - ph - 10, 8:8 + pw] = f_bin
            vis[h - ph - 6:h - 6, 8:8 + pw] = n_bin
            cv2.rectangle(vis, (8, h - 2 * ph - 10), (8 + pw, h - ph - 10), (0, 180, 255), 1)
            cv2.rectangle(vis, (8, h - ph - 6), (8 + pw, h - 6), (255, 100, 0), 1)
