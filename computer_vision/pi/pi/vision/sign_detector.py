"""
vision/sign_detector.py
-----------------------
Ruleaza modelul YOLO11n direct in NCNN (fara ultralytics / torch) pe un thread
separat, ca sa nu blocheze bucla rapida de urmarire a liniei (45+ FPS).
Include votare temporala pe semne si vot majoritar pentru cifra din giratoriu.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from vision.digit_reader import GiratoriuDigitReader

CLASSES = ["benzinarie", "dreapta", "fulger", "giratoriu", "stanga"]


@dataclass
class SignDetection:
    name: str
    conf: float
    xyxy: Tuple[float, float, float, float]
    digit: Optional[int] = None
    digit_score: float = 0.0

    @property
    def height_px(self) -> float:
        return self.xyxy[3] - self.xyxy[1]


@dataclass
class SignSnapshot:
    detections: List[SignDetection] = field(default_factory=list)
    confirmed_sign: Optional[str] = None
    confirmed_digit: Optional[int] = None
    confirmed_box_h: float = 0.0
    infer_ms: float = 0.0
    fps: float = 0.0
    timestamp: float = 0.0


class SignDetectorWorker:
    def __init__(self, cfg: Dict[str, Any], frame_provider: Callable[[], Tuple[Optional[np.ndarray], float]]):
        self.cfg = dict(cfg)
        self._frame_provider = frame_provider
        self.imgsz: int = int(cfg.get("imgsz", 320))
        self.conf_thr: float = float(cfg.get("conf_thr", 0.42))
        self.iou_thr: float = float(cfg.get("iou_thr", 0.45))
        self.vote_window: int = int(cfg.get("vote_window", 5))
        self.vote_min: int = int(cfg.get("vote_min", 3))
        self.digit_min_score: float = float(cfg.get("digit_min_score", 0.45))

        self._digit_reader = GiratoriuDigitReader(size=32)
        self._net = None
        self._in_name = "in0"
        self._out_name = "out0"
        self._available = False

        self._lock = threading.Lock()
        self._snapshot = SignSnapshot()
        self._stopped = False
        self._thread: Optional[threading.Thread] = None

        self._sign_hist: deque[Optional[str]] = deque(maxlen=self.vote_window)
        self._digit_hist: deque[int] = deque(maxlen=7)

        self._load_ncnn()

    def _load_ncnn(self) -> None:
        model_dir = Path(self.cfg.get("model_dir", "best_ncnn_model"))
        param_file = model_dir / "model.ncnn.param"
        bin_file = model_dir / "model.ncnn.bin"
        if not param_file.exists() or not bin_file.exists():
            print(f"[SIGNS] ATENTIE: Nu gasesc {param_file} / {bin_file}. Detectorul de semne e dezactivat.")
            return
        try:
            import ncnn

            self._ncnn = ncnn
            self._net = ncnn.Net()
            self._net.opt.use_vulkan_compute = False
            self._net.opt.num_threads = int(self.cfg.get("num_threads", 4))
            self._net.load_param(str(param_file))
            self._net.load_model(str(bin_file))
            self._in_name = self._net.input_names()[0]
            self._out_name = self._net.output_names()[0]
            self._available = True
            print(
                f"[SIGNS] NCNN incarcat din {model_dir} "
                f"(in='{self._in_name}', out='{self._out_name}', threads={self._net.opt.num_threads})"
            )
        except Exception as exc:
            print(f"[SIGNS] Nu pot incarca NCNN ({exc}). Detectorul de semne e dezactivat.")

    def update_config(self, cfg: Dict[str, Any]) -> None:
        if "conf_thr" in cfg:
            self.conf_thr = float(cfg["conf_thr"])
        if "digit_min_score" in cfg:
            self.digit_min_score = float(cfg["digit_min_score"])

    def start(self) -> "SignDetectorWorker":
        self._stopped = False
        self._thread = threading.Thread(target=self._run_loop, name="SignNCNNThread", daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=1.5)

    def get_latest(self) -> SignSnapshot:
        with self._lock:
            return self._snapshot

    def clear_votes(self) -> None:
        with self._lock:
            self._sign_hist.clear()
            self._digit_hist.clear()

    def _letterbox(self, img: np.ndarray) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        r = min(self.imgsz / float(h), self.imgsz / float(w))
        new_w, new_h = int(round(w * r)), int(round(h * r))
        resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        dw = (self.imgsz - new_w) // 2
        dh = (self.imgsz - new_h) // 2
        padded = np.full((self.imgsz, self.imgsz, 3), 114, dtype=np.uint8)
        padded[dh:dh + new_h, dw:dw + new_w] = resized
        return padded, r, dw, dh

    def _infer_once(self, bgr_img: np.ndarray) -> List[SignDetection]:
        if not self._available:
            return []

        oh, ow = bgr_img.shape[:2]
        padded, r, dw, dh = self._letterbox(bgr_img)
        rgb_chw = np.ascontiguousarray(
            (padded[:, :, ::-1].astype(np.float32) * (1.0 / 255.0)).transpose(2, 0, 1)
        )
        mat_in = self._ncnn.Mat(rgb_chw)

        ex = self._net.create_extractor()
        ex.input(self._in_name, mat_in)
        ret, mat_out = ex.extract(self._out_name)
        if ret != 0:
            return []

        out = np.array(mat_out)
        if out.ndim == 3:
            out = out[0]
        if out.shape[0] < out.shape[1]:
            out = out.T

        scores_all = out[:, 4:]
        cls_ids = np.argmax(scores_all, axis=1)
        confs = scores_all[np.arange(len(out)), cls_ids]

        keep = confs >= self.conf_thr
        if not np.any(keep):
            return []

        out = out[keep]
        cls_ids = cls_ids[keep]
        confs = confs[keep]

        cx, cy, bw, bh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        x1 = np.clip((cx - bw / 2.0 - dw) / r, 0, ow)
        y1 = np.clip((cy - bh / 2.0 - dh) / r, 0, oh)
        x2 = np.clip((cx + bw / 2.0 - dw) / r, 0, ow)
        y2 = np.clip((cy + bh / 2.0 - dh) / r, 0, oh)

        boxes_xywh = np.stack([x1, y1, x2 - x1, y2 - y1], axis=1).tolist()
        idxs = cv2.dnn.NMSBoxes(boxes_xywh, confs.tolist(), self.conf_thr, self.iou_thr)
        if len(idxs) == 0:
            return []

        dets: List[SignDetection] = []
        for i in np.array(idxs).flatten():
            cid = int(cls_ids[i])
            name = CLASSES[cid] if cid < len(CLASSES) else str(cid)
            box = (float(x1[i]), float(y1[i]), float(x2[i]), float(y2[i]))
            digit, dscore = None, 0.0
            if name == "giratoriu":
                digit, dscore = self._digit_reader.read(bgr_img, box)
            dets.append(SignDetection(name=name, conf=float(confs[i]), xyxy=box, digit=digit, digit_score=dscore))

        # Sorteaza descrescator dupa aria box-ului (primul e semnul cel mai apropiat)
        dets.sort(key=lambda d: (d.xyxy[2] - d.xyxy[0]) * (d.xyxy[3] - d.xyxy[1]), reverse=True)
        return dets

    def _run_loop(self) -> None:
        last_ts = 0.0
        while not self._stopped:
            frame, ts = self._frame_provider()
            if frame is None or ts == last_ts:
                time.sleep(0.01)
                continue
            last_ts = ts

            t0 = time.perf_counter()
            dets = self._infer_once(frame)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fps = 1000.0 / max(dt_ms, 1.0)

            primary = dets[0] if dets else None
            self._sign_hist.append(primary.name if primary else None)
            if primary and primary.name == "giratoriu" and primary.digit is not None and primary.digit_score >= self.digit_min_score:
                self._digit_hist.append(primary.digit)

            valid = [s for s in self._sign_hist if s is not None]
            confirmed_sign: Optional[str] = None
            confirmed_digit: Optional[int] = None
            confirmed_box_h = 0.0

            if len(valid) >= self.vote_min:
                top_sign, votes = Counter(valid).most_common(1)[0]
                if votes >= self.vote_min:
                    confirmed_sign = top_sign
                    if primary and primary.name == confirmed_sign:
                        confirmed_box_h = primary.height_px
                    if confirmed_sign == "giratoriu" and self._digit_hist:
                        confirmed_digit = Counter(self._digit_hist).most_common(1)[0][0]
            elif not valid:
                self._digit_hist.clear()

            snap = SignSnapshot(
                detections=dets,
                confirmed_sign=confirmed_sign,
                confirmed_digit=confirmed_digit,
                confirmed_box_h=confirmed_box_h,
                infer_ms=dt_ms,
                fps=fps,
                timestamp=time.monotonic(),
            )
            with self._lock:
                self._snapshot = snap
