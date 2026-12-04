"""
hardware/camera.py
------------------
Captura video fara lag pe thread separat.
- Pe Raspberry Pi cu PiCamera2: rotire 180° direct din hardware (ISP, 0% CPU).
- Fallback automat pe webcam USB (OpenCV) cu cv2.ROTATE_180.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, Optional

import cv2
import numpy as np


class CameraStream:
    def __init__(self, cfg: Dict[str, Any]):
        self.width: int = int(cfg.get("width", 640))
        self.height: int = int(cfg.get("height", 480))
        self.rotate_180: bool = bool(cfg.get("rotate_180", True))
        self.swap_rb: bool = bool(cfg.get("swap_rb", False))
        self.use_usb: bool = bool(cfg.get("use_usb", False))
        self.usb_index: int = int(cfg.get("usb_index", 0))

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_ts: float = 0.0
        self._stopped: bool = False
        self._use_picam: bool = False
        self._picam = None
        self._cap = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> "CameraStream":
        if not self.use_usb:
            try:
                from libcamera import Transform
                from picamera2 import Picamera2

                self._picam = Picamera2()
                transform = Transform(hflip=self.rotate_180, vflip=self.rotate_180)
                picam_cfg = self._picam.create_preview_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"},
                    transform=transform,
                )
                self._picam.configure(picam_cfg)
                self._picam.start()
                self._use_picam = True
                print(
                    f"[CAM] PiCamera2 pornita ({self.width}x{self.height}, "
                    f"rotate_180={self.rotate_180}, swap_rb={self.swap_rb})"
                )
            except Exception as exc:
                print(f"[CAM] PiCamera2 indisponibila ({exc}), trec pe camera USB...")

        if not self._use_picam:
            self._cap = cv2.VideoCapture(self.usb_index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if not self._cap.isOpened():
                raise RuntimeError(f"Nu pot deschide camera USB (index={self.usb_index})!")
            print(
                f"[CAM] Camera USB pornita (index={self.usb_index}, "
                f"{self.width}x{self.height}, rotate_180={self.rotate_180})"
            )

        self._stopped = False
        self._thread = threading.Thread(target=self._capture_loop, name="CameraThread", daemon=True)
        self._thread.start()
        return self

    def _capture_loop(self) -> None:
        while not self._stopped:
            if self._use_picam:
                frame = self._picam.capture_array()
                if self.swap_rb:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            else:
                ok, frame = self._cap.read()
                if not ok or frame is None:
                    time.sleep(0.01)
                    continue
                if self.rotate_180:
                    frame = cv2.rotate(frame, cv2.ROTATE_180)
                if self.swap_rb:
                    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

            now = time.monotonic()
            with self._lock:
                self._frame = frame
                self._frame_ts = now

    def read(self) -> tuple[Optional[np.ndarray], float]:
        """Returneaza o copie a ultimului cadru BGR si timestamp-ul lui monotonic."""
        with self._lock:
            if self._frame is None:
                return None, 0.0
            return self._frame.copy(), self._frame_ts

    def stop(self) -> None:
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._use_picam and self._picam is not None:
            try:
                self._picam.stop()
            except Exception:
                pass
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass

    def __enter__(self) -> "CameraStream":
        return self.start()

    def __exit__(self, *_args) -> None:
        self.stop()
