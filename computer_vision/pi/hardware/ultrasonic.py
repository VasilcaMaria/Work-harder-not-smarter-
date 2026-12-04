"""
hardware/ultrasonic.py
----------------------
Modul non-blocking pentru senzorul de distanta cu ultrasunete (HC-SR04) pe Raspberry Pi.
- Ruleaza pe un thread separat (~15-20 Hz) ca sa NU blocheze bucla rapida de control.
- Foloseste `gpiozero.DistanceSensor` (compatibil Pi 4 & Pi 5 via lgpio).
- Aplica filtru median pe ultimele 3 masuratori ca sa elimine spike-urile false ale HC-SR04.
- Include histereza (`stop_cm` vs `clear_cm`) pentru detectia stabila de obstacole.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from statistics import median
from typing import Any, Dict, Optional


@dataclass
class UltrasonicReading:
    distance_cm: float
    obstacle: bool
    valid: bool
    timestamp: float


class UltrasonicSensor:
    def __init__(self, cfg: Dict[str, Any], dry_run: bool = False):
        self.cfg = dict(cfg)
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.stop_cm: float = float(cfg.get("stop_cm", 18.0))
        self.clear_cm: float = float(cfg.get("clear_cm", 24.0))
        self.max_distance_m: float = float(cfg.get("max_distance_cm", 200.0)) / 100.0
        self.sample_hz: float = float(cfg.get("sample_hz", 18.0))
        self.dry_run: bool = dry_run or (not self.enabled)

        self._sensor = None
        self._lock = threading.Lock()
        self._stopped = False
        self._thread: Optional[threading.Thread] = None
        self._window: deque[float] = deque(maxlen=3)
        self._obstacle_active: bool = False
        self._reading = UltrasonicReading(distance_cm=999.0, obstacle=False, valid=False, timestamp=0.0)

        if not self.dry_run:
            self._init_gpio()
        else:
            print("[US] Pornit in modul DRY-RUN / dezactivat.")

    def _init_gpio(self) -> None:
        try:
            from gpiozero import DistanceSensor

            trig = int(self.cfg["trig_pin"])
            echo = int(self.cfg["echo_pin"])
            self._sensor = DistanceSensor(
                echo=echo,
                trigger=trig,
                max_distance=self.max_distance_m,
                queue_len=1,
            )
            print(
                f"[US] HC-SR04 initializat (TRIG={trig}, ECHO={echo}, "
                f"stop<{self.stop_cm}cm, clear>{self.clear_cm}cm)"
            )
        except Exception as exc:
            print(f"[US] Nu pot initializa HC-SR04 ({exc}) -> trec in DRY-RUN.")
            self.dry_run = True

    def update_config(self, cfg: Dict[str, Any]) -> None:
        self.cfg.update(cfg)
        if "stop_cm" in cfg:
            self.stop_cm = float(cfg["stop_cm"])
        if "clear_cm" in cfg:
            self.clear_cm = float(cfg["clear_cm"])

    def start(self) -> "UltrasonicSensor":
        if self.dry_run or self._sensor is None:
            return self
        self._stopped = False
        self._thread = threading.Thread(target=self._loop, name="UltrasonicThread", daemon=True)
        self._thread.start()
        return self

    def _loop(self) -> None:
        period = 1.0 / max(self.sample_hz, 2.0)
        while not self._stopped:
            t0 = time.monotonic()
            try:
                dist_cm = float(self._sensor.distance) * 100.0
                if 2.0 <= dist_cm <= self.max_distance_m * 100.0:
                    self._window.append(dist_cm)
                    filtered = float(median(self._window))
                    # Histereza: activeaza sub stop_cm, dezactiveaza abia peste clear_cm
                    if not self._obstacle_active and filtered <= self.stop_cm:
                        self._obstacle_active = True
                    elif self._obstacle_active and filtered >= self.clear_cm:
                        self._obstacle_active = False

                    with self._lock:
                        self._reading = UltrasonicReading(
                            distance_cm=filtered,
                            obstacle=self._obstacle_active,
                            valid=True,
                            timestamp=time.monotonic(),
                        )
            except Exception:
                pass

            elapsed = time.monotonic() - t0
            if elapsed < period:
                time.sleep(period - elapsed)

    def read(self) -> UltrasonicReading:
        with self._lock:
            return self._reading

    def stop(self) -> None:
        self._stopped = True
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._sensor is not None:
            try:
                self._sensor.close()
            except Exception:
                pass
