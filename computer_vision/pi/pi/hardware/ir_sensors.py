"""
hardware/ir_sensors.py
----------------------
Modul pentru bara cu 3 senzori IR (L - Stanga, C - Centru, R - Dreapta) pe Raspberry Pi.
- Foloseste `gpiozero.DigitalInputDevice` (compatibil Pi 4 & Pi 5).
- Parametrul `black_is_high` din config.json permite adaptarea imediata indiferent
  daca senzorii tai dau 1 (HIGH) sau 0 (LOW) pe banda neagra.
- Returneaza eroare normalizata in [-1.0, +1.0], pattern ("010", "111", "000" etc.)
  si flag-uri directe pentru intersectii (`all_black`) si linie pierduta (`all_white`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class IRReading:
    left: bool          # True = vede banda neagra
    center: bool
    right: bool
    pattern: str        # Ex: "010", "110", "111", "000"
    error: Optional[float]  # -1.0 (stanga) .. 0.0 (centru) .. +1.0 (dreapta); None la "000"
    all_black: bool     # "111" -> intersectie T / colt 90° / ramificatie giratoriu / linie finish
    all_white: bool     # "000" -> capat zig-zag / linie pierduta
    branch_left: bool   # "110" sau "111"
    branch_right: bool  # "011" sau "111"


class IRLineArray:
    def __init__(self, cfg: Dict[str, Any], dry_run: bool = False):
        self.cfg = dict(cfg)
        self.enabled: bool = bool(cfg.get("enabled", True))
        self.black_is_high: bool = bool(cfg.get("black_is_high", True))
        self.dry_run: bool = dry_run or (not self.enabled)

        self._dev_l = None
        self._dev_c = None
        self._dev_r = None
        self._last_dir: int = 1  # -1 stanga, +1 dreapta (ultima parte unde a fost vazuta banda)

        if not self.dry_run:
            self._init_gpio()
        else:
            print("[IR] Pornit in modul DRY-RUN / dezactivat.")

    def _init_gpio(self) -> None:
        try:
            from gpiozero import DigitalInputDevice

            pull_up = bool(self.cfg.get("pull_up", False))
            self._dev_l = DigitalInputDevice(int(self.cfg["left_pin"]), pull_up=pull_up)
            self._dev_c = DigitalInputDevice(int(self.cfg["center_pin"]), pull_up=pull_up)
            self._dev_r = DigitalInputDevice(int(self.cfg["right_pin"]), pull_up=pull_up)
            print(
                f"[IR] 3 senzori IR initializati (L={self.cfg['left_pin']}, "
                f"C={self.cfg['center_pin']}, R={self.cfg['right_pin']}, black_is_high={self.black_is_high})"
            )
        except Exception as exc:
            print(f"[IR] Nu pot initializa GPIO IR ({exc}) -> trec in DRY-RUN.")
            self.dry_run = True

    def update_config(self, cfg: Dict[str, Any]) -> None:
        self.cfg.update(cfg)
        if "black_is_high" in cfg:
            self.black_is_high = bool(cfg["black_is_high"])

    @property
    def last_dir(self) -> int:
        return self._last_dir

    def _is_black(self, dev) -> bool:
        val = bool(dev.value)
        return val if self.black_is_high else (not val)

    def read(self) -> Optional[IRReading]:
        """Citeste instant cei 3 senzori IR. Returneaza None in modul dry_run."""
        if self.dry_run or self._dev_l is None:
            return None

        l = self._is_black(self._dev_l)
        c = self._is_black(self._dev_c)
        r = self._is_black(self._dev_r)
        return self.from_bits(l, c, r)

    def from_bits(self, l: bool, c: bool, r: bool) -> IRReading:
        """Construieste un IRReading din 3 valori bool (util si in simulare / teste)."""
        pattern = f"{int(l)}{int(c)}{int(r)}"
        all_black = l and c and r
        all_white = (not l) and (not c) and (not r)

        # Calculeaza eroarea ponderata [-1.0 .. +1.0]
        # Negative = banda in STANGA (vireaza stanga); Pozitive = banda in DREAPTA (vireaza dreapta)
        if pattern == "010":
            err = 0.0
        elif pattern == "110":
            err = -0.50
        elif pattern == "100":
            err = -1.00
        elif pattern == "011":
            err = 0.50
        elif pattern == "001":
            err = 1.00
        elif pattern == "111":
            err = 0.0
        elif pattern == "101":
            # Rar: doua benzi la intersectie Y/V -> mergem pe ultima directie sau centru
            err = 0.0
        else:
            err = None

        if err is not None and abs(err) >= 0.45:
            self._last_dir = 1 if err > 0 else -1

        return IRReading(
            left=l,
            center=c,
            right=r,
            pattern=pattern,
            error=err,
            all_black=all_black,
            all_white=all_white,
            branch_left=(l and c),
            branch_right=(r and c),
        )

    def close(self) -> None:
        for dev in (self._dev_l, self._dev_c, self._dev_r):
            if dev is not None:
                try:
                    dev.close()
                except Exception:
                    pass
