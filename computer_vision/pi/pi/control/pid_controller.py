"""
control/pid_controller.py
-------------------------
Regulator PD adaptiv cu gain scheduling (Kp, Kd, w_far, v_base ajustate live
in functie de curbura, zona tehnica si oscilatii) + filtru low-pass pe derivata.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from hardware.ir_sensors import IRReading
from vision.line_tracker import LineObservation


@dataclass
class PDCommand:
    left_pwm: float
    right_pwm: float
    v_base: float
    steer: float
    kp_eff: float
    kd_eff: float
    w_far_eff: float


class AdaptivePDController:
    def __init__(self, cfg: Dict[str, Any]):
        self.cfg = dict(cfg)
        self._prev_e: float = 0.0
        self._d_filt: float = 0.0
        self._prev_sign: int = 0
        self._osc_score: float = 0.0

    def update_config(self, cfg: Dict[str, Any]) -> None:
        self.cfg.update(cfg)

    def reset(self) -> None:
        self._prev_e = 0.0
        self._d_filt = 0.0
        self._prev_sign = 0
        self._osc_score = 0.0

    def compute(
        self,
        obs: Optional[LineObservation],
        dt: float,
        boost_active: bool = False,
        force_slow: bool = False,
        ir_reading: Optional[IRReading] = None,
        use_ir_primary: bool = True,
        camera_lookahead_assist: bool = False,
    ) -> PDCommand:
        ir_active = use_ir_primary and (ir_reading is not None)

        if ir_active:
            # MOD PRINCIPAL IR (L, C, R): directia e 100% din IR (zero lag, zero reflexii camera!)
            e_near = ir_reading.error if ir_reading.error is not None else self._prev_e
            e_far = e_near
            curv = (obs.curvature if (camera_lookahead_assist and obs is not None) else abs(e_near) * 0.6)
            tech_zone = (obs.tech_zone if (camera_lookahead_assist and obs is not None) else False)
        else:
            # Fallback doar camera (ex. --no-ir sau simulator)
            e_near = obs.e_near if (obs is not None and obs.e_near is not None) else self._prev_e
            e_far = obs.e_far if (obs is not None and obs.e_far is not None) else e_near
            curv = obs.curvature if obs is not None else 0.0
            tech_zone = obs.tech_zone if obs is not None else False

        # Detectie oscilatii rapide (schimbari dese de semn ale erorii)
        sgn = 1 if e_near > 0.06 else (-1 if e_near < -0.06 else 0)
        if sgn != 0 and self._prev_sign != 0 and sgn != self._prev_sign:
            self._osc_score = min(1.0, self._osc_score + 0.30)
        else:
            self._osc_score *= 0.92
        if sgn != 0:
            self._prev_sign = sgn

        v_max = float(self.cfg.get("v_max", 70.0))
        v_slow = float(self.cfg.get("v_slow", 28.0))
        v_boost = float(self.cfg.get("v_boost", 95.0))
        k_curve = float(self.cfg.get("k_curve", 48.0))
        k_err = float(self.cfg.get("k_err", 24.0))
        kp_base = float(self.cfg.get("kp_base", 62.0))
        kd_base = float(self.cfg.get("kd_base", 20.0))
        w_far_normal = float(self.cfg.get("w_far_normal", 0.22))

        # 1. Viteza adaptiva & pondere Lookahead (in mod IR principal, w_far = 0.0!)
        if force_slow or tech_zone:
            v_base = v_slow
            w_far = 0.0
        elif boost_active:
            v_base = v_boost
            w_far = 0.0 if ir_active else w_far_normal
        else:
            v_base = v_max - k_curve * curv - k_err * abs(e_near)
            v_base = max(v_slow, min(v_max, v_base))
            w_far = 0.0 if ir_active else (w_far_normal if (obs is not None and obs.e_far is not None) else 0.0)

        # 2. Gain scheduling: Kp mai mic la viteza mare, mai mare in curbe; Kd creste la oscilatii
        speed_ratio = (v_base - v_slow) / max(v_max - v_slow, 1.0)
        speed_ratio = max(0.0, min(1.2, speed_ratio))
        kp_eff = kp_base * (1.15 - 0.25 * speed_ratio) + (8.0 if ir_active else 12.0) * abs(e_near)
        kd_eff = kd_base * (0.85 + 0.35 * speed_ratio) + 10.0 * self._osc_score

        # 3. Eroare combinata + derivata filtrata (normalizata la dt real, indiferent daca bucla e 30Hz sau 150Hz!)
        e = (1.0 - w_far) * e_near + w_far * e_far
        dt_safe = max(dt, 0.002)
        raw_d = (e - self._prev_e) / dt_safe
        alpha = min(0.55, dt_safe / 0.020)  # Constant de timp ~20ms -> identic la 30Hz si 150Hz
        self._d_filt = (1.0 - alpha) * self._d_filt + alpha * (raw_d * 0.033)
        self._prev_e = e

        steer = kp_eff * e + kd_eff * self._d_filt
        left_pwm = max(-60.0, min(100.0, v_base + steer))
        right_pwm = max(-60.0, min(100.0, v_base - steer))

        return PDCommand(
            left_pwm=left_pwm,
            right_pwm=right_pwm,
            v_base=v_base,
            steer=steer,
            kp_eff=kp_eff,
            kd_eff=kd_eff,
            w_far_eff=w_far,
        )
