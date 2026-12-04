"""
hardware/motors.py
------------------
Control diferential pentru 2 motoare DC pe Raspberry Pi (Pi 4 & Pi 5 via gpiozero).
- Suporta atat drivere cu 3 pini/motor (L298N, TB6612: IN1, IN2, ENA/PWM),
  cat si drivere cu 2 pini/motor (DRV8833, MX1508: seteaza left_ena/right_enb = null).
- Include:
  * invert_left / invert_right (daca un motor e legat invers)
  * left_trim / right_trim (calibrare linie dreapta fara encodere)
  * pwm_min_move (compensare deadzone)
  * max_pwm_step (limitare rampa / slew-rate pe parchet)
  * mod dry_run automat pe Windows sau cand rulezi cu --no-motors
"""

from __future__ import annotations

from typing import Any, Dict, Optional


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, val))


class _SingleHBridgeMotor:
    """Controleaza 1 motor DC cu IN1/IN2 digital + pin dedicat PWM (L298N / TB6612FNG)."""

    def __init__(self, in1_pin: int, in2_pin: int, pwm_pin: Optional[int], freq: int = 1000):
        from gpiozero import DigitalOutputDevice, PWMOutputDevice

        self._in1 = DigitalOutputDevice(in1_pin)
        self._in2 = DigitalOutputDevice(in2_pin)
        self._pwm = PWMOutputDevice(pwm_pin, frequency=freq) if pwm_pin is not None else None

    def set(self, val: float) -> None:
        """val in [-1.0, +1.0]."""
        val = _clamp(val, -1.0, 1.0)
        if abs(val) < 0.01:
            self._in1.off()
            self._in2.off()
            if self._pwm is not None:
                self._pwm.value = 0.0
        elif val > 0:
            self._in1.on()
            self._in2.off()
            if self._pwm is not None:
                self._pwm.value = val
        else:
            self._in1.off()
            self._in2.on()
            if self._pwm is not None:
                self._pwm.value = abs(val)

    def close(self) -> None:
        self.set(0.0)
        self._in1.close()
        self._in2.close()
        if self._pwm is not None:
            self._pwm.close()


class MotorController:
    def __init__(self, cfg: Dict[str, Any], dry_run: bool = False):
        self.cfg: Dict[str, Any] = dict(cfg)
        self.dry_run: bool = dry_run
        self.armed: bool = False  # Siguranta: motoarele nu pleaca pana nu sunt armate

        self._cur_left: float = 0.0
        self._cur_right: float = 0.0
        self._left_motor: Optional[_SingleHBridgeMotor] = None
        self._right_motor: Optional[_SingleHBridgeMotor] = None

        if not self.dry_run:
            self._init_gpio()
        else:
            print("[MOTORS] Pornit in modul DRY-RUN (fara comanda fizica GPIO).")

    def _init_gpio(self) -> None:
        try:
            freq = int(self.cfg.get("pwm_freq", 1000))
            l_ena = self.cfg.get("left_ena")
            r_enb = self.cfg.get("right_enb")
            self._left_motor = _SingleHBridgeMotor(
                int(self.cfg["left_in1"]),
                int(self.cfg["left_in2"]),
                int(l_ena) if l_ena is not None else None,
                freq=freq,
            )
            self._right_motor = _SingleHBridgeMotor(
                int(self.cfg["right_in3"]),
                int(self.cfg["right_in4"]),
                int(r_enb) if r_enb is not None else None,
                freq=freq,
            )
            print(
                f"[MOTORS] GPIO initializat (M1/L: IN={self.cfg['left_in1']}/{self.cfg['left_in2']} PWM={l_ena}, "
                f"M2/R: IN={self.cfg['right_in3']}/{self.cfg['right_in4']} PWM={r_enb} @ {freq}Hz)"
            )
        except Exception as exc:
            print(f"[MOTORS] Nu pot initializa GPIO ({exc}) -> trec automat in DRY-RUN.")
            self.dry_run = True

    def update_config(self, cfg: Dict[str, Any]) -> None:
        """Actualizeaza live parametrii software (trim, deadzone, slew-rate, invert, swap)."""
        for key in ("swap_left_right", "invert_left", "invert_right", "left_trim", "right_trim", "pwm_min_move", "max_pwm_step"):
            if key in cfg:
                self.cfg[key] = cfg[key]

    def arm(self) -> None:
        self.armed = True
        print("[MOTORS] ARMED (motoare active)")

    def disarm(self) -> None:
        self.armed = False
        self.emergency_stop()
        print("[MOTORS] DISARMED (motoare oprite)")

    def _apply_deadzone(self, pct: float) -> float:
        """Rescaleaza liniar (0..100] -> [pwm_min_move..100] ca sa pastreze finetea virajului la viteze mici."""
        if abs(pct) < 2.0:
            return 0.0
        min_move = float(self.cfg.get("pwm_min_move", 22.0))
        sign = 1.0 if pct > 0 else -1.0
        mag = min(100.0, abs(pct))
        scaled = min_move + (100.0 - min_move) * (mag / 100.0)
        return sign * scaled

    def _slew_limit(self, current: float, target: float) -> float:
        max_step = float(self.cfg.get("max_pwm_step", 20.0))
        if max_step <= 0:
            return target
        delta = _clamp(target - current, -max_step, max_step)
        return current + delta

    def set_pwm(self, left_pct: float, right_pct: float, bypass_slew: bool = False) -> tuple[float, float]:
        """
        Seteaza comanda PWM in procente [-100.0, +100.0] pentru stanga si dreapta.
        Returneaza valorile efective aplicate dupa trim, deadzone si slew-rate.
        """
        if not self.armed:
            self._write_raw(0.0, 0.0)
            self._cur_left = 0.0
            self._cur_right = 0.0
            return 0.0, 0.0

        # 1. Trim pentru compensare fara encodere
        l_target = _clamp(left_pct * float(self.cfg.get("left_trim", 1.0)), -100.0, 100.0)
        r_target = _clamp(right_pct * float(self.cfg.get("right_trim", 1.0)), -100.0, 100.0)

        # 2. Compensare deadzone
        l_target = self._apply_deadzone(l_target)
        r_target = self._apply_deadzone(r_target)

        # 3. Limitare rampa (slew-rate) pentru aderenta lina pe parchet
        if bypass_slew:
            self._cur_left = l_target
            self._cur_right = r_target
        else:
            self._cur_left = self._slew_limit(self._cur_left, l_target)
            self._cur_right = self._slew_limit(self._cur_right, r_target)

        # 4. Inversare polaritate software daca un motor e legat invers
        l_hw = -self._cur_left if self.cfg.get("invert_left", False) else self._cur_left
        r_hw = -self._cur_right if self.cfg.get("invert_right", False) else self._cur_right

        self._write_raw(l_hw, r_hw)
        return self._cur_left, self._cur_right

    def _write_raw(self, left_pct: float, right_pct: float) -> None:
        if self.dry_run:
            return
        if self.cfg.get("swap_left_right", False):
            left_pct, right_pct = right_pct, left_pct
        if self._left_motor is not None:
            self._left_motor.set(left_pct / 100.0)
        if self._right_motor is not None:
            self._right_motor.set(right_pct / 100.0)

    def emergency_stop(self) -> None:
        """Oprire imediata (fara slew-rate)."""
        self._cur_left = 0.0
        self._cur_right = 0.0
        self._write_raw(0.0, 0.0)

    def close(self) -> None:
        self.emergency_stop()
        if self._left_motor is not None:
            self._left_motor.close()
        if self._right_motor is not None:
            self._right_motor.close()

    @property
    def current_pwm(self) -> tuple[float, float]:
        return self._cur_left, self._cur_right
