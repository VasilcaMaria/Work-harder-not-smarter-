"""
control/state_machine.py
------------------------
Logica completa a cursei pe traseul din concurs:
  WAIT_GREEN -> FOLLOW <-> ADVANCE -> PIVOT
                  |-> REFUEL (benzinarie)
                  |-> ROUNDABOUT (giratoriu 2/3/4 ture)
                  |-> BOOST (fulger)
                  |-> JUNCTION override (dreapta / stanga)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, Optional

from control.pid_controller import AdaptivePDController
from hardware.ir_sensors import IRReading
from hardware.ultrasonic import UltrasonicReading
from vision.green_start import GreenResult
from vision.line_tracker import LineObservation
from vision.sign_detector import SignSnapshot


@dataclass
class RaceAction:
    state: str
    left_pwm: float
    right_pwm: float
    branch_mode: str
    bypass_slew: bool = False
    info: str = ""
    kp_eff: float = 0.0
    kd_eff: float = 0.0
    v_base: float = 0.0
    w_far_eff: float = 0.0


class RaceStateMachine:
    def __init__(
        self,
        ctrl_cfg: Dict[str, Any],
        sign_cfg: Dict[str, Any],
        ir_cfg: Optional[Dict[str, Any]] = None,
        us_cfg: Optional[Dict[str, Any]] = None,
        skip_green: bool = False,
    ):
        self.cfg = dict(ctrl_cfg)
        self.ir_cfg = dict(ir_cfg or {})
        self.us_cfg = dict(us_cfg or {})
        self.use_ir_primary: bool = bool(self.ir_cfg.get("use_ir_primary", True))
        self.camera_lookahead_assist: bool = bool(self.ir_cfg.get("camera_lookahead_assist", False))
        self.prepare_min_box_h = float(sign_cfg.get("prepare_min_box_h", 42))
        self.trigger_min_box_h = float(sign_cfg.get("trigger_min_box_h", 55))
        self.pd = AdaptivePDController(ctrl_cfg)

        self.state: str = "FOLLOW" if skip_green else "WAIT_GREEN"
        self._state_until: float = 0.0
        self._pivot_start: float = 0.0
        self._corner_cooldown_until: float = 0.0
        self._corner_streak: int = 0
        self._ir_junc_streak: int = 0

        self._turn_dir: int = 1
        self._ir_last_dir: int = 1
        self._pending_sign_dir: Optional[int] = None  # +1 dreapta, -1 stanga
        self._pending_sign_until: float = 0.0

        # Stari speciale pentru obstacol (ultrasunete)
        self._avoid_phase: int = 0
        self._avoid_dir: int = -1  # -1 ocolire stanga, +1 ocolire dreapta

        # Stari speciale pentru semne
        self._boost_until: float = 0.0
        self._refuel_cooldown_until: float = 0.0
        self._roundabout_target_laps: int = int(ctrl_cfg.get("giratoriu_default_laps", 4))
        self._roundabout_pending: bool = False
        self._roundabout_pending_until: float = 0.0
        self._enter_roundabout_after_pivot: bool = False
        self._roundabout_junctions: int = 0
        self._roundabout_junc_cooldown: float = 0.0
        self._roundabout_exiting: bool = False
        self._roundabout_exit_clear_since: Optional[float] = None

    def update_config(
        self,
        ctrl_cfg: Dict[str, Any],
        sign_cfg: Dict[str, Any],
        ir_cfg: Optional[Dict[str, Any]] = None,
        us_cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.cfg.update(ctrl_cfg)
        if ir_cfg is not None:
            self.ir_cfg.update(ir_cfg)
            self.use_ir_primary = bool(self.ir_cfg.get("use_ir_primary", True))
            self.camera_lookahead_assist = bool(self.ir_cfg.get("camera_lookahead_assist", False))
        if us_cfg is not None:
            self.us_cfg.update(us_cfg)
        if "prepare_min_box_h" in sign_cfg:
            self.prepare_min_box_h = float(sign_cfg["prepare_min_box_h"])
        if "trigger_min_box_h" in sign_cfg:
            self.trigger_min_box_h = float(sign_cfg["trigger_min_box_h"])
        self.pd.update_config(ctrl_cfg)

    def force_start(self) -> None:
        """Permite pornirea manuala din panoul web (sare peste WAIT_GREEN)."""
        if self.state == "WAIT_GREEN":
            self.state = "FOLLOW"
            self.pd.reset()
            print("[RACE] Start fortat manual -> FOLLOW")

    def reset(self, skip_green: bool = False) -> None:
        self.state = "FOLLOW" if skip_green else "WAIT_GREEN"
        self.pd.reset()
        self._corner_streak = 0
        self._pending_sign_dir = None
        self._pending_sign_until = 0.0
        self._boost_until = 0.0
        self._roundabout_pending = False
        self._roundabout_pending_until = 0.0
        self._enter_roundabout_after_pivot = False
        self._roundabout_junctions = 0
        self._roundabout_exiting = False
        self._roundabout_exit_clear_since = None

    def desired_branch_mode(self) -> str:
        if self.state == "ROUNDABOUT":
            return "OUTER_CW" if self._roundabout_exiting else "INNER_CW"
        if self._pending_sign_dir == 1:
            return "RIGHT"
        if self._pending_sign_dir == -1:
            return "LEFT"
        return "CENTER"

    def _consume_signs(self, snap: SignSnapshot, now: float) -> None:
        # Expira semnele in asteptare daca au fost vazute din fundal si nu au fost folosite
        if self._pending_sign_dir is not None and now > self._pending_sign_until:
            self._pending_sign_dir = None
        if self._roundabout_pending and now > self._roundabout_pending_until:
            self._roundabout_pending = False

        sign = snap.confirmed_sign
        if not sign:
            return

        timeout_s = float(self.cfg.get("pending_sign_timeout_s", 6.0))
        close_prepare = snap.confirmed_box_h >= self.prepare_min_box_h
        close_trigger = snap.confirmed_box_h >= self.trigger_min_box_h

        if sign == "fulger" and close_trigger and self._pending_sign_dir is None:
            self._boost_until = now + float(self.cfg.get("boost_max_s", 4.0))

        elif sign == "dreapta" and close_prepare:
            self._boost_until = 0.0
            self._pending_sign_dir = 1
            self._pending_sign_until = now + timeout_s

        elif sign == "stanga" and close_prepare:
            self._boost_until = 0.0
            self._pending_sign_dir = -1
            self._pending_sign_until = now + timeout_s

        elif sign == "benzinarie" and close_trigger and now >= self._refuel_cooldown_until:
            self._boost_until = 0.0
            self.state = "REFUEL"
            stop_s = float(self.cfg.get("refuel_stop_s", 2.0))
            self._state_until = now + stop_s
            self._refuel_cooldown_until = now + stop_s + 6.0

        elif sign == "giratoriu" and close_prepare:
            self._boost_until = 0.0
            self._roundabout_pending = True
            self._roundabout_pending_until = now + timeout_s
            if snap.confirmed_digit in (2, 3, 4):
                self._roundabout_target_laps = snap.confirmed_digit

    def step(
        self,
        obs: Optional[LineObservation],
        sign_snap: SignSnapshot,
        green_res: Optional[GreenResult],
        dt: float,
        now: Optional[float] = None,
        ir_reading: Optional[IRReading] = None,
        us_reading: Optional[UltrasonicReading] = None,
    ) -> RaceAction:
        now = time.monotonic() if now is None else now
        ir_active = self.use_ir_primary and (ir_reading is not None)
        if ir_active:
            if ir_reading.left and not ir_reading.right:
                self._ir_last_dir = -1
            elif ir_reading.right and not ir_reading.left:
                self._ir_last_dir = 1

        # 0. Asteptare ecran verde la Start (asistare video)
        if self.state == "WAIT_GREEN":
            if green_res is not None and green_res.confirmed:
                self.state = "FOLLOW"
                self.pd.reset()
                print("[RACE] Ecran verde confirmat -> START!")
            else:
                streak = green_res.streak if green_res else 0
                return RaceAction("WAIT_GREEN", 0.0, 0.0, "CENTER", bypass_slew=True, info=f"asteapta verde ({streak})")

        # 0.5 Protectie / ocolire obstacol (ultrasunete HC-SR04)
        if self.state == "OBSTACLE_AVOID":
            pwm = float(self.us_cfg.get("avoid_pwm", 38.0))
            turn_s = float(self.us_cfg.get("avoid_turn_ms", 420)) / 1000.0
            fwd_s = float(self.us_cfg.get("avoid_forward_ms", 650)) / 1000.0
            line_found = (ir_active and not ir_reading.all_white) or ((not ir_active) and obs is not None and obs.e_near is not None)

            if self._avoid_phase == 0:
                if now >= self._state_until:
                    self._avoid_phase = 1
                    self._state_until = now + fwd_s
                return RaceAction("OBSTACLE_AVOID", self._avoid_dir * pwm, -self._avoid_dir * pwm, "CENTER", bypass_slew=True, info="ocolire: pivot 1")
            elif self._avoid_phase == 1:
                if now >= self._state_until:
                    self._avoid_phase = 2
                    self._state_until = now + turn_s
                return RaceAction("OBSTACLE_AVOID", pwm, pwm, "CENTER", info="ocolire: inainte")
            elif self._avoid_phase == 2:
                if now >= self._state_until:
                    self._avoid_phase = 3
                    self._state_until = now + 2.5
                return RaceAction("OBSTACLE_AVOID", -self._avoid_dir * pwm, self._avoid_dir * pwm, "CENTER", bypass_slew=True, info="ocolire: pivot 2")
            else:
                if line_found or now >= self._state_until:
                    self.state = "FOLLOW"
                    self.pd.reset()
                return RaceAction("OBSTACLE_AVOID", pwm * 0.85, pwm * 0.85, "CENTER", info="ocolire: cauta linia")

        if us_reading is not None and us_reading.valid and us_reading.obstacle and self.state not in ("REFUEL",):
            us_mode = str(self.us_cfg.get("mode", "stop")).lower()
            if us_mode in ("avoid_left", "avoid_right"):
                self._avoid_dir = -1 if us_mode == "avoid_left" else 1
                self._avoid_phase = 0
                self._state_until = now + float(self.us_cfg.get("avoid_turn_ms", 420)) / 1000.0
                self.state = "OBSTACLE_AVOID"
                return RaceAction("OBSTACLE_AVOID", 0.0, 0.0, "CENTER", bypass_slew=True, info=f"obstacol {us_reading.distance_cm:.0f}cm -> ocolire")
            return RaceAction("OBSTACLE_STOP", 0.0, 0.0, "CENTER", bypass_slew=True, info=f"OBSTACOL {us_reading.distance_cm:.1f} cm!")

        # Proceseaza semnele YOLO confirmate (asistare video high-level)
        if self.state in ("FOLLOW", "ROUNDABOUT"):
            self._consume_signs(sign_snap, now)

        # 1. Oprire temporara la Benzinarie
        if self.state == "REFUEL":
            rem = self._state_until - now
            if rem <= 0.0:
                self.state = "FOLLOW"
                self.pd.reset()
            else:
                return RaceAction("REFUEL", 0.0, 0.0, "CENTER", bypass_slew=True, info=f"benzinarie {rem:.1f}s")

        # 2. ADVANCE scurt inainte de pivot
        if self.state == "ADVANCE":
            if now >= self._state_until:
                self.state = "PIVOT"
                self._pivot_start = now
            else:
                adv_pwm = float(self.cfg.get("advance_pwm", 24.0))
                return RaceAction("ADVANCE", adv_pwm, adv_pwm, "CENTER", info=f"advance -> {'R' if self._turn_dir > 0 else 'L'}")

        # 3. PIVOT pe loc — cand IR e principal, opreste FIX cand senzorul C prinde banda!
        if self.state == "PIVOT":
            elapsed_ms = (now - self._pivot_start) * 1000.0
            min_ms = float(self.cfg.get("pivot_min_ms", 180 if ir_active else 260))
            max_ms = float(self.cfg.get("max_pivot_ms", 2000))

            if ir_active:
                ir_locked = ir_reading.center and (not ir_reading.all_black)
                exit_normal = (elapsed_ms >= min_ms) and ir_locked
                exit_fallback = (elapsed_ms >= max(750.0, min_ms * 3.0)) and (not ir_reading.all_white)
                near_line = not ir_reading.all_white
            else:
                mid_aligned = (obs is not None and obs.e_mid is not None) and (abs(obs.e_mid) < 0.28)
                near_has_line = obs is not None and obs.e_near is not None
                near_centered = near_has_line and (abs(obs.e_near) < 0.25)
                exit_normal = (elapsed_ms >= min_ms) and mid_aligned and near_has_line
                exit_fallback = (elapsed_ms >= max(900.0, min_ms * 3.0)) and near_centered
                near_line = obs is not None and obs.e_mid is not None and abs(obs.e_mid) < 0.55

            if exit_normal or exit_fallback or (elapsed_ms >= max_ms):
                self.state = "ROUNDABOUT" if self._enter_roundabout_after_pivot else "FOLLOW"
                self._enter_roundabout_after_pivot = False
                self._corner_streak = 0
                self._ir_junc_streak = 0
                self._corner_cooldown_until = now + float(self.cfg.get("corner_cooldown_ms", 350)) / 1000.0
                self.pd.reset()
            else:
                fast_p = float(self.cfg.get("pivot_pwm_fast", 44.0))
                slow_p = float(self.cfg.get("pivot_pwm_slow", 26.0))
                spin = slow_p if near_line else fast_p
                l_pwm = self._turn_dir * spin
                r_pwm = -self._turn_dir * spin
                dir_lbl = "DREAPTA" if self._turn_dir > 0 else "STANGA"
                return RaceAction("PIVOT", l_pwm, r_pwm, "CENTER", bypass_slew=True, info=f"pivot {dir_lbl}")

        # Semnal de ramificatie (T/Y): in mod IR principal, STRICT pe IR (111 sau 110 pe exterior in giratoriu)
        # — zero interferente de la umbrele din camera!
        if ir_active:
            raw_junc = ir_reading.all_black or (self.state == "ROUNDABOUT" and ir_reading.branch_left)
            self._ir_junc_streak = (self._ir_junc_streak + 1) if raw_junc else 0
            junc_ticks = int(self.ir_cfg.get("ir_junction_confirm_ticks", 2))
            is_junction = self._ir_junc_streak >= junc_ticks
        else:
            is_junction = (obs is not None) and obs.junction_detected

        # 4. GIRATORIU: urmareste cercul pe IR, numara ramificatiile si iese la tura tinta (2/3/4)
        if self.state == "ROUNDABOUT":
            if is_junction and now >= self._roundabout_junc_cooldown:
                self._roundabout_junctions += 1
                self._roundabout_junc_cooldown = now + float(self.cfg.get("giratoriu_cooldown_s", 1.8))
                full_laps = bool(self.cfg.get("giratoriu_full_laps", False))
                needed_junctions = (2 * self._roundabout_target_laps + 1) if full_laps else max(1, 2 * self._roundabout_target_laps - 1)
                if self._roundabout_junctions >= needed_junctions:
                    self._roundabout_exiting = True
                    self._roundabout_exit_clear_since = None

            if self._roundabout_exiting:
                exit_trigger = (ir_active and (ir_reading.all_black or ir_reading.branch_left or ir_reading.all_white)) or (
                    (not ir_active) and obs is not None and (obs.lost_ahead or obs.wide_near_bar)
                )
                if exit_trigger:
                    self._roundabout_exiting = False
                    self._roundabout_junctions = 0
                    self._roundabout_exit_clear_since = None
                    self._turn_dir = -1  # Iesire spre exterior (stanga din sens orar)
                    self.state = "ADVANCE"
                    self._state_until = now + float(self.cfg.get("advance_ms", 80 if ir_active else 110)) / 1000.0
                    return RaceAction("ROUNDABOUT_EXIT", 28.0, 28.0, "OUTER_CW", info="iesire giratoriu (pivot)")

                straight_out = (not is_junction) and ((ir_active and ir_reading.pattern == "010") or ((not ir_active) and obs is not None and obs.curvature < 0.16))
                if straight_out:
                    if self._roundabout_exit_clear_since is None:
                        self._roundabout_exit_clear_since = now
                    elif (now - self._roundabout_exit_clear_since) >= 0.55:
                        self._roundabout_exiting = False
                        self._roundabout_junctions = 0
                        self._roundabout_exit_clear_since = None
                        self.state = "FOLLOW"
                        self.pd.reset()
                else:
                    self._roundabout_exit_clear_since = None

            # In giratoriu in sens orar, daca IR vede 111 sau 110 (ramificatie stanga) dar NU iesim inca,
            # fortam usor spre DREAPTA (interiorul cercului) ca sa ramana pe cerc!
            if ir_active and (ir_reading.all_black or ir_reading.branch_left) and not self._roundabout_exiting:
                v_s = float(self.cfg.get("v_slow", 28.0))
                return RaceAction(
                    "ROUNDABOUT",
                    v_s + 18.0,
                    max(0.0, v_s - 18.0),
                    "INNER_CW",
                    info=f"tura {self._roundabout_junctions // 2}/{self._roundabout_target_laps} (ramane pe cerc)",
                    v_base=v_s,
                )

            cmd = self.pd.compute(
                obs, dt, boost_active=False, force_slow=True,
                ir_reading=ir_reading, use_ir_primary=self.use_ir_primary,
                camera_lookahead_assist=self.camera_lookahead_assist,
            )
            return RaceAction(
                "ROUNDABOUT",
                cmd.left_pwm,
                cmd.right_pwm,
                self.desired_branch_mode(),
                info=f"tura {self._roundabout_junctions // 2}/{self._roundabout_target_laps} (T={self._roundabout_junctions})",
                kp_eff=cmd.kp_eff,
                kd_eff=cmd.kd_eff,
                v_base=cmd.v_base,
                w_far_eff=cmd.w_far_eff,
            )

        # 5. FOLLOW normal:
        # 5a) Intrare in GIRATORIU la T-ul cercului (IR 111 sau fallback camera)
        if self._roundabout_pending and (is_junction or (ir_active and ir_reading.all_white) or ((not ir_active) and obs is not None and (obs.wide_near_bar or obs.e_near is None))):
            self._roundabout_pending = False
            self._roundabout_junctions = 0
            self._roundabout_exiting = False
            self._roundabout_exit_clear_since = None
            self._roundabout_junc_cooldown = now + float(self.cfg.get("giratoriu_cooldown_s", 1.8))
            self._turn_dir = -1
            self._boost_until = 0.0
            self.state = "ADVANCE"
            self._state_until = now + float(self.cfg.get("advance_ms", 80 if ir_active else 110)) / 1000.0
            self._enter_roundabout_after_pivot = True
            adv_pwm = float(self.cfg.get("advance_pwm", 24.0))
            return RaceAction("ADVANCE", adv_pwm, adv_pwm, "CENTER", info=f"intrare giratoriu[{self._roundabout_target_laps}]")

        # 5b) Detectie colț / intersecție T / capăt zig-zag
        in_cooldown = now < self._corner_cooldown_until
        if ir_active:
            # IR PRINCIPAL:
            # - 000 (all_white) = capat dinte zig-zag sau iesire de pe colt -> PIVOT pe ultima directie IR!
            # - 111 (all_black) = intersectie T -> pivoteaza imediat DOAR daca avem semn activ (dreapta/stanga);
            #   altfel continua inainte pe banda (evita blocarea in PIVOT daca banda de start e mai lata).
            raw_corner = ir_reading.all_white or (
                (not in_cooldown) and ir_reading.all_black and (self._pending_sign_dir is not None)
            )
            confirm_needed = int(self.ir_cfg.get("ir_corner_confirm_ticks", 6))
        else:
            vertex_reached = (obs is not None) and (obs.vertex_ahead_frac >= 0.85) and obs.lost_ahead
            raw_corner = (obs is None) or (obs.e_near is None) or (not in_cooldown and (vertex_reached or (obs.wide_near_bar and obs.lost_ahead)))
            confirm_needed = int(self.cfg.get("corner_confirm_frames", 2))

        self._corner_streak = (self._corner_streak + 1) if raw_corner else 0

        if self._corner_streak >= confirm_needed:
            self._corner_streak = 0
            if self._pending_sign_dir is not None:
                # Comanda explicita de la semn (`dreapta` / `stanga`) are prioritate maxima!
                self._turn_dir = self._pending_sign_dir
                self._pending_sign_dir = None
            elif ir_active:
                # IR e principal: la 000 mergem pe ultimul senzor IR (L vs R) care a vazut banda!
                # Doar la 111 (simetric, fara semn activ) consultam si directia 2D a camerei ca asistare.
                if ir_reading.all_black and obs is not None:
                    self._turn_dir = obs.memorized_turn_dir
                else:
                    self._turn_dir = self._ir_last_dir
            else:
                self._turn_dir = obs.memorized_turn_dir if obs is not None else self._ir_last_dir

            self._boost_until = 0.0
            self.state = "ADVANCE"
            adv_s = float(self.cfg.get("advance_ms", 80 if ir_active else 110)) / 1000.0
            # La 000 pe IR senzorii sunt deja trecuti de varf -> nu mai inaintam in gol, pivotam imediat!
            self._state_until = now + (0.015 if (ir_active and ir_reading.all_white) else adv_s)
            adv_pwm = float(self.cfg.get("advance_pwm", 24.0))
            return RaceAction("ADVANCE", adv_pwm, adv_pwm, "CENTER", info=f"colt IR({ir_reading.pattern if ir_active else 'cam'}) -> {'R' if self._turn_dir > 0 else 'L'}")

        boost_active = now < self._boost_until
        cam_slow = (self.camera_lookahead_assist and obs is not None and obs.lost_ahead)
        force_slow = (self._pending_sign_dir is not None) or self._roundabout_pending or cam_slow or ((not ir_active) and obs is not None and obs.lost_ahead)
        cmd = self.pd.compute(
            obs, dt, boost_active=boost_active, force_slow=force_slow,
            ir_reading=ir_reading, use_ir_primary=self.use_ir_primary,
            camera_lookahead_assist=self.camera_lookahead_assist,
        )

        info_parts = []
        if ir_active:
            info_parts.append(f"IR:{ir_reading.pattern}")
        if boost_active:
            info_parts.append("BOOST")
        if self._pending_sign_dir == 1:
            info_parts.append("urmeaza DREAPTA")
        elif self._pending_sign_dir == -1:
            info_parts.append("urmeaza STANGA")
        if self._roundabout_pending:
            info_parts.append(f"urmeaza GIRATORIU[{self._roundabout_target_laps}]")

        return RaceAction(
            "FOLLOW",
            cmd.left_pwm,
            cmd.right_pwm,
            self.desired_branch_mode(),
            info=" | ".join(info_parts) if info_parts else f"mem={'R' if self._ir_last_dir > 0 else 'L'}",
            kp_eff=cmd.kp_eff,
            kd_eff=cmd.kd_eff,
            v_base=cmd.v_base,
            w_far_eff=cmd.w_far_eff,
        )
