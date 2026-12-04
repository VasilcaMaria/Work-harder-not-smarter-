"""
main.py
-------
Punctul principal de rulare pe Raspberry Pi.
Orchestreaza:
  1. CameraStream (thread captura fara lag, rotire 180° hardware)
  2. SignDetectorWorker (thread NCNN pur + citire cifra giratoriu)
  3. Bucla rapida de linie (~30-60 FPS): GreenStart + LineTracker + RaceStateMachine + Motors
  4. WebDebugServer (stream live + slidere calibrare + buton ARM/STOP pe port 5000)

Exemple rulare pe Raspberry Pi:
  python main.py --no-motors                  # Test sigur pe masa/pista (doar viziune + web)
  python main.py --skip-green                 # Test line follower (motoarele se armeaza din browser)
  python main.py --arm                        # Mod concurs complet (asteapta verde, apoi pleaca)
"""

from __future__ import annotations

import argparse
import copy
import json
import threading
import time
from pathlib import Path
from typing import Any, Dict

import cv2

from control.state_machine import RaceStateMachine
from debug.web_panel import WebDebugServer
from hardware.camera import CameraStream
from hardware.ir_sensors import IRLineArray
from hardware.motors import MotorController
from hardware.ultrasonic import UltrasonicSensor
from vision.green_start import GreenStartDetector
from vision.line_tracker import LineTracker
from vision.sign_detector import SignDetectorWorker


def load_config(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_config(path: Path, cfg: Dict[str, Any]) -> None:
    path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Line Follower cu Raspberry Pi + Camera + YOLO NCNN")
    parser.add_argument("--config", type=Path, default=Path("config.json"), help="Calea catre config.json")
    parser.add_argument("--no-motors", action="store_true", help="Ruleaza fara GPIO motoare (dry-run)")
    parser.add_argument("--no-ir", action="store_true", help="Dezactiveaza senzorii IR (foloseste doar camera)")
    parser.add_argument("--no-us", action="store_true", help="Dezactiveaza senzorul de ultrasunete")
    parser.add_argument("--skip-green", action="store_true", help="Sare peste asteptarea ecranului verde")
    parser.add_argument("--arm", action="store_true", help="Armeaza motoarele automat la pornire")
    parser.add_argument("--usb", action="store_true", help="Forteaza camera USB")
    parser.add_argument("--swap-rb", action="store_true", help="Inverseaza R/B daca culorile par inversate")
    args = parser.parse_args()

    cfg_path = args.config.resolve()
    cfg = load_config(cfg_path)
    if args.usb:
        cfg["camera"]["use_usb"] = True
    if args.swap_rb:
        cfg["camera"]["swap_rb"] = True

    cfg_lock = threading.Lock()

    # Initializare module
    cam = CameraStream(cfg["camera"]).start()
    motors = MotorController(cfg["motors"], dry_run=args.no_motors)
    ir_array = IRLineArray(cfg.get("ir", {}), dry_run=args.no_ir)
    ultrasonic = UltrasonicSensor(cfg.get("ultrasonic", {}), dry_run=args.no_us).start()
    if args.arm and not args.no_motors:
        motors.arm()

    green_det = GreenStartDetector(cfg["vision"])
    line_tracker = LineTracker(cfg["vision"])
    sign_worker = SignDetectorWorker(cfg["signs"], frame_provider=cam.read).start()
    race = RaceStateMachine(
        cfg["control"],
        cfg["signs"],
        ir_cfg=cfg.get("ir", {}),
        us_cfg=cfg.get("ultrasonic", {}),
        skip_green=args.skip_green,
    )

    # Callback-uri pentru panoul web live
    def get_cfg_snapshot() -> Dict[str, Any]:
        with cfg_lock:
            return copy.deepcopy(cfg)

    def on_update_param(section: str, key: str, value: Any) -> None:
        with cfg_lock:
            if section in cfg:
                cfg[section][key] = value
            if section == "vision":
                line_tracker.update_config(cfg["vision"])
                green_det.update_config(cfg["vision"])
            elif section in ("control", "signs", "ir", "ultrasonic"):
                race.update_config(cfg["control"], cfg["signs"], cfg.get("ir", {}), cfg.get("ultrasonic", {}))
                sign_worker.update_config(cfg["signs"])
                if section == "ir":
                    ir_array.update_config(cfg["ir"])
                elif section == "ultrasonic":
                    ultrasonic.update_config(cfg["ultrasonic"])
            elif section == "motors":
                motors.update_config(cfg["motors"])

    live_status: Dict[str, Any] = {
        "armed": motors.armed,
        "state": race.state,
        "ir": "—",
        "us_cm": None,
        "obstacle": False,
        "pwm_l": 0.0,
        "pwm_r": 0.0,
    }
    status_lock = threading.Lock()

    def get_status_snapshot() -> Dict[str, Any]:
        with status_lock:
            return dict(live_status)

    def apply_all_configs() -> None:
        line_tracker.update_config(cfg["vision"])
        green_det.update_config(cfg["vision"])
        race.update_config(cfg["control"], cfg["signs"], cfg.get("ir", {}), cfg.get("ultrasonic", {}))
        sign_worker.update_config(cfg["signs"])
        ir_array.update_config(cfg.get("ir", {}))
        ultrasonic.update_config(cfg.get("ultrasonic", {}))
        motors.update_config(cfg["motors"])

    def on_action(action: str) -> str:
        nonlocal cfg
        if action == "arm":
            motors.arm()
            return "Motoare ARMATE"
        if action == "stop":
            motors.disarm()
            return "STOP URGENTA — motoare oprite!"
        if action == "skip_green":
            race.force_start()
            return "Start fortat (sarit peste verde)"
        if action == "reset":
            motors.disarm()
            green_det.reset()
            sign_worker.clear_votes()
            race.reset(skip_green=args.skip_green)
            return "Stare resetata + motoare oprite"
        if action == "save":
            with cfg_lock:
                save_config(cfg_path, cfg)
            return f"Salvat cu succes in {cfg_path.name}!"
        if action == "reload":
            with cfg_lock:
                cfg = load_config(cfg_path)
                apply_all_configs()
            return f"Reincarcat ultimul {cfg_path.name} salvat."
        return "Actiune necunoscuta"

    web = WebDebugServer(
        port=int(cfg["web"].get("port", 5000)),
        jpeg_quality=int(cfg["web"].get("jpeg_quality", 75)),
        get_config_cb=get_cfg_snapshot,
        update_param_cb=on_update_param,
        action_cb=on_action,
        get_status_cb=get_status_snapshot,
    ).start()

    print("[MAIN] Bucla de control pornita. Ctrl+C pentru oprire in siguranta.")
    prev_t = time.monotonic()
    last_frame_ts = 0.0

    try:
        while True:
            frame, frame_ts = cam.read()
            if frame is None or frame_ts == last_frame_ts:
                time.sleep(0.004)
                continue
            last_frame_ts = frame_ts

            now = time.monotonic()
            dt = now - prev_t
            prev_t = now
            loop_fps = 1.0 / max(dt, 1e-4)

            # 1. Detectie verde (doar cat suntem in WAIT_GREEN)
            green_res = green_det.detect(frame) if race.state == "WAIT_GREEN" else None

            # 2. Urmarire linie pe 3 fasii (NEAR / MID / FAR)
            branch_mode = race.desired_branch_mode()
            obs = line_tracker.process(frame, branch_mode=branch_mode)

            # 3. Citeste senzorii fizici (IR LCR + Ultrasunete) + ultimul snapshot NCNN (non-blocking!)
            ir_reading = ir_array.read()
            us_reading = ultrasonic.read()
            sign_snap = sign_worker.get_latest()

            # 4. State Machine + PD adaptiv (fuziune IR + Camera + Ultrasunete + Semne)
            action = race.step(obs, sign_snap, green_res, dt, ir_reading=ir_reading, us_reading=us_reading)

            # 5. Trimite PWM la motoare (daca nu sunt ARMED, motors.set_pwm forteaza 0%)
            eff_l, eff_r = motors.set_pwm(action.left_pwm, action.right_pwm, bypass_slew=action.bypass_slew)

            with status_lock:
                live_status["armed"] = motors.armed
                live_status["state"] = action.state
                live_status["ir"] = ir_reading.pattern if ir_reading is not None else "—"
                live_status["us_cm"] = us_reading.distance_cm if us_reading.valid else None
                live_status["obstacle"] = us_reading.obstacle
                live_status["pwm_l"] = eff_l
                live_status["pwm_r"] = eff_r

            # 6. Construieste overlay-ul pentru stream-ul web
            vis = frame.copy()
            LineTracker.draw_overlay(vis, obs)

            if green_res and green_res.bbox is not None:
                gx, gy, gw, gh = green_res.bbox
                cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (0, 255, 0), 2)
                cv2.putText(vis, f"VERDE {green_res.area_ratio*100:.1f}%", (gx, max(20, gy - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

            for d in sign_snap.detections:
                x1, y1, x2, y2 = [int(v) for v in d.xyxy]
                lbl = f"{d.name}[{d.digit}] {d.conf:.2f}" if d.name == "giratoriu" else f"{d.name} {d.conf:.2f}"
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 128), 2)
                cv2.putText(vis, lbl, (x1, max(20, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 128), 2)

            # HUD Senzori IR (L | C | R) si Ultrasunete in coltul dreapta-jos
            vh, vw = vis.shape[:2]
            if ir_reading is not None:
                bits = [("L", ir_reading.left), ("C", ir_reading.center), ("R", ir_reading.right)]
                for idx_b, (lbl_b, active) in enumerate(bits):
                    bx = vw - 135 + idx_b * 42
                    by = vh - 36
                    col_b = (0, 220, 80) if active else (55, 60, 70)
                    cv2.rectangle(vis, (bx, by), (bx + 34, by + 26), col_b, -1)
                    cv2.rectangle(vis, (bx, by), (bx + 34, by + 26), (220, 220, 220), 1)
                    cv2.putText(vis, lbl_b, (bx + 11, by + 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            us_txt = f"US: {us_reading.distance_cm:5.1f}cm" if us_reading.valid else "US: --"
            us_col = (0, 60, 255) if us_reading.obstacle else (180, 255, 180)
            cv2.putText(vis, us_txt, (vw - 140, vh - 46), cv2.FONT_HERSHEY_SIMPLEX, 0.55, us_col, 2)

            # Banner telemetrie sus
            cv2.rectangle(vis, (0, 0), (vw, 44), (15, 20, 30), -1)
            arm_tag = "ARMED" if motors.armed else "DISARMED"
            arm_col = (0, 255, 120) if motors.armed else (0, 140, 255)
            cv2.putText(vis, f"{action.state} | {action.info}", (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(
                vis,
                f"L:{eff_l:+5.0f}% R:{eff_r:+5.0f}% | Kp:{action.kp_eff:.0f} Kd:{action.kd_eff:.0f} | Loop:{loop_fps:4.1f}Hz NCNN:{sign_snap.fps:4.1f}Hz",
                (8, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.46,
                (180, 220, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(vis, arm_tag, (vw - 95, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.52, arm_col, 2, cv2.LINE_AA)

            web.publish_frame(vis)

    except KeyboardInterrupt:
        print("\n[MAIN] Oprire solicitata de utilizator.")
    finally:
        motors.close()
        ir_array.close()
        ultrasonic.stop()
        sign_worker.stop()
        cam.stop()
        web.stop()
        print("[MAIN] Toate modulele, senzorii si motoarele au fost oprite in siguranta.")


if __name__ == "__main__":
    main()
