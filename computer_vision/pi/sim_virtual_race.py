"""
sim_virtual_race.py
-------------------
Simulator virtual end-to-end pe PC (Windows/Linux) care importa si ruleaza
EXACT modulele tale reale din proiect (`config.json`, `LineTracker`,
`GreenStartDetector`, `AdaptivePDController`, `RaceStateMachine`, `MotorController`)
pe o pista 2D virtuala ce reproduce traseul din poza (Start + monitor verde,
sinusoide, zig-zag triunghiular, creneluri 90°, benzinarie, giratoriu, boost,
intersectie dreapta si Finish).

La fiecare pas (~30 FPS simulat):
  1. Genereaza un cadru sintetic 640x480 din POV-ul camerei robotului (cu parchet,
     banda neagra, reflexie usoara si ecran verde la start).
  2. Il paseaza direct in `GreenStartDetector` + `LineTracker` + `RaceStateMachine`.
  3. Integreaza cinematica diferentiala din PWM-urile reale scoase de `MotorController`.
  4. Salveaza raportul vizual `sim_race_report.jpg` si afiseaza metricele in consola.

Rulare (din folderul pi/):
    python sim_virtual_race.py
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from control.state_machine import RaceStateMachine
from hardware.motors import MotorController
from vision.green_start import GreenStartDetector
from vision.line_tracker import LineTracker
from vision.sign_detector import SignDetection, SignSnapshot

# Dimensiune harta virtuala (1 px = 0.5 cm -> 860x610 px ≈ 4.3m x 3.05m)
MAP_W, MAP_H = 860, 610
ROUND_CX, ROUND_CY, ROUND_R = 436, 496, 68


def build_virtual_world() -> Tuple[np.ndarray, np.ndarray]:
    """Construieste textura color BGR a pistei (parchet + banda neagra) si masca liniei."""
    world = np.zeros((MAP_H, MAP_W, 3), dtype=np.uint8)
    # Parchet cald (BGR) cu benzi alternante si usoara variatie de lumina
    for i in range(24):
        y0 = int(i * MAP_H / 24)
        y1 = int((i + 1) * MAP_H / 24)
        col = (128, 168, 205) if i % 2 == 0 else (118, 158, 195)
        world[y0:y1, :] = col

    # Simuleaza o zona usoara de reflexie de la fereastra (langa giratoriu)
    cv2.circle(world, (ROUND_CX - 30, ROUND_CY - 40), 110, (155, 190, 222), -1)
    world = cv2.GaussianBlur(world, (21, 21), 0)

    mask = np.zeros((MAP_H, MAP_W), dtype=np.uint8)

    def add_cubic(p0, p1, p2, p3, steps=30):
        pts = []
        for i in range(steps + 1):
            t = i / steps
            mt = 1.0 - t
            x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
            y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
            pts.append([int(round(x)), int(round(y))])
        return pts

    # 1. Start + Sinusoide S rotunde (ca in poza reala) care intra curat in primul dinte zig-zag!
    pts_curve = [[128, 564], [164, 464]]
    pts_curve += add_cubic((164, 464), (172, 424), (96, 428), (104, 392), 24)
    pts_curve += add_cubic((104, 392), (112, 356), (228, 368), (224, 332), 28)
    pts_curve += add_cubic((224, 332), (220, 304), (190, 294), (212, 276), 20)
    pts_curve += [
        # Zig-Zag triunghiular (varfuri ascutite!)
        [112, 240], [236, 204], [124, 168], [240, 132], [156, 96],
    ]
    pts_curve += add_cubic((156, 96), (192, 44), (384, 44), (408, 96), 34)
    pts_curve += [
        # Creneluri 90°
        [408, 132], [340, 132], [340, 184], [412, 184], [412, 236], [344, 236], [344, 284],
    ]
    pts_curve += add_cubic((344, 284), (344, 348), (436, 344), (436, 396), 28)
    pts_curve += [[ROUND_CX, ROUND_CY - ROUND_R]]

    cv2.polylines(mask, [np.array(pts_curve, dtype=np.int32)], False, 255, thickness=14, lineType=cv2.LINE_AA)
    cv2.circle(mask, (ROUND_CX, ROUND_CY), ROUND_R, 255, thickness=14, lineType=cv2.LINE_AA)
    # Iesire giratoriu -> colt 90° -> Boost -> T-junction -> Finish
    pts_end = np.array([
        [ROUND_CX + ROUND_R, ROUND_CY],
        [680, ROUND_CY],
        [680, 124],
        [808, 124],
    ], dtype=np.int32)
    cv2.polylines(mask, [pts_end], False, 255, thickness=14, lineType=cv2.LINE_AA)
    # Ramura stanga la intersectia T
    cv2.line(mask, (680, 124), (588, 124), 255, thickness=14, lineType=cv2.LINE_AA)

    # Aplica banda neagra mata (BGR ~26, 28, 30) pe parchet
    world[mask > 100] = (26, 28, 30)
    return world, mask


def render_robot_camera(
    world: np.ndarray,
    x: float,
    y: float,
    theta: float,
    green_on: bool = False,
    out_w: int = 640,
    out_h: int = 480,
) -> np.ndarray:
    """
    Randeaza o imagine 640x480 din fata robotului (orientata cu directia de mers in SUS).
    - Partea de jos a imaginii (y_near=0.80) corespunde la ~18px (9 cm) in fata rotilor.
    - Partea de mijloc (y_far=0.50) corespunde la ~60px (30 cm) in fata rotilor.
    """
    # Crop rotit din lumea 2D centrat in fata robotului
    fov_w = 130.0  # latime vizibila la podea (px harta ≈ 65 cm)
    fov_h = 100.0  # adancime vizibila in fata (px harta ≈ 50 cm)

    fwd_x, fwd_y = math.cos(theta), math.sin(theta)
    right_x, right_y = -math.sin(theta), math.cos(theta)

    # 3 puncte in lume -> 3 puncte in imaginea camerei (transformare afina rapida)
    # Top-left, Top-right, Bottom-left ale campului vizual (de la d=4px la d=104px in fata)
    d_near, d_far = 4.0, 4.0 + fov_h
    half_w = fov_w / 2.0

    src_pts = np.float32([
        [x + fwd_x * d_far - right_x * half_w, y + fwd_y * d_far - right_y * half_w],
        [x + fwd_x * d_far + right_x * half_w, y + fwd_y * d_far + right_y * half_w],
        [x + fwd_x * d_near - right_x * half_w, y + fwd_y * d_near - right_y * half_w],
    ])
    dst_pts = np.float32([
        [0, 0],
        [out_w, 0],
        [0, out_h],
    ])
    M = cv2.getAffineTransform(src_pts, dst_pts)
    cam_img = cv2.warpAffine(world, M, (out_w, out_h), borderMode=cv2.BORDER_CONSTANT, borderValue=(130, 170, 205))

    # Daca suntem la Start si monitorul s-a facut verde, desenam ecranul verde sus-stanga
    if green_on:
        cv2.rectangle(cam_img, (40, 25), (210, 145), (30, 235, 45), -1)

    return cam_img


def simulated_sign_snapshot(x: float, y: float, target_laps: int) -> SignSnapshot:
    """Simuleaza raspunsul thread-ului NCNN cand robotul se apropie de semnele reale de pe pista."""
    now = time.monotonic()
    # Benzinarie langa (360, 320)
    if math.hypot(x - 360, y - 320) < 42:
        return SignSnapshot(
            detections=[SignDetection("benzinarie", 0.94, (280, 90, 355, 165))],
            confirmed_sign="benzinarie",
            confirmed_box_h=75.0,
            fps=14.0,
            timestamp=now,
        )
    # Giratoriu inainte de intrarea de sus (436, 400)
    if math.hypot(x - ROUND_CX, y - (ROUND_CY - ROUND_R - 35)) < 45:
        return SignSnapshot(
            detections=[SignDetection("giratoriu", 0.93, (280, 90, 355, 165), digit=target_laps, digit_score=0.88)],
            confirmed_sign="giratoriu",
            confirmed_digit=target_laps,
            confirmed_box_h=75.0,
            fps=14.0,
            timestamp=now,
        )
    # Fulger pe linia dreapta din dreapta (x ~ 680, y in 260..440)
    if abs(x - 680) < 35 and 260 < y < 440:
        return SignSnapshot(
            detections=[SignDetection("fulger", 0.96, (380, 90, 450, 160))],
            confirmed_sign="fulger",
            confirmed_box_h=70.0,
            fps=14.0,
            timestamp=now,
        )
    # Dreapta inainte de intersectia T de sus (x ~ 680, y in 135..240)
    if abs(x - 680) < 35 and 135 < y < 245:
        return SignSnapshot(
            detections=[SignDetection("dreapta", 0.95, (280, 80, 350, 150))],
            confirmed_sign="dreapta",
            confirmed_box_h=70.0,
            fps=14.0,
            timestamp=now,
        )
    return SignSnapshot(fps=14.0, timestamp=now)


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--laps", type=int, default=4, choices=[2, 3, 4], help="Cifra de pe semnul giratoriu (2, 3 sau 4)")
    args = parser.parse_args()

    cfg_path = Path(__file__).resolve().parent / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    world, track_mask = build_virtual_world()
    dist_to_line = cv2.distanceTransform(255 - track_mask, cv2.DIST_L2, 5)

    # Instantiem EXACT modulele reale din proiect!
    motors = MotorController(cfg["motors"], dry_run=True)
    motors.arm()
    green_det = GreenStartDetector(cfg["vision"])
    tracker = LineTracker(cfg["vision"])
    race = RaceStateMachine(cfg["control"], cfg["signs"], skip_green=False)

    # Pozitie initiala la Start (S)
    x, y = 132.0, 552.0
    theta = math.atan2(464 - 564, 164 - 128)
    dt = 1.0 / 30.0  # 30 FPS simulat
    target_laps = args.laps
    print(f"[SIM] Pornesc cursa virtuala cu semnul giratoriu = [{target_laps}] ture")

    trail: List[Tuple[int, int]] = []
    state_transitions: List[Tuple[float, str, float, float]] = []
    errors_px: List[float] = []
    prev_state = ""
    off_track_frames = 0
    pivot_frames = 0
    finished = False
    round_swept_rad = 0.0
    prev_round_ang = None

    max_steps = 30 * 110  # max 110 secunde virtuale (include pana la 4 ture complete in giratoriu)
    for step in range(max_steps):
        sim_t = step * dt
        # Ecranul devine verde dupa 0.5 secunde
        green_on = (race.state == "WAIT_GREEN") and (sim_t >= 0.5)
        frame = render_robot_camera(world, x, y, theta, green_on=green_on)

        green_res = green_det.detect(frame) if race.state == "WAIT_GREEN" else None
        obs = tracker.process(frame, branch_mode=race.desired_branch_mode())
        snap = simulated_sign_snapshot(x, y, target_laps)

        action = race.step(obs, snap, green_res, dt, now=sim_t)
        eff_l, eff_r = motors.set_pwm(action.left_pwm, action.right_pwm, bypass_slew=action.bypass_slew)

        if action.state != prev_state:
            state_transitions.append((sim_t, f"{action.state} ({action.info})", x, y))
            prev_state = action.state
        if action.state == "PIVOT":
            pivot_frames += 1

        # Integrare cinematica diferentiala (100% PWM ≈ 120 px/s = 60 cm/s)
        v = ((eff_l + eff_r) / 200.0) * 120.0
        omega = ((eff_l - eff_r) / 200.0) * 3.8
        theta += omega * dt
        x += math.cos(theta) * v * dt
        y += math.sin(theta) * v * dt

        # Masoara unghiul real parcurs in jurul centrului giratoriului (ground truth pt. numar ture)
        d_round = math.hypot(x - ROUND_CX, y - ROUND_CY)
        if abs(d_round - ROUND_R) < 26:
            ang = math.atan2(y - ROUND_CY, x - ROUND_CX)
            if prev_round_ang is not None:
                da = ang - prev_round_ang
                while da > math.pi:
                    da -= 2 * math.pi
                while da < -math.pi:
                    da += 2 * math.pi
                round_swept_rad += da
            prev_round_ang = ang
        else:
            prev_round_ang = None

        ix, iy = int(round(x)), int(round(y))
        if 0 <= ix < MAP_W and 0 <= iy < MAP_H:
            d_err = float(dist_to_line[iy, ix])
            errors_px.append(d_err)
            if d_err > 28.0:
                off_track_frames += 1
            trail.append((ix, iy))
        else:
            print(f"[FAIL] Robotul a iesit din harta la t={sim_t:.2f}s ({x:.0f}, {y:.0f}), state={action.state}")
            break

        if math.hypot(x - 804, y - 124) < 22:
            finished = True
            print(f"[OK] FINISH atins in {sim_t:.2f}s!")
            break

    # Raport numeric
    print("\n================ RAPORT CURSA VIRTUALA ================")
    print(f"  Rezultat          : {'FINISH COMPLET' if finished else 'INCOMPLET / BLOCAT'}")
    print(f"  Timp simulat      : {len(trail) * dt:.2f} s ({len(trail)} cadre @ 30 FPS)")
    print(f"  Ture giratoriu    : {abs(round_swept_rad) / (2 * math.pi):.2f} ture reale (tinta: {target_laps}, unghi={math.degrees(round_swept_rad):+.0f} deg)")
    print(f"  Eroare medie linie: {np.mean(errors_px) * 0.5:.2f} cm | max: {np.max(errors_px) * 0.5:.2f} cm")
    print(f"  Cadre off-track   : {off_track_frames}")
    print(f"  Timp in PIVOT     : {pivot_frames * dt:.2f} s")
    print(f"  Tranzitii stare   : {len(state_transitions)} (ultimele 30):")
    for t_s, st, sx, sy in state_transitions[-30:]:
        print(f"    t={t_s:5.2f}s | {st:34s} @ ({sx:5.1f}, {sy:5.1f})")

    # Salveaza imaginea cu traiectoria completa
    report = world.copy()
    if len(trail) > 1:
        cv2.polylines(report, [np.array(trail, dtype=np.int32)], False, (0, 220, 80), 3)
    out_img = Path(__file__).resolve().parent / "sim_race_report.jpg"
    cv2.imwrite(str(out_img), report)
    print(f"\nTraiectoria salvata in: {out_img}")


if __name__ == "__main__":
    main()
