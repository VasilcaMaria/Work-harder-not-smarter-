"""
test_hardware.py
----------------
Test rapid pe Raspberry Pi pentru a verifica intr-un minut ca toti pinii sunt
legati corect (motoare inainte/inapoi, 3 senzori IR L/C/R, ultrasunete HC-SR04).

Rulare pe Pi:
    python test_hardware.py --sensors        # Testeaza doar IR + Ultrasunete (nu misca rotile)
    python test_hardware.py --motors         # Testeaza pe rand roata stanga si dreapta (ridica robotul de pe masa!)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from hardware.ir_sensors import IRLineArray
from hardware.motors import MotorController
from hardware.ultrasonic import UltrasonicSensor


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensors", action="store_true", help="Afiseaza live IR (L/C/R) si Ultrasunete")
    parser.add_argument("--motors", action="store_true", help="Testeaza M1 (stanga) si M2 (dreapta) inainte/inapoi")
    args = parser.parse_args()

    cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))

    if args.motors:
        print("=== TEST MOTOARE (ridica robotul cu rotile in aer!) ===")
        m = MotorController(cfg["motors"], dry_run=False)
        m.arm()
        try:
            for name, l_val, r_val in [
                ("STANGA INAINTE (+40%)", 40, 0),
                ("STANGA INAPOI  (-40%)", -40, 0),
                ("DREAPTA INAINTE (+40%)", 0, 40),
                ("DREAPTA INAPOI  (-40%)", 0, -40),
                ("AMBELE INAINTE (+40%)", 40, 40),
            ]:
                print(f"  -> {name}")
                m.set_pwm(l_val, r_val, bypass_slew=True)
                time.sleep(1.2)
                m.emergency_stop()
                time.sleep(0.5)
        finally:
            m.close()
        print("Daca o roata a mers invers -> pune invert_left/invert_right = true in config.json.")
        print("Daca stanga/dreapta sunt inversate -> pune swap_left_right = true in config.json.")

    if args.sensors or not args.motors:
        print("=== TEST SENZORI IR (L C R) + ULTRASUNETE (Ctrl+C pentru stop) ===")
        ir = IRLineArray(cfg["ir"], dry_run=False)
        us = UltrasonicSensor(cfg["ultrasonic"], dry_run=False).start()
        try:
            while True:
                r_ir = ir.read()
                r_us = us.read()
                ir_str = f"L={int(r_ir.left)} C={int(r_ir.center)} R={int(r_ir.right)} (pat={r_ir.pattern}, err={r_ir.error})" if r_ir else "DRY"
                us_str = f"{r_us.distance_cm:5.1f} cm {'[OBSTACOL!]' if r_us.obstacle else ''}" if r_us.valid else "asteapta..."
                print(f"  IR: {ir_str:42s} | US: {us_str}")
                time.sleep(0.2)
        except KeyboardInterrupt:
            print("\nOprit.")
        finally:
            ir.close()
            us.stop()


if __name__ == "__main__":
    main()
