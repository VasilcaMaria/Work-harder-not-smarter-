# Context Proiect Robotică — Raspberry Pi 5

Acest document rezumă toate configurările hardware, datele de conectare, regulile de protecție electrică și comenzile/codurile stabilite pentru proiectul cu **Raspberry Pi 5**.

---

## 1. Hardware Identificat
* **Placă principală:** Raspberry Pi 5 (cu Active Cooler oficial montat).
* **Cameră:** Raspberry Pi Camera Module 3 (senzor `imx708`, conectat pe portul `CAM/DISP` îngust de 22 de pini).
* **Driver motoare:** Dual H-Bridge L298N.
* **Senzori:** Senzori ultrasonici HC-SR04 și senzor infraroșu (IR).

---

## 2. Configurare Sistem & Date de Acces (SSH / VS Code)
* **Sistem de operare:** Raspberry Pi OS (64-bit) scris cu Raspberry Pi Imager.
* **Hostname:** `workhardernotsmarter` (accesibil în rețeaua locală la `workhardernotsmarter.local`).
* **Username SSH:** `workhardernotsmarter`
* **Folder principal de lucru:** `/home/workhardernotsmarter` (`~`)
* **Rețea Wi-Fi configurată:** Hotspot telefon (`SSID`: `Cosmin`, parolă: `masina22`, bandă **2.4 GHz** / compatibilitate maximă).
* **Mediu de dezvoltare:** Visual Studio Code pe laptop + extensia **Remote - SSH** (cu extensia **Python** instalată pe host-ul SSH).

### Comenzi esențiale de administrare
* **Conectare din terminal (Windows CMD / PowerShell):**
  ```bash
  ssh workhardernotsmarter@workhardernotsmarter.local
  ```
* **Oprire sigură (obligatorie înainte de a deconecta cablul USB-C sau a umbla la pini):**
  ```bash
  sudo shutdown -h now
  ```
  *(Se așteaptă ~10–15 secunde până când LED-ul verde se stinge și rămâne doar LED-ul roșu fix).*
* **Instalare pachete Python oficiale (compatibile cu cipul RP1 de pe Pi 5):**
  ```bash
  sudo apt update && sudo apt install -y python3-gpiozero python3-lgpio python3-picamera2 python3-opencv
  ```
  *(Notă: vechea librărie `RPi.GPIO` nu funcționează nativ pe Raspberry Pi 5; se folosește `gpiozero` cu backend `lgpio`).*

---

## 3. Reguli Critice de Protecție Hardware
1. **Logică strictă pe 3.3V:** Pinii GPIO ai lui Raspberry Pi 5 suportă maxim **3.3V**. Aplicarea a 5V pe un pin GPIO arde cipul RP1.
2. **Senzorii HC-SR04:** Alimentați la `5V`, dar pinul **`ECHO` scoate 5V** și **NU trebuie legat direct la Pi 5**. Este obligatoriu un **divizor rezistiv** pe firul `ECHO`:
   * Rezistență de **$1\text{ k}\Omega$** între pinul `ECHO` al senzorului și pinul GPIO al plăcii.
   * Rezistență de **$2\text{ k}\Omega$** între pinul GPIO al plăcii și `GND`.
   *(Excepție: variantele `HC-SR04P` / `HC-SR04+` marcate `3.3V-5V`, care pot fi alimentate direct la `3.3V`).*
3. **Senzorul Infraroșu (IR):** Se alimentează din pinul **`3.3V`** (Pin 1 sau 17) al plăcii pentru a garanta că semnalul `OUT` rămâne la 3.3V.
4. **Driverul L298N și Masă Comună (`GND`):**
   * Motoarele se alimentează dintr-o baterie externă ($7.4\text{V} - 12\text{V}$), **niciodată** din pinii de 5V ai lui Raspberry Pi.
   * Se scot jumperii de pe `ENA` și `ENB` pentru controlul vitezei prin PWM.
   * **Obligatoriu:** se leagă un fir între bornele **`GND` ale driverului L298N** și un pin **`GND` al lui Raspberry Pi 5** (masă comună).
5. **Alimentarea plăcii:** Necesită sursă USB-C de **5V / 5A (27W)** (sau minim **5V / 3A**); porturile USB ale laptopului nu oferă suficient curent.

---

## 4. Harta Pinilor GPIO (Header J8 — Numerotare BCM)

### Pini de evitat
* `GPIO 0`, `GPIO 1` (Pinii fizici 27, 28): rezervați pentru EEPROM HAT.
* `GPIO 2`, `GPIO 3` (Pinii fizici 3, 5): au rezistențe pull-up fizice de $1.8\text{ k}\Omega$ spre 3.3V (rezervați I2C).
* `GPIO 14`, `GPIO 15` (Pinii fizici 8, 10): interfață serială UART TX/RX.
* `GPIO 4` – `GPIO 8`: pornesc implicit în stare `HIGH` (pull-up) la alimentarea plăcii.

### Pini recomandați pentru proiect (pornesc în `LOW` / pull-down)
| Componentă | Pin modul | Pin Pi 5 (BCM) | Pin fizic pe mufă | Observații |
| :--- | :--- | :--- | :--- | :--- |
| **Driver L298N** | `ENA` (PWM stânga) | `GPIO 12` | Pin 32 | Canal PWM hardware, fără jumper |
| **Driver L298N** | `IN1` / `IN2` (stânga) | `GPIO 17` / `GPIO 27` | Pin 11 / Pin 13 | Direcție motor stânga |
| **Driver L298N** | `IN3` / `IN4` (dreapta) | `GPIO 22` / `GPIO 23` | Pin 15 / Pin 16 | Direcție motor dreapta |
| **Driver L298N** | `ENB` (PWM dreapta) | `GPIO 13` | Pin 33 | Canal PWM hardware, fără jumper |
| **Driver L298N** | `GND` | `GND` | Pin 6 (sau 9, 14, 20) | Masă comună cu bateria și Pi 5 |
| **HC-SR04** | `VCC` / `GND` | `5V` / `GND` | Pin 2 / Pin 14 | Alimentare senzor |
| **HC-SR04** | `TRIG` | `GPIO 24` | Pin 18 | Ieșire de la Pi (3.3V) |
| **HC-SR04** | `ECHO` | `GPIO 25` | Pin 22 | **Prin divizor rezistiv $1\text{ k}\Omega + 2\text{ k}\Omega$** |
| **Senzor IR** | `VCC` / `GND` | `3.3V` / `GND` | Pin 1 / Pin 9 | Alimentare 3.3V |
| **Senzor IR** | `OUT` | `GPIO 16` | Pin 36 | Intrare digitală (0 sau 1) |

*(Notă: pentru senzori suplimentari sunt disponibili și `GPIO 20`, `GPIO 21`, `GPIO 26`).*

---

## 5. Comenzi și Scripturi de Test

### Verificare cameră (`imx708`)
* **Listare camere:** `rpicam-hello --list-cameras`
* **Captură foto rapidă (vizualizabilă direct în VS Code):**
  ```bash
  rpicam-jpeg -o test.jpg --width 1280 --height 720
  ```
* **Stream video live în browser (`http://workhardernotsmarter.local:8000`):** scriptul `stream_camera.py` creat în `/home/workhardernotsmarter` folosind `picamera2` (`JpegEncoder` + server HTTP MJPEG).

### Structură de bază pentru controlul GPIO în Python (`gpiozero`)
```python
from gpiozero import Robot, DistanceSensor, DigitalInputDevice
from time import sleep

# left=(IN1, IN2, ENA), right=(IN3, IN4, ENB)
robot = Robot(left=(17, 27, 12), right=(22, 23, 13))
senzor_distanta = DistanceSensor(echo=25, trigger=24, max_distance=2.0)
senzor_ir = DigitalInputDevice(16)

try:
    while True:
        dist_cm = senzor_distanta.distance * 100
        ir_val = senzor_ir.value
        print(f"Distanta: {dist_cm:.1f} cm | IR: {ir_val}")
        sleep(0.2)
except KeyboardInterrupt:
    robot.stop()
```