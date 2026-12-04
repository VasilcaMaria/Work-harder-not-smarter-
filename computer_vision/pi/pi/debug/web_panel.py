"""
debug/web_panel.py
------------------
Consola web live pentru calibrare fina pe pista (fara dependinte externe):
  - Stream video MJPEG live (/stream) + telemetrie rapida (/api/status la 4 Hz)
  - Control fin pentru FIECARE parametru: buton [-], slider, input numeric exact, buton [+]
  - Tab-uri organizate: Viteza & PD | Colturi & Giratoriu | Motoare & Senzori | Viziune & Semne
  - Toggle-uri directe (invert_left/right, swap_left_right, black_is_high, use_ir_primary, full_laps, mod obstacol)
  - Preseturi rapide (Sigur / Echilibrat / Rapid), Salvare in config.json, Reincarcare (Undo),
    indicator de modificari nesalvate si tasta SPACE = STOP DE URGENTA!
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np

HTML_PAGE = """<!DOCTYPE html>
<html lang="ro">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Line Follower — Consolă Calibrare Fină</title>
<style>
  :root {
    --bg:#0f172a; --card:#1e293b; --card2:#0b1220; --border:#334155;
    --fg:#f8fafc; --muted:#94a3b8; --pri:#3b82f6; --ok:#10b981; --warn:#f59e0b; --err:#ef4444;
  }
  * { box-sizing: border-box; }
  body { margin:0; font-family: system-ui, -apple-system, sans-serif; background:var(--bg); color:var(--fg); font-size:13px; }
  .wrap { max-width: 1220px; margin: 0 auto; padding: 10px; display: grid; grid-template-columns: 1.25fr 1fr; gap: 10px; }
  @media (max-width: 900px) { .wrap { grid-template-columns: 1fr; } }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:10px; }
  img { width:100%; border-radius:8px; background:#000; display:block; }

  .row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; margin-bottom:8px; }
  button { padding:7px 11px; border:1px solid transparent; border-radius:6px; font-weight:600; cursor:pointer; font-size:12px; color:#fff; transition:opacity .12s; }
  button:active { opacity:.8; }
  .btn-arm  { background:var(--ok); flex:1; }
  .btn-stop { background:var(--err); flex:1.3; font-size:13px; }
  .btn-sec  { background:#334155; border-color:#475569; }
  .btn-pri  { background:var(--pri); }
  .btn-warn { background:#b45309; }

  .hud { display:grid; grid-template-columns: repeat(4, 1fr); gap:6px; margin-bottom:8px; font-family:monospace; font-size:12px; }
  .hud-box { background:var(--card2); border:1px solid var(--border); border-radius:6px; padding:5px 7px; }
  .hud-lbl { color:var(--muted); font-size:10px; font-family:system-ui; }
  .hud-val { font-weight:700; margin-top:2px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }

  .tabs { display:flex; gap:4px; border-bottom:1px solid var(--border); padding-bottom:6px; margin-bottom:8px; flex-wrap:wrap; }
  .tab { background:var(--card2); color:var(--muted); border:1px solid var(--border); padding:5px 9px; border-radius:6px; font-size:12px; }
  .tab.active { background:var(--pri); color:#fff; border-color:var(--pri); }

  .param-list { display:flex; flex-direction:column; gap:7px; max-height:430px; overflow-y:auto; padding-right:4px; }
  .param-item { background:var(--card2); border:1px solid var(--border); border-radius:7px; padding:7px 8px; }
  .param-top { display:flex; justify-content:space-between; align-items:center; margin-bottom:5px; gap:6px; }
  .param-name { font-weight:600; color:var(--fg); }
  .param-hint { font-size:11px; color:var(--muted); }
  .fine-row { display:flex; align-items:center; gap:5px; }
  .fine-btn { width:28px; height:26px; padding:0; background:#334155; border:1px solid #475569; font-family:monospace; font-size:15px; line-height:1; }
  .fine-num { width:68px; height:26px; background:#0f172a; color:#fff; border:1px solid #475569; border-radius:5px; text-align:center; font-family:monospace; font-size:12px; }
  input[type=range] { flex:1; accent-color:var(--pri); }
  select { background:#0f172a; color:#fff; border:1px solid #475569; border-radius:5px; padding:4px 8px; font-size:12px; }

  .toggle-row { display:flex; justify-content:space-between; align-items:center; }
  .switch { position:relative; width:40px; height:22px; }
  .switch input { opacity:0; width:0; height:0; }
  .slider-sw { position:absolute; inset:0; background:#475569; border-radius:20px; cursor:pointer; transition:.15s; }
  .slider-sw:before { content:""; position:absolute; width:16px; height:16px; left:3px; bottom:3px; background:#fff; border-radius:50%; transition:.15s; }
  input:checked + .slider-sw { background:var(--ok); }
  input:checked + .slider-sw:before { transform:translateX(18px); }

  .save-bar { margin-top:8px; padding-top:8px; border-top:1px solid var(--border); display:flex; flex-direction:column; gap:6px; }
  .dirty-badge { display:inline-block; padding:2px 7px; border-radius:99px; font-size:11px; font-weight:600; }
  .dirty-off { background:#064e3b; color:#6ee7b7; }
  .dirty-on  { background:#78350f; color:#fde68a; }
  #msg { font-size:12px; font-family:monospace; color:#38bdf8; min-height:16px; }

  .dpad-wrap { display:flex; flex-direction:column; align-items:center; gap:10px; padding:10px 4px; }
  .dpad { display:grid; grid-template-columns: repeat(3, 74px); grid-template-rows: repeat(3, 62px); gap:8px; user-select:none; touch-action:none; }
  .dpad-btn { background:#334155; border:1px solid #475569; border-radius:10px; font-size:22px; display:flex; flex-direction:column; align-items:center; justify-content:center; padding:0; color:#f8fafc; }
  .dpad-btn span { font-size:10px; color:var(--muted); margin-top:2px; font-weight:500; }
  .dpad-btn.active { background:var(--pri); border-color:#93c5fd; transform:scale(0.97); }
  .dpad-stop { background:#991b1b; border-color:#ef4444; font-size:15px; }
</style>
</head>
<body>
<div class="wrap">

  <!-- Coloana stanga: Comenzi siguranta + telemetrie + video live -->
  <div class="card">
    <div class="row">
      <button class="btn-arm" onclick="act('arm')">▶ ARM MOTOARE</button>
      <button class="btn-stop" onclick="act('stop')">■ STOP URGENȚĂ (SPACE)</button>
    </div>
    <div class="row">
      <button class="btn-sec" onclick="act('skip_green')">Sari verde (START)</button>
      <button class="btn-sec" onclick="act('reset')">↺ Reset stare</button>
      <span id="dirtyBadge" class="dirty-badge dirty-off">✓ Salvat</span>
    </div>

    <div class="hud">
      <div class="hud-box"><div class="hud-lbl">STARE</div><div id="hState" class="hud-val">—</div></div>
      <div class="hud-box"><div class="hud-lbl">IR [L C R]</div><div id="hIr" class="hud-val">—</div></div>
      <div class="hud-box"><div class="hud-lbl">ULTRASUNETE</div><div id="hUs" class="hud-val">—</div></div>
      <div class="hud-box"><div class="hud-lbl">PWM L / R</div><div id="hPwm" class="hud-val">0 / 0</div></div>
    </div>

    <img src="/stream" alt="Live camera stream" />
  </div>

  <!-- Coloana dreapta: Calibrare fina pe tab-uri + preseturi + salvare -->
  <div class="card" style="display:flex;flex-direction:column;justify-content:space-between;">
    <div>
      <div class="row" style="justify-content:space-between;margin-bottom:6px;">
        <span style="font-weight:700;font-size:14px;">Control fin parametri (Live)</span>
        <div style="display:flex;gap:4px;">
          <button class="btn-sec" style="padding:4px 7px;" onclick="applyPreset('safe')" title="Viteză mică pentru calibrare">🐢 Sigur</button>
          <button class="btn-sec" style="padding:4px 7px;" onclick="applyPreset('balanced')" title="Profil echilibrat">⚖️ Normal</button>
          <button class="btn-warn" style="padding:4px 7px;" onclick="applyPreset('fast')" title="Viteză mare de concurs">🚀 Rapid</button>
        </div>
      </div>

      <div class="tabs" id="tabs"></div>
      <div class="param-list" id="paramList"></div>
    </div>

    <div class="save-bar">
      <div class="row" style="margin-bottom:0;">
        <button class="btn-pri" style="flex:1.4;" onclick="saveConfig()">💾 Salvează în config.json</button>
        <button class="btn-sec" style="flex:1;" onclick="reloadConfig()">↩ Revino la salvat</button>
      </div>
      <div id="msg">Gata. Modificările se aplică instant pe robot; apasă Salvează pentru a le păstra.</div>
    </div>
  </div>
</div>

<script>
const TABS = [
  { id: "manual", label: "🎮 Manual" },
  { id: "pd", label: "Viteză & PD" },
  { id: "corners", label: "Colțuri & Giratoriu" },
  { id: "hw", label: "Motoare & Senzori" },
  { id: "vision", label: "Viziune & Semne" },
];

// type: "num" (slider + -/+ + input exact), "bool" (switch), "select"
const PARAMS = [
  // Tab 1: Viteza & PD
  { tab:"pd", sec:"control", key:"v_max",        name:"Viteză maximă (V_MAX %)",  hint:"Linie dreaptă",       type:"num", min:25, max:100, step:1 },
  { tab:"pd", sec:"control", key:"v_slow",       name:"Viteză zone tehnice (%)",  hint:"Zig-zag / 90° / T",   type:"num", min:18, max:65,  step:1 },
  { tab:"pd", sec:"control", key:"v_boost",      name:"Viteză BOOST fulger (%)",  hint:"După semnul fulger",  type:"num", min:50, max:100, step:1 },
  { tab:"pd", sec:"control", key:"kp_base",      name:"Kp (forță viraj)",         hint:"↑ virează mai tare",  type:"num", min:10, max:110, step:1 },
  { tab:"pd", sec:"control", key:"kd_base",      name:"Kd (amortizare oscilații)",hint:"↑ oprește șerpuirea", type:"num", min:0,  max:50,  step:0.5 },
  { tab:"pd", sec:"control", key:"k_curve",      name:"K_CURVE (frânare curbă)",  hint:"Reducere PWM la FAR", type:"num", min:0,  max:90,  step:1 },
  { tab:"pd", sec:"control", key:"k_err",        name:"K_ERR (frânare deviere)",  hint:"Reducere PWM la |e|", type:"num", min:0,  max:60,  step:1 },
  { tab:"pd", sec:"control", key:"w_far_normal", name:"Pondere Lookahead (w_far)",hint:"0=doar NEAR, 0.3=FAR",type:"num", min:0,  max:0.45,step:0.02 },

  // Tab 2: Colturi & Giratoriu
  { tab:"corners", sec:"control", key:"advance_ms",          name:"Advance axă colț (ms)",   hint:"Cât înaintează până pe vârf", type:"num", min:0,   max:350,  step:5 },
  { tab:"corners", sec:"control", key:"advance_pwm",         name:"Advance PWM (%)",         hint:"Viteză înaintare la colț",    type:"num", min:15,  max:55,   step:1 },
  { tab:"corners", sec:"control", key:"pivot_pwm_fast",      name:"Pivot rapid (%)",         hint:"Rotire pe loc (început)",     type:"num", min:20,  max:70,   step:1 },
  { tab:"corners", sec:"control", key:"pivot_pwm_slow",      name:"Pivot fin (%)",           hint:"Când linia intră spre centru",type:"num", min:16,  max:50,   step:1 },
  { tab:"corners", sec:"control", key:"pivot_min_ms",        name:"Durată minimă pivot (ms)",hint:"Evită ieșirea pe linia veche",type:"num", min:80,  max:500,  step:10 },
  { tab:"corners", sec:"control", key:"corner_cooldown_ms",  name:"Cooldown colț (ms)",      hint:"Pauză după un pivot",         type:"num", min:100, max:1000, step:25 },
  { tab:"corners", sec:"control", key:"giratoriu_cooldown_s",name:"Cooldown giratoriu (s)",  hint:"Între 2 ramificații T",       type:"num", min:0.4, max:3.5,  step:0.1 },
  { tab:"corners", sec:"control", key:"giratoriu_full_laps", name:"Ture complete 360°",      hint:"ON=N cercuri+ieșire",         type:"bool" },
  { tab:"corners", sec:"control", key:"refuel_stop_s",       name:"Oprire benzinărie (s)",   hint:"Timp pauză la benzinărie",    type:"num", min:0.5, max:6.0,  step:0.2 },
  { tab:"corners", sec:"control", key:"boost_max_s",         name:"Durată max BOOST (s)",    hint:"Timp maxim fulger",           type:"num", min:1.0, max:8.0,  step:0.2 },

  // Tab 3: Motoare & Senzori
  { tab:"hw", sec:"motors",     key:"left_trim",       name:"Trim Motor Stânga",        hint:"Calibrare linie dreaptă",   type:"num",  min:0.75, max:1.20, step:0.005 },
  { tab:"hw", sec:"motors",     key:"right_trim",      name:"Trim Motor Dreapta",       hint:"Calibrare linie dreaptă",   type:"num",  min:0.75, max:1.20, step:0.005 },
  { tab:"hw", sec:"motors",     key:"pwm_min_move",    name:"Deadzone motoare (%)",     hint:"PWM minim de pornire",      type:"num",  min:0,    max:65,   step:1 },
  { tab:"hw", sec:"motors",     key:"max_pwm_step",    name:"Rampă max PWM / cadru",    hint:"↓ mai lin, ↑ mai agresiv",  type:"num",  min:5,    max:100,  step:1 },
  { tab:"hw", sec:"motors",     key:"invert_left",     name:"Inversează motor stânga",  hint:"Dacă roata L merge înapoi", type:"bool" },
  { tab:"hw", sec:"motors",     key:"invert_right",    name:"Inversează motor dreapta", hint:"Dacă roata R merge înapoi", type:"bool" },
  { tab:"hw", sec:"motors",     key:"swap_left_right", name:"Schimbă Stânga ↔ Dreapta", hint:"Dacă M1 și M2 sunt invers", type:"bool" },
  { tab:"hw", sec:"ir",         key:"use_ir_primary",         name:"IR (LCR) ca senzor principal", hint:"ON = 150Hz IR, OFF = cameră", type:"bool" },
  { tab:"hw", sec:"ir",         key:"camera_lookahead_assist",name:"Asistare cameră pe curbe",     hint:"ON = frânare FAR din cameră", type:"bool" },
  { tab:"hw", sec:"ir",         key:"black_is_high",          name:"IR: negru = HIGH (1)",         hint:"OFF dacă IR dă 0 pe negru",   type:"bool" },
  { tab:"hw", sec:"ultrasonic", key:"stop_cm",         name:"Obstacol STOP (cm)",       hint:"Distanță declanșare",       type:"num",  min:6,    max:50,   step:1 },
  { tab:"hw", sec:"ultrasonic", key:"clear_cm",        name:"Obstacol ELIBERAT (cm)",   hint:"Histereză (> stop_cm)",     type:"num",  min:10,   max:65,   step:1 },
  { tab:"hw", sec:"ultrasonic", key:"mode",            name:"Acțiune la obstacol",      hint:"Oprire sau ocolire auto",   type:"select", options:["stop", "avoid_left", "avoid_right"] },

  // Tab 4: Viziune & Semne
  { tab:"vision", sec:"vision", key:"thresh_black",      name:"Prag bandă neagră",      hint:"Vezi masca alb/negru jos",  type:"num", min:20,  max:150,  step:1 },
  { tab:"vision", sec:"vision", key:"max_rb_diff",       name:"Filtru umbră parchet",   hint:"R - B maxim pt. negru",     type:"num", min:10,  max:80,   step:2 },
  { tab:"vision", sec:"vision", key:"y_near",            name:"Poziție fâșie NEAR",     hint:"0.86 = aproape de bot",     type:"num", min:0.65,max:0.94, step:0.01 },
  { tab:"vision", sec:"vision", key:"y_mid",             name:"Poziție fâșie MID",      hint:"Mijloc",                    type:"num", min:0.50,max:0.82, step:0.01 },
  { tab:"vision", sec:"vision", key:"y_far",             name:"Poziție fâșie FAR",      hint:"Anticipare curbe",          type:"num", min:0.30,max:0.70, step:0.01 },
  { tab:"vision", sec:"vision", key:"wide_corner_px",    name:"Lățime bară colț (px)",  hint:"Prag bară orizontală 90°",  type:"num", min:80,  max:300,  step:5 },
  { tab:"vision", sec:"signs",  key:"conf_thr",          name:"Prag încredere YOLO",    hint:"0.35–0.65",                 type:"num", min:0.20,max:0.80, step:0.02 },
  { tab:"vision", sec:"signs",  key:"prepare_min_box_h", name:"Înălțime min. pregătire",hint:"Box px giratoriu/dreapta",  type:"num", min:20,  max:120,  step:2 },
  { tab:"vision", sec:"signs",  key:"trigger_min_box_h", name:"Înălțime min. declanșare",hint:"Box px benzinărie/fulger", type:"num", min:30,  max:150,  step:2 },
];

const PRESETS = {
  safe:     { control: { v_max:46, v_slow:24, v_boost:62, kp_base:50, kd_base:18, k_curve:40 } },
  balanced: { control: { v_max:68, v_slow:28, v_boost:92, kp_base:62, kd_base:20, k_curve:48 } },
  fast:     { control: { v_max:86, v_slow:34, v_boost:100,kp_base:70, kd_base:24, k_curve:56 } },
};

let CFG = {};
let ACTIVE_TAB = "pd";
let DIRTY = false;
let MANUAL_MODE = false;
let MANUAL_SPEED = 45;
let MANUAL_TURN = 40;
let MANUAL_CMD = { l: 0, r: 0, dir: null };
let MANUAL_TIMER = null;

function setDirty(flag) {
  DIRTY = flag;
  const b = document.getElementById("dirtyBadge");
  b.textContent = flag ? "● Nesalvat" : "✓ Salvat";
  b.className = "dirty-badge " + (flag ? "dirty-on" : "dirty-off");
}

function setMsg(text) {
  document.getElementById("msg").textContent = text;
}

async function sendParam(sec, key, val) {
  if (!CFG[sec]) CFG[sec] = {};
  CFG[sec][key] = val;
  setDirty(true);
  await fetch("/api/config", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({section: sec, key, value: val})
  });
}

function renderTabs() {
  const box = document.getElementById("tabs");
  box.innerHTML = "";
  for (const t of TABS) {
    const btn = document.createElement("button");
    btn.className = "tab" + (t.id === ACTIVE_TAB ? " active" : "");
    btn.textContent = t.label;
    btn.onclick = () => { ACTIVE_TAB = t.id; renderTabs(); renderParams(); };
    box.appendChild(btn);
  }
}

function roundStep(val, step) {
  const dec = (String(step).split(".")[1] || "").length;
  return Number(val.toFixed(dec));
}

async function sendManual(l, r) {
  await fetch("/api/manual", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({ enabled: MANUAL_MODE, left: l, right: r })
  });
}

function setManualMode(on) {
  MANUAL_MODE = on;
  if (!on) stopManualMove();
  sendManual(0, 0);
  if (ACTIVE_TAB === "manual") renderParams();
  setMsg(on ? "MOD MANUAL ACTIV — ține apăsat pe săgeți sau folosește tastele ↑ ↓ ← → / WASD (necesită ARM)." : "Mod AUTO activ.");
}

function startManualMove(dir) {
  if (!MANUAL_MODE) {
    MANUAL_MODE = true;
    const sw = document.getElementById("swManualMode");
    if (sw) sw.checked = true;
  }
  let l = 0, r = 0;
  if (dir === "up")    { l = MANUAL_SPEED;  r = MANUAL_SPEED; }
  if (dir === "down")  { l = -MANUAL_SPEED; r = -MANUAL_SPEED; }
  if (dir === "left")  { l = -MANUAL_TURN;  r = MANUAL_TURN; }
  if (dir === "right") { l = MANUAL_TURN;   r = -MANUAL_TURN; }
  if (dir === "fl")    { l = MANUAL_SPEED * 0.45; r = MANUAL_SPEED; }
  if (dir === "fr")    { l = MANUAL_SPEED; r = MANUAL_SPEED * 0.45; }

  MANUAL_CMD = { l, r, dir };
  document.querySelectorAll(".dpad-btn").forEach(b => b.classList.toggle("active", b.dataset.dir === dir));
  sendManual(l, r);
  clearInterval(MANUAL_TIMER);
  MANUAL_TIMER = setInterval(() => sendManual(MANUAL_CMD.l, MANUAL_CMD.r), 140);
}

function stopManualMove() {
  clearInterval(MANUAL_TIMER);
  MANUAL_TIMER = null;
  MANUAL_CMD = { l: 0, r: 0, dir: null };
  document.querySelectorAll(".dpad-btn").forEach(b => b.classList.remove("active"));
  sendManual(0, 0);
}

function renderManualTab(box) {
  box.innerHTML = `
    <div class="param-item">
      <div class="toggle-row">
        <div>
          <div class="param-name">Activează Control Manual</div>
          <div class="param-hint">Când e ON, robotul ascultă doar de săgeți (watchdog 0.45s).</div>
        </div>
        <label class="switch">
          <input id="swManualMode" type="checkbox" ${MANUAL_MODE ? "checked" : ""} />
          <span class="slider-sw"></span>
        </label>
      </div>
    </div>

    <div class="param-item dpad-wrap">
      <div class="dpad">
        <button class="dpad-btn" data-dir="fl">↖<span>St.-Față</span></button>
        <button class="dpad-btn" data-dir="up">▲<span>Înainte</span></button>
        <button class="dpad-btn" data-dir="fr">↗<span>Dr.-Față</span></button>
        <button class="dpad-btn" data-dir="left">◀<span>Stânga</span></button>
        <button class="dpad-btn dpad-stop" data-dir="stop">■<span>STOP</span></button>
        <button class="dpad-btn" data-dir="right">▶<span>Dreapta</span></button>
        <div></div>
        <button class="dpad-btn" data-dir="down">▼<span>Înapoi</span></button>
        <div></div>
      </div>
      <div class="param-hint">Ține apăsat pe buton (mobil/mouse) sau folosește tastele <b>↑ ↓ ← →</b> / <b>W A S D</b>.</div>
    </div>

    <div class="param-item">
      <div class="param-top"><span class="param-name">Viteză manuală înainte/înapoi (%)</span><span id="lblManSpd" class="param-hint" style="font-family:monospace;color:#fff;">${MANUAL_SPEED}%</span></div>
      <div class="fine-row">
        <input id="slManSpd" type="range" min="20" max="100" step="2" value="${MANUAL_SPEED}" />
      </div>
    </div>
    <div class="param-item">
      <div class="param-top"><span class="param-name">Viteză rotire stânga/dreapta (%)</span><span id="lblManTurn" class="param-hint" style="font-family:monospace;color:#fff;">${MANUAL_TURN}%</span></div>
      <div class="fine-row">
        <input id="slManTurn" type="range" min="20" max="80" step="2" value="${MANUAL_TURN}" />
      </div>
    </div>
  `;

  document.getElementById("swManualMode").addEventListener("change", (e) => setManualMode(e.target.checked));
  document.getElementById("slManSpd").addEventListener("input", (e) => {
    MANUAL_SPEED = Number(e.target.value);
    document.getElementById("lblManSpd").textContent = MANUAL_SPEED + "%";
  });
  document.getElementById("slManTurn").addEventListener("input", (e) => {
    MANUAL_TURN = Number(e.target.value);
    document.getElementById("lblManTurn").textContent = MANUAL_TURN + "%";
  });

  box.querySelectorAll(".dpad-btn").forEach(btn => {
    const dir = btn.dataset.dir;
    if (dir === "stop") {
      btn.addEventListener("pointerdown", (e) => { e.preventDefault(); stopManualMove(); });
      return;
    }
    btn.addEventListener("pointerdown", (e) => { e.preventDefault(); startManualMove(dir); });
    btn.addEventListener("pointerup", stopManualMove);
    btn.addEventListener("pointerleave", stopManualMove);
    btn.addEventListener("pointercancel", stopManualMove);
  });
}

function renderParams() {
  const box = document.getElementById("paramList");
  box.innerHTML = "";
  if (ACTIVE_TAB === "manual") {
    renderManualTab(box);
    return;
  }
  const items = PARAMS.filter(p => p.tab === ACTIVE_TAB);
  for (const p of items) {
    const cur = CFG[p.sec]?.[p.key];
    const div = document.createElement("div");
    div.className = "param-item";

    if (p.type === "bool") {
      div.innerHTML = `<div class="toggle-row">
        <div><div class="param-name">${p.name}</div><div class="param-hint">${p.hint}</div></div>
        <label class="switch"><input type="checkbox" ${cur ? "checked" : ""} /><span class="slider-sw"></span></label>
      </div>`;
      div.querySelector("input").addEventListener("change", (e) => sendParam(p.sec, p.key, e.target.checked));
    } else if (p.type === "select") {
      const opts = p.options.map(o => `<option value="${o}" ${o === cur ? "selected" : ""}>${o}</option>`).join("");
      div.innerHTML = `<div class="toggle-row">
        <div><div class="param-name">${p.name}</div><div class="param-hint">${p.hint}</div></div>
        <select>${opts}</select>
      </div>`;
      div.querySelector("select").addEventListener("change", (e) => sendParam(p.sec, p.key, e.target.value));
    } else {
      const val = (cur !== undefined && cur !== null) ? cur : p.min;
      div.innerHTML = `
        <div class="param-top">
          <span class="param-name">${p.name}</span>
          <span class="param-hint">${p.hint}</span>
        </div>
        <div class="fine-row">
          <button class="fine-btn" data-d="-1">−</button>
          <input type="range" min="${p.min}" max="${p.max}" step="${p.step}" value="${val}" />
          <input class="fine-num" type="number" min="${p.min}" max="${p.max}" step="${p.step}" value="${val}" />
          <button class="fine-btn" data-d="1">+</button>
        </div>`;
      const rng = div.querySelector('input[type="range"]');
      const num = div.querySelector('input[type="number"]');
      const update = (nv) => {
        const clamped = Math.max(p.min, Math.min(p.max, roundStep(nv, p.step)));
        rng.value = clamped;
        num.value = clamped;
        sendParam(p.sec, p.key, clamped);
      };
      rng.addEventListener("input", () => update(parseFloat(rng.value)));
      num.addEventListener("change", () => { if (!isNaN(parseFloat(num.value))) update(parseFloat(num.value)); });
      div.querySelectorAll(".fine-btn").forEach(b => {
        b.addEventListener("click", () => update(parseFloat(num.value) + Number(b.dataset.d) * p.step));
      });
    }
    box.appendChild(div);
  }
}

async function applyPreset(name) {
  const p = PRESETS[name];
  if (!p) return;
  for (const [sec, kv] of Object.entries(p)) {
    for (const [k, v] of Object.entries(kv)) {
      await sendParam(sec, k, v);
    }
  }
  renderParams();
  setMsg(`Profil aplicat: ${name.toUpperCase()} (apasă Salvează dacă vrei să rămână permanent).`);
}

async function act(name) {
  if (name === "stop") {
    stopManualMove();
  } else if (name === "reset") {
    MANUAL_MODE = false;
    stopManualMove();
    if (ACTIVE_TAB === "manual") renderParams();
  }
  const r = await (await fetch("/api/action", {
    method: "POST",
    headers: {"Content-Type": "application/json"},
    body: JSON.stringify({action: name})
  })).json();
  setMsg(r.message || "OK");
}

async function saveConfig() {
  await act("save");
  setDirty(false);
}

async function reloadConfig() {
  await act("reload");
  CFG = await (await fetch("/api/config")).json();
  renderParams();
  setDirty(false);
}

async function pollStatus() {
  try {
    const s = await (await fetch("/api/status")).json();
    const st = document.getElementById("hState");
    st.textContent = (s.armed ? "● " : "○ ") + (s.state || "—");
    st.style.color = s.armed ? "#10b981" : "#f59e0b";
    document.getElementById("hIr").textContent = s.ir || "—";
    const us = document.getElementById("hUs");
    us.textContent = s.us_cm !== null ? (s.us_cm.toFixed(1) + " cm") : "—";
    us.style.color = s.obstacle ? "#ef4444" : "#f8fafc";
    document.getElementById("hPwm").textContent = `${Math.round(s.pwm_l)} / ${Math.round(s.pwm_r)}`;
  } catch (_) {}
}

// Tastatura: SPACE = STOP URGENTA; cand esti in modul/tab-ul Manual, sagetile si WASD misca robotul!
const KEY_MAP = {
  ArrowUp: "up", KeyW: "up",
  ArrowDown: "down", KeyS: "down",
  ArrowLeft: "left", KeyA: "left",
  ArrowRight: "right", KeyD: "right",
};
window.addEventListener("keydown", (e) => {
  if (document.activeElement.tagName === "INPUT") return;
  if (e.code === "Space") {
    e.preventDefault();
    stopManualMove();
    act("stop");
    return;
  }
  if ((MANUAL_MODE || ACTIVE_TAB === "manual") && KEY_MAP[e.code]) {
    e.preventDefault();
    if (!e.repeat) startManualMove(KEY_MAP[e.code]);
  }
});
window.addEventListener("keyup", (e) => {
  if (KEY_MAP[e.code] && MANUAL_CMD.dir === KEY_MAP[e.code]) {
    stopManualMove();
  }
});
window.addEventListener("blur", stopManualMove);

async function init() {
  CFG = await (await fetch("/api/config")).json();
  renderTabs();
  renderParams();
  setInterval(pollStatus, 250);
}
init();
</script>
</body>
</html>
"""


class WebDebugServer:
    def __init__(
        self,
        port: int,
        jpeg_quality: int,
        get_config_cb: Callable[[], Dict[str, Any]],
        update_param_cb: Callable[[str, str, Any], None],
        action_cb: Callable[[str], str],
        get_status_cb: Optional[Callable[[], Dict[str, Any]]] = None,
        manual_cb: Optional[Callable[[bool, float, float], None]] = None,
    ):
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._get_config = get_config_cb
        self._update_param = update_param_cb
        self._action = action_cb
        self._get_status = get_status_cb or (lambda: {})
        self._manual = manual_cb or (lambda _en, _l, _r: None)

        self._lock = threading.Lock()
        self._latest_jpg: Optional[bytes] = None
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def publish_frame(self, bgr_img: np.ndarray) -> None:
        ok, buf = cv2.imencode(".jpg", bgr_img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._lock:
                self._latest_jpg = buf.tobytes()

    def start(self) -> "WebDebugServer":
        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/":
                    body = HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/api/config":
                    body = json.dumps(parent._get_config()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/api/status":
                    body = json.dumps(parent._get_status()).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    try:
                        while True:
                            with parent._lock:
                                jpg = parent._latest_jpg
                            if jpg is not None:
                                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                            time.sleep(0.03)
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                    return

                self.send_error(404)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                payload = json.loads(raw.decode("utf-8") or "{}")

                if self.path == "/api/config":
                    parent._update_param(payload["section"], payload["key"], payload["value"])
                    resp = json.dumps({"ok": True}).encode("utf-8")
                elif self.path == "/api/manual":
                    parent._manual(
                        bool(payload.get("enabled", False)),
                        float(payload.get("left", 0.0)),
                        float(payload.get("right", 0.0)),
                    )
                    resp = json.dumps({"ok": True}).encode("utf-8")
                elif self.path == "/api/action":
                    msg = parent._action(payload.get("action", ""))
                    resp = json.dumps({"ok": True, "message": msg}).encode("utf-8")
                else:
                    self.send_error(404)
                    return

                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(resp)

            def log_message(self, _fmt, *_args):
                return

        self._server = ThreadingHTTPServer(("0.0.0.0", self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, name="WebDebugThread", daemon=True)
        self._thread.start()
        print(f"[WEB] Consola de calibrare fina pornita pe: http://localhost:{self.port} (sau http://<IP_PI>:{self.port})")
        return self

    def stop(self) -> None:
        if self._server is not None:
            try:
                self._server.shutdown()
            except Exception:
                pass
