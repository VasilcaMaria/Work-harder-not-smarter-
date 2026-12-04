from pathlib import Path
from ultralytics import YOLO

model = YOLO("best.pt")  # sau "best.pt" pe PC
results = model.predict(source="inferenta", imgsz=320, conf=0.30, save=True)

for r in results:
    dets = [f"{r.names[int(b.cls)]} ({float(b.conf):.2f})" for b in r.boxes]
    print(f"{Path(r.path).name:30s} -> {dets if dets else 'NIMIC'} | {r.speed['inference']:.1f} ms")