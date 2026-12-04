"""
prepare_dataset.py
------------------
Extrage cadre din videourile de pe track + pozele din `poze_test/`,
auto-eticheteaza semnele albastre circulare in format YOLO (inclusiv semnele
secundare din fundal, folosind un clasificator de pictograme in 2 pasi),
genereaza automat clasa `stanga` prin oglindirea curata a lui `dreapta` (daca
nu exista videouri native `stanga_*.mp4`), si construieste structura completa:

    dataset/
      data.yaml
      images/{train,val,test}/
      labels/{train,val,test}/
      preview/{preview_train.jpg, preview_val.jpg, preview_test.jpg}

Rulare:
    python prepare_dataset.py
"""

from __future__ import annotations

import argparse
import glob
import os
import random
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Configurare clase
# ---------------------------------------------------------------------------
CLASSES: List[str] = [
    "benzinarie",  # 0
    "dreapta",     # 1
    "fulger",      # 2
    "giratoriu",   # 3
    "stanga",      # 4
]
CLASS_TO_ID: Dict[str, int] = {name: i for i, name in enumerate(CLASSES)}

# Culori BGR pentru previzualizare
CLASS_COLORS: Dict[int, Tuple[int, int, int]] = {
    0: (0, 200, 255),   # benzinarie - galben-portocaliu
    1: (0, 255, 0),     # dreapta    - verde
    2: (0, 128, 255),   # fulger     - portocaliu
    3: (255, 0, 255),   # giratoriu  - magenta
    4: (255, 255, 0),   # stanga     - cyan
}


@dataclass
class Box:
    x: int
    y: int
    w: int
    h: int
    cls_id: Optional[int] = None
    conf: float = 1.0
    is_primary: bool = False


@dataclass
class SampleRecord:
    stem: str
    split: str  # "train", "val", "test"
    image: np.ndarray
    primary_cls: Optional[int]  # None pentru background
    boxes: List[Box] = field(default_factory=list)
    mirrored_from_dreapta: bool = False


# ---------------------------------------------------------------------------
# 1. Detector semne albastre circulare (2 niveluri: normal + contra-lumina)
# ---------------------------------------------------------------------------
def _extract_candidates_from_mask(
    mask: np.ndarray,
    gray: np.ndarray,
    scale: float,
    ow: int,
    oh: int,
) -> List[Tuple[float, int, Box]]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask_clean = cv2.morphologyEx(mask_clean, cv2.MORPH_CLOSE, kernel)

    cnts, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results: List[Tuple[float, int, Box]] = []

    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        if bw < 16 or bh < 16:
            continue

        ar = bw / float(bh)
        if ar < 0.35 or ar > 1.25:
            continue

        filled = np.zeros((bh, bw), dtype=np.uint8)
        cv2.drawContours(filled, [c - np.array([x, y])], -1, 255, -1)
        fa = cv2.countNonZero(filled)
        ext = fa / float(bw * bh)
        if ext < 0.64 or ext > 0.88:
            continue

        hull_area = cv2.contourArea(cv2.convexHull(c))
        sol = fa / float(max(hull_area, 1.0))
        if sol < 0.90:
            continue

        roi_blue = cv2.bitwise_and(mask[y : y + bh, x : x + bw], filled)
        roi_hole = cv2.bitwise_and(cv2.bitwise_not(mask[y : y + bh, x : x + bw]), filled)
        blue_cnt = cv2.countNonZero(roi_blue)
        hole_cnt = cv2.countNonZero(roi_hole)
        hr = hole_cnt / float(max(fa, 1))
        if hr < 0.04 or hr > 0.55:
            continue

        # Pictograma alba din interior trebuie sa fie clar mai luminoasa decat fondul albastru
        roi_gray = gray[y : y + bh, x : x + bw]
        mean_blue = float(roi_gray[roi_blue > 0].mean()) if blue_cnt > 0 else 0.0
        mean_hole = float(roi_gray[roi_hole > 0].mean()) if hole_cnt > 0 else 0.0
        if mean_hole < mean_blue + 15.0:
            continue

        # Adauga o mica margine (4%) ca sa cuprinda complet conturul discului
        pad_x = int(round(bw * 0.04))
        pad_y = int(round(bh * 0.04))
        ox = max(0, int(round((x - pad_x) / scale)))
        oy = max(0, int(round((y - pad_y) / scale)))
        ox2 = min(ow, int(round((x + bw + pad_x) / scale)))
        oy2 = min(oh, int(round((y + bh + pad_y) / scale)))

        # Scor de calitate geometrica (elipsa perfecta are ext ~0.785, sol ~1.0)
        geom_score = sol - abs(ext - 0.785)
        results.append((geom_score, fa, Box(x=ox, y=oy, w=ox2 - ox, h=oy2 - oy)))

    return results


def _box_iou(a: Box, b: Box) -> float:
    x1 = max(a.x, b.x)
    y1 = max(a.y, b.y)
    x2 = min(a.x + a.w, b.x + b.w)
    y2 = min(a.y + a.h, b.y + b.h)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = a.w * a.h + b.w * b.h - inter
    return inter / float(max(union, 1))


def detect_blue_signs(img: np.ndarray) -> List[Box]:
    """Detecteaza toate semnele albastre circulare (atat iluminate normal cat si in contra-lumina)."""
    oh, ow = img.shape[:2]
    target_w = 480.0
    scale = target_w / float(ow)
    im = cv2.resize(img, (int(target_w), int(round(oh * scale))), interpolation=cv2.INTER_AREA)

    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(im)
    b_i, g_i, r_i = b.astype(np.int16), g.astype(np.int16), r.astype(np.int16)

    # Nivel 1: semne iluminate normal (elimina complet umbrele de pe monitoarele negre!)
    mask_bright = cv2.bitwise_and(
        cv2.inRange(hsv, (94, 130, 58), (114, 255, 255)),
        (((b_i - r_i) > 22) & ((g_i - r_i) > 8) & (b_i > 55)).astype(np.uint8) * 255,
    )
    cands_bright = _extract_candidates_from_mask(mask_bright, gray, scale, ow, oh)

    # Nivel 2: semne intunecate in contra-lumina (ex. giratoriu / benzinarie cu fereastra in spate)
    mask_dark = cv2.bitwise_and(
        cv2.inRange(hsv, (93, 105, 22), (120, 255, 255)),
        (((b_i - r_i) > 13) & (b_i > 24)).astype(np.uint8) * 255,
    )
    cands_dark = _extract_candidates_from_mask(mask_dark, gray, scale, ow, oh)

    # Combina candidatii: prefera detectiile curate din Nivel 1 cand se suprapun
    merged: List[Tuple[int, Box]] = []
    for _score, fa, box in sorted(cands_bright, key=lambda t: t[1], reverse=True):
        if all(_box_iou(box, existing) < 0.25 for _, existing in merged):
            merged.append((fa, box))

    for _score, fa, box in sorted(cands_dark, key=lambda t: t[1], reverse=True):
        if all(_box_iou(box, existing) < 0.25 for _, existing in merged):
            merged.append((fa, box))

    # Sorteaza descrescator dupa arie (primul este semnul principal din prim-plan)
    merged.sort(key=lambda item: item[0], reverse=True)
    return [b for _, b in merged]


# ---------------------------------------------------------------------------
# 2. Extractor de feature-uri din interiorul semnului (invariant la iluminare)
# ---------------------------------------------------------------------------
def extract_icon_feature(img: np.ndarray, box: Box, size: int = 32) -> np.ndarray:
    """Extrage o harta binara + contrast normalizat 32x32 a pictogramei albe (invarianta la lumina)."""
    crop = img[box.y : box.y + box.h, box.x : box.x + box.w]
    if crop.size == 0:
        return np.zeros(size * size, dtype=np.float32)

    resized = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # Aplica masca circulara interioara (ignora colturile din fundal si marginea de carton)
    yy, xx = np.ogrid[:size, :size]
    center = (size - 1) / 2.0
    radius = size * 0.40
    circle_mask = ((xx - center) ** 2 + (yy - center) ** 2) <= radius ** 2

    # Binarizare adaptiva pe pixelii din interiorul cercului (invariant la contra-lumina vs lumina tare)
    vals = gray[circle_mask].astype(np.float32)
    p25 = float(np.percentile(vals, 25))
    p92 = float(np.percentile(vals, 92))
    denom = max(p92 - p25, 10.0)
    stretched = np.clip((gray.astype(np.float32) - p25) / denom, 0.0, 1.0)

    # Prag soft-binary pentru forma pura a simbolului alb
    soft_bin = np.clip((stretched - 0.55) * 4.0, 0.0, 1.0)
    out = np.zeros_like(soft_bin)
    out[circle_mask] = soft_bin[circle_mask]
    return out.flatten()


# ---------------------------------------------------------------------------
# 3. Extragere cadre din videouri (split temporal fara scurgeri train/val)
# ---------------------------------------------------------------------------
def infer_class_from_name(filename: str) -> Optional[str]:
    low = Path(filename).stem.lower()
    if low.startswith("background") or low.startswith("fundal") or low.startswith("empty"):
        return "background"
    for cls_name in CLASSES:
        if low.startswith(cls_name):
            return cls_name
    return None


def sample_video_frames(
    video_path: Path,
    cls_name: str,
    target_frames: int,
    val_ratio: float = 0.20,
    gap_ratio: float = 0.05,
) -> List[SampleRecord]:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        cap.release()
        return []

    # Esantionare uniforma pe toata durata videoului
    n_samples = min(total, max(10, target_frames))
    indices = np.linspace(0, total - 1, n_samples, dtype=int)
    indices = sorted(set(int(i) for i in indices))

    # Split temporal cu zona tampon (gap) intre train si val
    train_end = int(len(indices) * (1.0 - val_ratio - gap_ratio))
    val_start = int(len(indices) * (1.0 - val_ratio))

    cls_id = None if cls_name == "background" else CLASS_TO_ID[cls_name]
    records: List[SampleRecord] = []

    for seq_idx, frame_idx in enumerate(indices):
        if train_end <= seq_idx < val_start:
            continue  # Buffer temporal: previne cadre aproape identice in train & val
        split = "train" if seq_idx < train_end else "val"

        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret or frame is None:
            continue

        if cls_id is None:
            records.append(
                SampleRecord(
                    stem=f"{video_path.stem}_f{frame_idx:04d}",
                    split=split,
                    image=frame,
                    primary_cls=None,
                    boxes=[],
                )
            )
            continue

        boxes = detect_blue_signs(frame)
        if not boxes:
            continue

        # Cel mai mare semn detectat este semnul principal filmat in acest video
        boxes[0].cls_id = cls_id
        boxes[0].conf = 1.0
        boxes[0].is_primary = True

        records.append(
            SampleRecord(
                stem=f"{video_path.stem}_f{frame_idx:04d}",
                split=split,
                image=frame,
                primary_cls=cls_id,
                boxes=boxes,
            )
        )

    cap.release()
    return records


def mirror_record_as_stanga(rec: SampleRecord) -> Optional[SampleRecord]:
    """Oglindeste orizontal un cadru `dreapta` (doar daca nu are alte clase)."""
    dreapta_id = CLASS_TO_ID["dreapta"]
    stanga_id = CLASS_TO_ID["stanga"]
    if any(b.cls_id != dreapta_id for b in rec.boxes):
        return None

    h, w = rec.image.shape[:2]
    flipped_img = cv2.flip(rec.image, 1)
    flipped_boxes: List[Box] = []
    for b in rec.boxes:
        nx = max(0, w - (b.x + b.w))
        flipped_boxes.append(
            Box(x=nx, y=b.y, w=b.w, h=b.h, cls_id=stanga_id, conf=b.conf, is_primary=b.is_primary)
        )

    new_stem = rec.stem.replace("dreapta", "stanga_mirror", 1)
    if new_stem == rec.stem:
        new_stem = f"stanga_mirror_{rec.stem}"

    return SampleRecord(
        stem=new_stem,
        split=rec.split,
        image=flipped_img,
        primary_cls=stanga_id,
        boxes=flipped_boxes,
        mirrored_from_dreapta=True,
    )


# ---------------------------------------------------------------------------
# 4. Scriere dataset YOLO + grile vizuale de verificare
# ---------------------------------------------------------------------------
def save_yolo_sample(rec: SampleRecord, out_root: Path) -> None:
    img_dir = out_root / "images" / rec.split
    lbl_dir = out_root / "labels" / rec.split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f"{rec.stem}.jpg"
    lbl_path = lbl_dir / f"{rec.stem}.txt"

    cv2.imwrite(str(img_path), rec.image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])

    ih, iw = rec.image.shape[:2]
    lines: List[str] = []
    for b in rec.boxes:
        if b.cls_id is None:
            continue
        xc = (b.x + b.w / 2.0) / float(iw)
        yc = (b.y + b.h / 2.0) / float(ih)
        bw = b.w / float(iw)
        bh = b.h / float(ih)
        lines.append(f"{b.cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")

    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def draw_annotated(rec: SampleRecord, width: int = 240) -> np.ndarray:
    oh, ow = rec.image.shape[:2]
    scale = width / float(ow)
    vis = cv2.resize(rec.image, (width, int(round(oh * scale))), interpolation=cv2.INTER_AREA)

    for b in rec.boxes:
        if b.cls_id is None:
            continue
        x1 = int(round(b.x * scale))
        y1 = int(round(b.y * scale))
        x2 = int(round((b.x + b.w) * scale))
        y2 = int(round((b.y + b.h) * scale))
        color = CLASS_COLORS.get(b.cls_id, (255, 255, 255))
        thickness = 2 if b.is_primary else 1
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, thickness)
        tag = f"{CLASSES[b.cls_id]}" if b.is_primary else f"{CLASSES[b.cls_id]}({b.conf:.2f})"
        cv2.putText(
            vis,
            tag,
            (x1, max(14, y1 - 4)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        vis,
        rec.stem[:26],
        (4, vis.shape[0] - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return vis


def save_preview_grid(records: List[SampleRecord], out_path: Path, max_items: int = 20, cols: int = 5) -> None:
    if not records:
        return
    # Alege exemple echilibrate din fiecare clasa
    by_cls: Dict[Optional[int], List[SampleRecord]] = {}
    for r in records:
        by_cls.setdefault(r.primary_cls, []).append(r)

    chosen: List[SampleRecord] = []
    per_cls = max(1, max_items // max(1, len(by_cls)))
    for cls_key in sorted(by_cls.keys(), key=lambda k: -1 if k is None else k):
        pool = by_cls[cls_key]
        step = max(1, len(pool) // per_cls)
        chosen.extend(pool[::step][:per_cls])
    chosen = chosen[:max_items]

    tiles = [draw_annotated(r, width=220) for r in chosen]
    max_h = max(t.shape[0] for t in tiles)
    max_w = max(t.shape[1] for t in tiles)
    padded = [
        cv2.copyMakeBorder(t, 0, max_h - t.shape[0], 0, max_w - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20))
        for t in tiles
    ]
    while len(padded) % cols != 0:
        padded.append(np.full((max_h, max_w, 3), 20, dtype=np.uint8))

    rows = [np.hstack(padded[i : i + cols]) for i in range(0, len(padded), cols)]
    grid = np.vstack(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Extragere si auto-etichetare YOLO pentru semne line-follower.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent, help="Folderul cu videourile.")
    parser.add_argument("--test-dir", type=Path, default=None, help="Folderul cu poze_test (implicit <root>/poze_test).")
    parser.add_argument("--out", type=Path, default=None, help="Folderul de iesire dataset (implicit <root>/dataset).")
    parser.add_argument("--frames-per-class", type=int, default=140, help="Numar tinta de cadre extrase per clasa.")
    parser.add_argument("--secondary-conf", type=float, default=0.80, help="Prag incredere pentru semne secundare.")
    parser.add_argument("--no-mirror-stanga", action="store_true", help="Nu genera automat clasa stanga din dreapta.")
    args = parser.parse_args()

    root: Path = args.root
    test_dir: Path = args.test_dir or (root / "poze_test")
    out_root: Path = args.out or (root / "dataset")

    random.seed(42)
    np.random.seed(42)

    # 1. Descopera videourile pe clase
    videos_by_cls: Dict[str, List[Path]] = {}
    for mp4 in sorted(root.glob("*.mp4")):
        cls_name = infer_class_from_name(mp4.name)
        if cls_name is None:
            print(f"[SKIP] Nu recunosc clasa din numele videoului: {mp4.name}")
            continue
        videos_by_cls.setdefault(cls_name, []).append(mp4)

    print("=== Videouri gasite ===")
    for k, vlist in videos_by_cls.items():
        print(f"  {k:12s}: {[p.name for p in vlist]}")

    # 2. Pasul 1: Extrage cadre si eticheteaza semnul principal din fiecare cadru
    all_records: List[SampleRecord] = []
    for cls_name, vlist in videos_by_cls.items():
        # Imparte bugetul de cadre proportional cu numarul de cadre ale fiecarui video
        counts = []
        for vp in vlist:
            cap = cv2.VideoCapture(str(vp))
            counts.append(max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))))
            cap.release()
        total_cnt = sum(counts)

        cls_records: List[SampleRecord] = []
        for vp, cnt in zip(vlist, counts):
            quota = max(12, int(round(args.frames_per_class * (cnt / float(total_cnt)))))
            recs = sample_video_frames(vp, cls_name, target_frames=quota)
            print(f"  -> {vp.name:20s}: extras {len(recs)} cadre valide (tinta {quota})")
            cls_records.extend(recs)
        all_records.extend(cls_records)

    # 3. Incarca si auto-eticheteaza pozele din poze_test/
    test_records: List[SampleRecord] = []
    if test_dir.exists():
        print(f"\n=== Procesare {test_dir.name}/ ===")
        for img_path in sorted(test_dir.iterdir()):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            cls_name = infer_class_from_name(img_path.name)
            if cls_name is None:
                print(f"  [SKIP] Clasa necunoscuta pentru {img_path.name}")
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            cls_id = None if cls_name == "background" else CLASS_TO_ID[cls_name]
            boxes = [] if cls_id is None else detect_blue_signs(img)
            if cls_id is not None and not boxes:
                print(f"  [WARN] Nu am detectat semn in {img_path.name}!")
                continue
            if boxes:
                boxes[0].cls_id = cls_id
                boxes[0].conf = 1.0
                boxes[0].is_primary = True
            test_records.append(
                SampleRecord(
                    stem=img_path.stem,
                    split="test",
                    image=img,
                    primary_cls=cls_id,
                    boxes=boxes,
                )
            )
            print(f"  -> {img_path.name:26s}: {len(boxes)} semn(e) detectate")
    all_records.extend(test_records)

    # 4. Genereaza `stanga` prin oglindirea lui `dreapta` daca nu exista videouri native de stanga
    has_native_stanga = "stanga" in videos_by_cls
    if not args.no_mirror_stanga and not has_native_stanga:
        dreapta_id = CLASS_TO_ID["dreapta"]
        mirrored: List[SampleRecord] = []
        for rec in all_records:
            if rec.primary_cls == dreapta_id:
                m = mirror_record_as_stanga(rec)
                if m is not None:
                    mirrored.append(m)
        print(f"\n=== Generare automata clasa `stanga` (oglindire `dreapta`) ===")
        print(f"  -> Adaugat {len(mirrored)} imagini `stanga` (train/val/test)")
        all_records.extend(mirrored)

    # 5. Pasul 2: Antreneaza un mic clasificator de pictograme pe semnele principale
    #    ca sa etichetam corect si semnele secundare vizibile in fundal!
    X_feats: List[np.ndarray] = []
    y_labels: List[int] = []
    for rec in all_records:
        if rec.split == "test" or not rec.boxes:
            continue
        prim = rec.boxes[0]
        if prim.cls_id is None:
            continue
        X_feats.append(extract_icon_feature(rec.image, prim))
        y_labels.append(prim.cls_id)

    X_arr = np.asarray(X_feats, dtype=np.float32)
    y_arr = np.asarray(y_labels, dtype=np.int64)

    clf = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64,), max_iter=300, random_state=42),
    )
    cv_scores = cross_val_score(clf, X_arr, y_arr, cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42))
    clf.fit(X_arr, y_arr)

    # Calculeaza prototipul mediu (centroid) per clasa pentru verificare de similaritate cosinus
    centroids: Dict[int, np.ndarray] = {}
    for cid in range(len(CLASSES)):
        cls_feats = X_arr[y_arr == cid]
        if len(cls_feats) > 0:
            c = cls_feats.mean(axis=0)
            centroids[cid] = c / (np.linalg.norm(c) + 1e-8)

    print(f"\n=== Clasificator pasul 2 (pentru semne secundare din fundal) ===")
    print(f"  Acuratete 5-fold CV pe semnele principale: {cv_scores.mean() * 100:.2f}% (+/- {cv_scores.std() * 100:.2f}%)")

    sec_labeled = 0
    sec_dropped = 0
    for rec in all_records:
        if len(rec.boxes) <= 1:
            continue
        kept = [rec.boxes[0]]
        for b in rec.boxes[1:]:
            # Semnele secundare din fundal sunt circulare (respinge reflexii verticale subtiri de pe monitor)
            ar = b.w / float(max(b.h, 1))
            if ar < 0.65 or ar > 1.25:
                sec_dropped += 1
                continue
            feat_vec = extract_icon_feature(rec.image, b)
            probs = clf.predict_proba(feat_vec.reshape(1, -1))[0]
            pred_cls = int(np.argmax(probs))
            pred_conf = float(probs[pred_cls])
            # Verifica si similaritatea cosinus fata de prototipul clasei prezise
            norm_f = feat_vec / (np.linalg.norm(feat_vec) + 1e-8)
            cos_sim = float(np.dot(norm_f, centroids[pred_cls])) if pred_cls in centroids else 0.0
            if pred_conf >= args.secondary_conf and cos_sim >= 0.45:
                b.cls_id = pred_cls
                b.conf = pred_conf
                b.is_primary = False
                kept.append(b)
                sec_labeled += 1
            else:
                sec_dropped += 1
        rec.boxes = kept

    print(f"  Semne secundare etichetate (conf >= {args.secondary_conf:.2f}): {sec_labeled}")
    print(f"  Semne secundare prea mici/neclare ignorate: {sec_dropped}")

    # 6. Salveaza dataset-ul YOLO curat
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    for rec in all_records:
        save_yolo_sample(rec, out_root)

    # Genereaza data.yaml
    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASSES),
        "names": {i: name for i, name in enumerate(CLASSES)},
    }
    with open(out_root / "data.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(data_yaml, f, sort_keys=False, allow_unicode=True)

    # Genereaza previzualizari vizuale pentru train, val, test
    for split_name in ["train", "val", "test"]:
        split_recs = [r for r in all_records if r.split == split_name]
        save_preview_grid(split_recs, out_root / "preview" / f"preview_{split_name}.jpg", max_items=20, cols=5)

    # 7. Raport final pe split si pe clasa
    print("\n=== SUMAR FINAL DATASET ===")
    for split_name in ["train", "val", "test"]:
        split_recs = [r for r in all_records if r.split == split_name]
        box_counts = {name: 0 for name in CLASSES}
        for r in split_recs:
            for b in r.boxes:
                if b.cls_id is not None:
                    box_counts[CLASSES[b.cls_id]] += 1
        print(f"  {split_name:5s}: {len(split_recs):4d} imagini | instante per clasa: {box_counts}")

    print(f"\nDataset generat cu succes in: {out_root}")
    print(f"Verifica vizual etichetele in: {out_root / 'preview'}")


if __name__ == "__main__":
    main()
