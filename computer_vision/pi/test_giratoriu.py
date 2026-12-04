from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

DIGITS = [2, 3, 4]


def _render_digit_variants(size: int = 32) -> tuple[np.ndarray, np.ndarray]:
    """Construieste banca de sabloane normalizate (2, 3, 4) din fonturi sans-serif."""
    font_candidates = [
        "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "C:/Windows/Fonts/calibri.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ]
    fonts = []
    for fp in font_candidates:
        if Path(fp).exists():
            fonts.append(ImageFont.truetype(fp, 48))

    templates = []
    labels = []

    def add_normalized(bin_img: np.ndarray, digit: int) -> None:
        ys, xs = np.where(bin_img > 127)
        if len(xs) < 10:
            return
        x1, x2 = xs.min(), xs.max() + 1
        y1, y2 = ys.min(), ys.max() + 1
        crop = bin_img[y1:y2, x1:x2]
        # Pad la patrat pastrand proportiile + margine
        ch, cw = crop.shape
        side = int(max(ch, cw) * 1.25)
        canvas = np.zeros((side, side), dtype=np.uint8)
        oy = (side - ch) // 2
        ox = (side - cw) // 2
        canvas[oy:oy + ch, ox:ox + cw] = crop
        norm = cv2.resize(canvas, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
        norm = cv2.GaussianBlur(norm, (3, 3), 0.8)
        vec = norm.flatten()
        nrm = np.linalg.norm(vec)
        if nrm > 1e-6:
            templates.append(vec / nrm)
            labels.append(digit)

    for d in DIGITS:
        base_imgs = []
        for fnt in fonts:
            pil_im = Image.new("L", (80, 80), 0)
            draw = ImageDraw.Draw(pil_im)
            draw.text((18, 10), str(d), fill=255, font=fnt)
            base_imgs.append(np.array(pil_im))
        # Fallback OpenCV (util pe Raspberry Pi daca lipsesc fonturile TTF)
        cv_im = np.zeros((80, 80), dtype=np.uint8)
        cv2.putText(cv_im, str(d), (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 2.0, 255, 4, cv2.LINE_AA)
        base_imgs.append(cv_im)

        for base in base_imgs:
            # Variatii de unghi (-12..+12 deg) si grosime/perspectiva
            for angle in (-10, 0, 10):
                M = cv2.getRotationMatrix2D((40, 40), angle, 1.0)
                rot = cv2.warpAffine(base, M, (80, 80))
                add_normalized(rot, d)
                # Simuleaza vedere din unghi oblic (compresie pe orizontala)
                squished = cv2.resize(rot, (60, 80), interpolation=cv2.INTER_AREA)
                add_normalized(squished, d)
                # Simuleaza stroke mai gros (lumina puternica / bloom)
                thick = cv2.dilate(rot, np.ones((3, 3), np.uint8), iterations=1)
                add_normalized(thick, d)

    return np.vstack(templates).astype(np.float32), np.array(labels, dtype=np.int32)


TEMPLATE_MAT, TEMPLATE_LABELS = _render_digit_variants(size=32)


def read_giratoriu_digit(full_img: np.ndarray, xyxy: tuple[float, float, float, float]) -> tuple[int | None, float]:
    """Decupeaza centrul box-ului `giratoriu` si clasifica cifra dintre {2, 3, 4}."""
    H, W = full_img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 28 or bh < 28:
        return None, 0.0

    crop = full_img[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    # Masca eliptica centrala (raza 44% -> taie complet sageata circulara exterioara!)
    yy, xx = np.ogrid[:bh, :bw]
    nx = (xx - bw / 2.0) / max(bw / 2.0, 1.0)
    ny = (yy - bh / 2.0) / max(bh / 2.0, 1.0)
    inner_mask = (nx * nx + ny * ny) <= (0.44 ** 2)

    vals = gray[inner_mask]
    if vals.size < 25:
        return None, 0.0
    if float(np.percentile(vals, 95) - np.percentile(vals, 25)) < 14.0:
        return None, 0.0

    # Prag Otsu strict pe pixelii din interiorul cercului (robust si in contra-lumina)
    thr, _ = cv2.threshold(vals.reshape(-1, 1).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bw_img = ((gray > thr) & inner_mask).astype(np.uint8) * 255

    # Pastreaza componentele conectate din centrul cercului care nu ating marginea mastii
    border_ring = inner_mask & ~((nx * nx + ny * ny) <= (0.40 ** 2))
    num_lbl, lbl_map, stats, centroids = cv2.connectedComponentsWithStats(bw_img, connectivity=8)
    clean_digit = np.zeros_like(bw_img)
    for idx in range(1, num_lbl):
        area = stats[idx, cv2.CC_STAT_AREA]
        if area < max(6, int(0.004 * bw * bh)):
            continue
        comp = lbl_map == idx
        if np.any(comp & border_ring):
            continue  # Atinge sageata circulara -> ignoram
        clean_digit[comp] = 255

    ys, xs = np.where(clean_digit > 127)
    if len(xs) < 8:
        return None, 0.0

    dx1, dx2 = xs.min(), xs.max() + 1
    dy1, dy2 = ys.min(), ys.max() + 1
    dcrop = clean_digit[dy1:dy2, dx1:dx2]
    ch, cw = dcrop.shape
    side = int(max(ch, cw) * 1.25)
    canvas = np.zeros((side, side), dtype=np.uint8)
    oy = (side - ch) // 2
    ox = (side - cw) // 2
    canvas[oy:oy + ch, ox:ox + cw] = dcrop

    norm = cv2.resize(canvas, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32)
    norm = cv2.GaussianBlur(norm, (3, 3), 0.8)
    vec = norm.flatten()
    nrm = np.linalg.norm(vec)
    if nrm < 1e-6:
        return None, 0.0
    vec /= nrm

    # Similaritate cosinus cu toate sabloanele (super rapid: <1 ms)
    sims = TEMPLATE_MAT @ vec
    best_per_digit = {d: float(sims[TEMPLATE_LABELS == d].max()) for d in DIGITS}
    best_digit = max(best_per_digit, key=best_per_digit.get)
    return best_digit, best_per_digit[best_digit]


def main() -> None:
    model = YOLO("best.pt")  # pe Raspberry Pi: YOLO("best_ncnn_model")
    img_dir = Path("inferenta")
    out_dir = Path("runs/test_giratoriu")
    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jfif"}
    image_paths = sorted(p for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in exts)
    print(f"=== TEST INFERENTA + CIFRA GIRATORIU ({len(image_paths)} poze gasite) ===")
    if not image_paths:
        print("Continutul folderului inferenta/:", [p.name for p in img_dir.rglob("*")])
        return

    for p in image_paths:
        # Citire compatibila cu diacritice pe Windows
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"[SKIP] Nu pot citi {p}")
            continue

        r = model.predict(img, imgsz=320, conf=0.30, verbose=False)[0]
        vis = img.copy()
        summary = []
        has_giratoriu = False

        for b in r.boxes:
            cls_name = r.names[int(b.cls)]
            conf = float(b.conf)
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            label = f"{cls_name} {conf:.2f}"

            if cls_name == "giratoriu":
                has_giratoriu = True
                digit, dscore = read_giratoriu_digit(img, (x1, y1, x2, y2))
                label = f"giratoriu[{digit if digit else '?'}] {conf:.2f} (d={dscore:.2f})"

            summary.append(label)
            cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            cv2.putText(vis, label, (int(x1), max(20, int(y1) - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

        ok, buf = cv2.imencode(".jpg", vis)
        if ok:
            buf.tofile(str(out_dir / f"{p.stem}.jpg"))
        print(f"{p.name:30s} -> {summary if summary else 'NIMIC'}")

        if has_giratoriu:
            flipped = cv2.flip(img, 1)
            rf = model.predict(flipped, imgsz=320, conf=0.30, verbose=False)[0]
            f_dets = [f"{rf.names[int(b.cls)]} ({float(b.conf):.2f})" for b in rf.boxes]
            print(f"   [test sens invers (flip)]    -> {f_dets if f_dets else 'NIMIC DETECTAT'}")

    print(f"\nPozele adnotate au fost salvate in: {out_dir}")

if __name__ == "__main__":
    main()