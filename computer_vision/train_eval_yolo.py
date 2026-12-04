"""
train_eval_yolo.py
------------------
Antreneaza un model YOLO11n (sau YOLOv8n) pe dataset-ul de semne line-follower,
evalueaza pe seturile `val` si `test`, salveaza predictiile vizuale pe `test` si
exporta modelul in formate optimizate pentru Raspberry Pi (NCNN + ONNX).

ATENTIE: `fliplr=0.0` si `flipud=0.0` sunt dezactivate intentionat ca sa NU
oglindeasca semnele `dreapta` <-> `stanga` sau cifra `4` din `giratoriu`.

Rulare (Colab sau PC):
    pip install ultralytics
    python train_eval_yolo.py --data dataset/data.yaml --epochs 80 --imgsz 320
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def make_prediction_grid(pred_dir: Path, out_path: Path, cols: int = 5) -> None:
    """Combina imaginile cu predictii din folder intr-o singura grila de verificare."""
    imgs = sorted(
        p for p in pred_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    if not imgs:
        return

    tiles = []
    for p in imgs:
        im = cv2.imread(str(p))
        if im is None:
            continue
        oh, ow = im.shape[:2]
        w = 260
        im = cv2.resize(im, (w, int(round(oh * w / float(ow)))), interpolation=cv2.INTER_AREA)
        cv2.putText(
            im,
            p.stem[:26],
            (6, im.shape[0] - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        tiles.append(im)

    if not tiles:
        return

    max_h = max(t.shape[0] for t in tiles)
    max_w = max(t.shape[1] for t in tiles)
    padded = [
        cv2.copyMakeBorder(
            t, 0, max_h - t.shape[0], 0, max_w - t.shape[1], cv2.BORDER_CONSTANT, value=(20, 20, 20)
        )
        for t in tiles
    ]
    while len(padded) % cols != 0:
        padded.append(np.full((max_h, max_w, 3), 20, dtype=np.uint8))

    rows = [np.hstack(padded[i : i + cols]) for i in range(0, len(padded), cols)]
    grid = np.vstack(rows)
    cv2.imwrite(str(out_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 92])


def print_metrics_summary(title: str, metrics, names: dict) -> None:
    print(f"\n================ {title} ================")
    print(f"  Precision (mp): {metrics.box.mp:.4f}")
    print(f"  Recall    (mr): {metrics.box.mr:.4f}")
    print(f"  mAP@50        : {metrics.box.map50:.4f}")
    print(f"  mAP@50-95     : {metrics.box.map:.4f}")
    if hasattr(metrics.box, "ap_class_index") and metrics.box.ap_class_index is not None:
        print("  Per clasa (mAP@50 / mAP@50-95):")
        for i, cls_idx in enumerate(metrics.box.ap_class_index):
            cls_name = names.get(int(cls_idx), str(cls_idx))
            ap50 = float(metrics.box.ap50[i])
            ap = float(metrics.box.ap[i])
            print(f"    - {cls_name:12s}: mAP50={ap50:.4f} | mAP50-95={ap:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Antrenare, evaluare si export YOLO pentru semne line-follower.")
    parser.add_argument("--data", type=Path, default=Path("dataset/data.yaml"), help="Calea catre data.yaml.")
    parser.add_argument("--model", type=str, default="yolo11n.pt", help="Model de baza (yolo11n.pt sau yolov8n.pt).")
    parser.add_argument("--epochs", type=int, default=80, help="Numar de epoci de antrenare.")
    parser.add_argument("--imgsz", type=int, default=320, help="Rezolutia de intrare (320 e foarte rapid pe RPi).")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--patience", type=int, default=20, help="Early stopping patience.")
    parser.add_argument("--project", type=str, default="runs/signs", help="Directorul unde se salveaza rezultatele.")
    parser.add_argument("--name", type=str, default="yolo11n_320", help="Numele experimentului.")
    parser.add_argument("--skip-export", action="store_true", help="Sare peste exportul NCNN/ONNX.")
    args = parser.parse_args()

    data_yaml = args.data.resolve()
    if not data_yaml.exists():
        raise FileNotFoundError(f"Nu am gasit data.yaml la: {data_yaml}")

    # Asigura-te ca `path:` din data.yaml pointeaza absolut catre folderul lui data.yaml
    import yaml
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    cfg["path"] = str(data_yaml.parent.resolve())
    data_yaml.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")

    print(f"=== 1. Antrenare {args.model} pe {data_yaml} (imgsz={args.imgsz}, epochs={args.epochs}) ===")
    model = YOLO(args.model)
    train_results = model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        patience=args.patience,
        project=args.project,
        name=args.name,
        exist_ok=True,
        # CRITIC: Fara oglindire orizontala/verticala (dreapta != stanga, 4 != 4 oglindit)
        fliplr=0.0,
        flipud=0.0,
        # Augmentari utile pentru conditii reale de pista (iluminare, unghiuri, distante)
        hsv_h=0.015,
        hsv_s=0.50,
        hsv_v=0.45,
        degrees=10.0,
        translate=0.10,
        scale=0.45,
        perspective=0.0005,
        mosaic=0.8,
        close_mosaic=15,
        erasing=0.1,
        seed=42,
    )

    run_dir = Path(train_results.save_dir)
    best_pt = run_dir / "weights" / "best.pt"
    print(f"\nCel mai bun checkpoint salvat la: {best_pt}")

    # 2. Evaluare pe setul VAL si pe setul TEST (poze nevazute din poze_test/)
    best_model = YOLO(str(best_pt))

    val_metrics = best_model.val(
        data=str(data_yaml),
        split="val",
        imgsz=args.imgsz,
        project=args.project,
        name=f"{args.name}_eval_val",
        exist_ok=True,
    )
    print_metrics_summary("EVALUARE VAL", val_metrics, best_model.names)

    test_metrics = best_model.val(
        data=str(data_yaml),
        split="test",
        imgsz=args.imgsz,
        project=args.project,
        name=f"{args.name}_eval_test",
        exist_ok=True,
    )
    print_metrics_summary("EVALUARE TEST (poze_test)", test_metrics, best_model.names)

    # 3. Predictii vizuale pe toate imaginile de test
    test_images_dir = data_yaml.parent / "images" / "test"
    if test_images_dir.exists():
        print(f"\n=== 3. Predictii vizuale pe {test_images_dir} ===")
        pred_results = best_model.predict(
            source=str(test_images_dir),
            imgsz=args.imgsz,
            conf=0.35,
            save=True,
            project=args.project,
            name=f"{args.name}_test_preds",
            exist_ok=True,
        )
        pred_dir = Path(pred_results[0].save_dir)
        grid_path = run_dir / "test_predictions_grid.jpg"
        make_prediction_grid(pred_dir, grid_path, cols=5)
        print(f"Grila cu predictiile de test salvata la: {grid_path}")

    # 4. Export optimizat pentru Raspberry Pi (NCNN + ONNX)
    if not args.skip_export:
        print("\n=== 4. Export pentru Raspberry Pi (NCNN + ONNX) ===")
        ncnn_path = Path(best_model.export(format="ncnn", imgsz=args.imgsz))
        onnx_path = Path(best_model.export(format="onnx", imgsz=args.imgsz, simplify=True))

        # Impacheteaza modelul NCNN + best.pt + best.onnx intr-o singura arhiva de descarcat
        bundle_dir = run_dir / "raspberry_export"
        if bundle_dir.exists():
            shutil.rmtree(bundle_dir)
        bundle_dir.mkdir(parents=True, exist_ok=True)

        shutil.copytree(ncnn_path, bundle_dir / ncnn_path.name)
        shutil.copy2(best_pt, bundle_dir / "best.pt")
        if onnx_path.exists():
            shutil.copy2(onnx_path, bundle_dir / onnx_path.name)

        zip_base = run_dir / "raspberry_model_export"
        archive_path = shutil.make_archive(str(zip_base), "zip", root_dir=bundle_dir)
        print(f"\nArhiva gata pentru Raspberry Pi: {archive_path}")
        print(f"  Contine: {ncnn_path.name}/ (NCNN), best.onnx, best.pt")


if __name__ == "__main__":
    main()
