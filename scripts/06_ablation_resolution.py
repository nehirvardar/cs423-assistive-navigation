"""Resolution & Training-Schedule Ablation Script (640px vs. 1280px on Test Split).

Compares a baseline YOLO detector trained at `imgsz=640` against the upgraded
detector trained at `imgsz=1280` (+ Cosine LR & Close-Mosaic) under the same
fixed random seed (Seed 42) on the held-out KITTI test split.
Supports both `yolov10n` (Pipeline 1) and `yolov8n` (Pipeline 2).
"""

import argparse
import json
from pathlib import Path
import sys
import time
import cv2
import numpy as np
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.kitti_calibration import parse_kitti_label_file
from src.detectors.yolo_detector import YoloDetector
from src.evaluation.detection_metrics import evaluate_detection_metrics
from src.pipelines.runner import ObstaclePrediction


def find_640_checkpoint(ckpt_dir: Path, model_name: str, explicit_path: str | None) -> Path | None:
    if explicit_path:
        p = Path(explicit_path)
        return p if p.exists() else None
    # Prefer model-specific 640 checkpoint (e.g. yolov10n_kitti_seed42_imgsz640.pt)
    specific = sorted(ckpt_dir.glob(f"*{model_name}*640*.pt"))
    if specific:
        return specific[0]
    generic = sorted(ckpt_dir.glob("*640*.pt"))
    return generic[0] if generic else None


def evaluate_single_detector(
    det: YoloDetector,
    eval_ids: list[str],
    img_dir: Path,
    all_gts_per_frame: list,
    desc: str,
) -> tuple[dict, float, float]:
    preds_per_frame = []
    times_ms = []

    for img_id in tqdm(eval_ids, desc=desc):
        img_path = img_dir / f"{img_id}.png"
        if not img_path.exists():
            img_path = img_dir / f"{img_id}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        t0 = time.perf_counter()
        dets = det.predict(img)
        t1 = time.perf_counter()
        times_ms.append((t1 - t0) * 1000.0)

        preds_per_frame.append(
            [ObstaclePrediction(d.bbox, d.score, d.class_id, d.class_name, 10.0) for d in dets]
        )

    metrics = evaluate_detection_metrics(preds_per_frame, all_gts_per_frame)
    mean_ms = float(np.mean(times_ms)) if times_ms else 0.0
    fps = 1000.0 / max(1e-3, mean_ms)
    return metrics, mean_ms, fps


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate imgsz=640 vs imgsz=1280 ablation on KITTI.")
    parser.add_argument("--model", type=str, default="yolov10n", choices=["yolov10n", "yolov8n"])
    parser.add_argument("--split-config", type=str, default="configs/split_config.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument("--ckpt-640", type=str, default=None, help="Path to 640px seed-42 checkpoint")
    parser.add_argument("--ckpt-1280", type=str, default=None, help="Path to 1280px seed-42 checkpoint")
    parser.add_argument("--output-dir", type=str, default="results")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with open(args.split_config, "r", encoding="utf-8") as f:
        split_cfg = yaml.safe_load(f)

    ds_cfg = split_cfg["dataset"]
    split_file = Path(ds_cfg["splits_dir"]) / f"{args.split}.txt"
    if not split_file.exists():
        print(f"[ERROR] Split file {split_file} not found. Run `python scripts/01_prepare_data.py` first.")
        sys.exit(1)

    eval_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    img_dir = Path(ds_cfg["image_dir"])
    lbl_dir = Path(ds_cfg["label_dir"])

    all_gts_per_frame = []
    for img_id in eval_ids:
        img_path = img_dir / f"{img_id}.png"
        if not img_path.exists():
            img_path = img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            continue
        all_gts_per_frame.append(
            parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=split_cfg.get("class_mapping"))
        )

    ckpt_640 = find_640_checkpoint(Path("checkpoints"), args.model, args.ckpt_640)
    ckpt_1280 = Path(args.ckpt_1280) if args.ckpt_1280 else Path("checkpoints") / f"{args.model}_kitti_seed42.pt"

    if not ckpt_1280.exists():
        print(f"[ERROR] 1280px checkpoint not found at {ckpt_1280}")
        sys.exit(1)

    report = {
        "model": args.model,
        "split": args.split,
        "num_frames": len(all_gts_per_frame),
        "variants": {},
    }

    if ckpt_640 and ckpt_640.exists():
        print(f"[INFO] Evaluating {args.model} 640px baseline checkpoint: {ckpt_640}")
        det_640 = YoloDetector(weights_path=ckpt_640, fallback_pretrained=f"{args.model}.pt", device=args.device, imgsz=640)
        m640, ms640, fps640 = evaluate_single_detector(
            det_640, eval_ids, img_dir, all_gts_per_frame, desc=f"Evaluating {args.model} imgsz=640 (Seed 42)"
        )
        report["variants"]["imgsz_640"] = {
            "checkpoint": str(ckpt_640),
            "detection": m640,
            "detector_latency_ms": ms640,
            "detector_fps": fps640,
        }
    else:
        print(
            f"[WARNING] No `*{args.model}*640*.pt` checkpoint found in `checkpoints/`. "
            "Evaluating 1280px Seed 42 only."
        )

    print(f"[INFO] Evaluating {args.model} 1280px upgraded checkpoint: {ckpt_1280}")
    det_1280 = YoloDetector(weights_path=ckpt_1280, fallback_pretrained=f"{args.model}.pt", device=args.device, imgsz=1280)
    m1280, ms1280, fps1280 = evaluate_single_detector(
        det_1280, eval_ids, img_dir, all_gts_per_frame, desc=f"Evaluating {args.model} imgsz=1280 (Seed 42)"
    )
    report["variants"]["imgsz_1280"] = {
        "checkpoint": str(ckpt_1280),
        "detection": m1280,
        "detector_latency_ms": ms1280,
        "detector_fps": fps1280,
    }

    print("\n" + "=" * 90)
    print(f"RESOLUTION & SCHEDULE ABLATION ({args.model.upper()}) ON {args.split.upper()} SPLIT (FIXED SEED = 42)")
    print("=" * 90)
    print(
        f"{'Variant':<20} | {'Car AP50':>9} | {'Ped AP50':>9} | {'Cyc AP50':>9} | "
        f"{'mAP@0.5':>9} | {'mAP50:95':>9} | {'Det FPS':>8}"
    )
    print("-" * 90)
    for key, label in [("imgsz_640", "640px (Baseline)"), ("imgsz_1280", "1280px + CosLR")]:
        if key not in report["variants"]:
            continue
        v = report["variants"][key]
        d = v["detection"]
        print(
            f"{label:<20} | {d['Car']['AP@0.5']:>9.4f} | {d['Pedestrian']['AP@0.5']:>9.4f} | "
            f"{d['Cyclist']['AP@0.5']:>9.4f} | {d['mAP_All']['AP@0.5']:>9.4f} | "
            f"{d['mAP_All']['AP@0.5:0.95']:>9.4f} | {v['detector_fps']:>8.1f}"
        )
    print("=" * 90)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"ablation_resolution_{args.model}_{args.split}.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"[SUCCESS] Saved resolution ablation results to {out_json}")


if __name__ == "__main__":
    main()
