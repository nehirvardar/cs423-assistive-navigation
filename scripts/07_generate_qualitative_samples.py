"""Fast Qualitative & Failure-Case Figure Generator for the IEEE Final Report.

Scans `data/splits/test.txt` annotations in milliseconds to select diverse, non-adjacent
street scenes containing:
1. Pedestrians (close & mid-range assistive navigation scenarios)
2. Cyclists & Mixed traffic (Pedestrian + Car + Cyclist)
3. Challenging / Occluded cases (heavily occluded or distant pedestrians for Error Analysis)

Runs the selected pipeline(s) ONLY on those ~10 curated frames (finishes in ~10 seconds!)
and saves stacked [Detection + Distance Boxes | Colorized Metric Depth Map] figures
into `results/qualitative/`.
"""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.kitti_calibration import KittiCalibration, parse_kitti_label_file
from src.depth.depth_anything_v2 import DepthAnythingV2MetricOutdoor
from src.depth.midas_aligned import MidasSmallAlignedEstimator
from src.depth.pinhole_distance import PinholeDistanceEstimator
from src.detectors.hog_svm import HogSvmPedestrianDetector
from src.detectors.yolo_detector import YoloDetector
from src.evaluation.visualize import colorize_depth_map, draw_obstacles_on_image
from src.pipelines.runner import ObstacleDistancePipeline


def select_diverse_test_frames(
    eval_ids: list[str],
    lbl_dir: Path,
    class_mapping: dict | None,
) -> list[tuple[str, str]]:
    """Selects ~10 diverse frames across distinct drives prioritizing Pedestrians & Cyclists."""
    selected: list[tuple[str, str]] = []
    counts = {"pedestrian": 0, "mixed_ped_car": 0, "cyclist": 0, "challenging_occluded": 0}
    last_idx = -30

    for idx, img_id in enumerate(eval_ids):
        if idx - last_idx < 25:
            continue
        gts = parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=class_mapping)
        if not gts:
            continue

        peds = [g for g in gts if g.cls_name == "Pedestrian"]
        cycs = [g for g in gts if g.cls_name == "Cyclist"]
        cars = [g for g in gts if g.cls_name == "Car"]
        occluded_peds = [p for p in peds if p.occlusion >= 1 or p.box_height_px < 45]

        tag = None
        if len(peds) >= 2 and counts["pedestrian"] < 3:
            tag = "pedestrian_multi"
            counts["pedestrian"] += 1
        elif len(peds) >= 1 and len(cars) >= 1 and counts["mixed_ped_car"] < 3:
            tag = "mixed_ped_car"
            counts["mixed_ped_car"] += 1
        elif len(cycs) >= 1 and counts["cyclist"] < 2:
            tag = "cyclist_scene"
            counts["cyclist"] += 1
        elif len(occluded_peds) >= 1 and counts["challenging_occluded"] < 2:
            tag = "challenging_occluded"
            counts["challenging_occluded"] += 1

        if tag is not None:
            selected.append((img_id, tag))
            last_idx = idx
            if len(selected) >= 10:
                break

    # Fallback if fewer than 10 matched strict multi-ped criteria
    if len(selected) < 6:
        used_ids = {s[0] for s in selected}
        for img_id in eval_ids:
            if img_id in used_ids:
                continue
            gts = parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=class_mapping)
            if any(g.cls_name in ("Pedestrian", "Cyclist") for g in gts):
                selected.append((img_id, "pedestrian_or_cyclist"))
                if len(selected) >= 8:
                    break

    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate curated Pedestrian/Cyclist qualitative figures in ~10s.")
    parser.add_argument("--split-config", type=str, default="configs/split_config.yaml")
    parser.add_argument("--eval-config", type=str, default="configs/eval_config.yaml")
    parser.add_argument("--split", type=str, default="test", choices=["val", "test"])
    parser.add_argument(
        "--pipelines",
        type=str,
        nargs="+",
        default=["pipeline1"],
        choices=["pipeline1", "pipeline2", "pipeline3"],
    )
    parser.add_argument("--output-dir", type=str, default="results/qualitative")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with open(args.split_config, "r", encoding="utf-8") as f:
        split_cfg = yaml.safe_load(f)
    with open(args.eval_config, "r", encoding="utf-8") as f:
        eval_cfg = yaml.safe_load(f)

    ds_cfg = split_cfg["dataset"]
    split_file = Path(ds_cfg["splits_dir"]) / f"{args.split}.txt"
    eval_ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]

    img_dir = Path(ds_cfg["image_dir"])
    lbl_dir = Path(ds_cfg["label_dir"])
    cal_dir = Path(ds_cfg["calib_dir"])
    depth_dir = Path(ds_cfg["processed_dir"]) / "depth_maps"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    curated = select_diverse_test_frames(eval_ids, lbl_dir, split_cfg.get("class_mapping"))
    print(f"[INFO] Selected {len(curated)} diverse Pedestrian/Cyclist scenes from {args.split} split.")

    m_cfg = eval_cfg["models"]
    box_strategy = eval_cfg["evaluation"]["default_box_strategy"]
    crop_ratio = eval_cfg["evaluation"]["center_crop_ratio"]

    pipelines = []
    if "pipeline1" in args.pipelines:
        pipelines.append(
            ObstacleDistancePipeline(
                name="Pipeline 1 (YOLOv10n + DA-V2 Metric)",
                detector=YoloDetector(
                    m_cfg["pipeline1"]["detector_weights"],
                    m_cfg["pipeline1"]["fallback_pretrained"],
                    device=args.device,
                ),
                depth_estimator=DepthAnythingV2MetricOutdoor(
                    m_cfg["pipeline1"]["depth_checkpoint"], device=args.device
                ),
                box_strategy=box_strategy,
                center_crop_ratio=crop_ratio,
            )
        )
    if "pipeline2" in args.pipelines:
        pipelines.append(
            ObstacleDistancePipeline(
                name="Pipeline 2 (YOLOv8n + MiDaS Aligned)",
                detector=YoloDetector(
                    m_cfg["pipeline2"]["detector_weights"],
                    m_cfg["pipeline2"]["fallback_pretrained"],
                    device=args.device,
                ),
                depth_estimator=MidasSmallAlignedEstimator(
                    m_cfg["pipeline2"]["depth_checkpoint"], device=args.device
                ),
                box_strategy=box_strategy,
                center_crop_ratio=crop_ratio,
            )
        )
    if "pipeline3" in args.pipelines:
        pipelines.append(
            ObstacleDistancePipeline(
                name="Pipeline 3 (HOG+SVM + Pinhole)",
                detector=HogSvmPedestrianDetector(
                    m_cfg["pipeline3"]["detector_weights"],
                    upscale=m_cfg["pipeline3"].get("hog_upscale", 2.0),
                    require_weights=True,
                ),
                pinhole_estimator=PinholeDistanceEstimator(
                    m_cfg["pipeline3"]["assumed_pedestrian_height_m"]
                ),
                conf_thresh=0.10,
            )
        )

    for img_id, tag in curated:
        img_path = img_dir / f"{img_id}.png"
        if not img_path.exists():
            img_path = img_dir / f"{img_id}.jpg"
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        calib = KittiCalibration(cal_dir / f"{img_id}.txt")
        gts = parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=split_cfg.get("class_mapping"))
        depth_npy = depth_dir / f"{img_id}.npy"
        gt_sparse = np.load(depth_npy) if depth_npy.exists() else np.zeros(img.shape[:2], dtype=np.float32)

        panels = []
        show_gt = tag == "challenging_occluded"
        for pipe in pipelines:
            out = pipe.run_frame(img, focal_length_px=calib.focal_length_y, gt_sparse_depth=gt_sparse)
            panels.append(draw_obstacles_on_image(img, out, title=pipe.name, gt_objects=gts if show_gt else None))
            if out.dense_depth_map is not None:
                panels.append(
                    colorize_depth_map(
                        out.dense_depth_map,
                        title=f"{pipe.name} - Metric Depth Map (Near=Warm, Far=Dark)",
                    )
                )

        out_file = out_dir / f"{tag}_{img_id}.png"
        cv2.imwrite(str(out_file), np.vstack(panels))
        print(f"  -> Saved {out_file.name}")

    print(f"[SUCCESS] Saved {len(curated)} curated qualitative figures to {out_dir}")


if __name__ == "__main__":
    main()
