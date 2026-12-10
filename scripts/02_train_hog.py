"""Step 2: Train Classical Baseline (Dalal & Triggs HOG + Linear SVM Pedestrian Detector).

Extracts positive Pedestrian crops and negative non-pedestrian background patches
from the KITTI training split, trains a Linear SVM with Hard Negative Mining, and
saves the weights to `checkpoints/hog_svm_pedestrian.joblib`.
"""

import argparse
from pathlib import Path
import sys
import cv2
import numpy as np
from tqdm import tqdm
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_prep.kitti_calibration import parse_kitti_label_file
from src.detectors.hog_svm import (
    HogSvmPedestrianDetector,
    boxes_touch_any,
    crop_with_border,
    person_box_to_window,
)

# KITTI classes that contain a person. We use them to keep negatives clean.
PERSON_CLASSES = {"Pedestrian", "Person_sitting", "Cyclist"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HOG + Linear SVM Pedestrian detector on KITTI train split.")
    parser.add_argument("--config", type=str, default="configs/split_config.yaml", help="Path to split_config.yaml")
    parser.add_argument("--output", type=str, default="checkpoints/hog_svm_pedestrian.joblib", help="Output model path")
    parser.add_argument("--c-param", type=float, default=0.01, help="LinearSVC regularization parameter C")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--upscale", type=float, default=2.0,
        help="Image upscale factor used in hard negative mining (same idea as at test time)",
    )
    parser.add_argument(
        "--hard-neg-images", type=int, default=200,
        help="How many training images are used for hard negative mining",
    )
    parser.add_argument("--mining-rounds", type=int, default=3, help="Rounds of hard negative mining")
    parser.add_argument(
        "--max-negs-per-image", type=int, default=30,
        help="Max hard negatives taken from one image in one round",
    )
    parser.add_argument(
        "--min-pos-height", type=int, default=40,
        help="Smallest pedestrian (px) used as a positive. Smaller ones are only blurry blobs "
             "after resizing to 64x128 and the detector can not find them anyway.",
    )
    parser.add_argument(
        "--max-occlusion", type=int, default=1,
        help="Max KITTI occlusion level for positives (0 = visible, 1 = partly, 2 = largely occluded)",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    ds_cfg = cfg["dataset"]
    img_dir = Path(ds_cfg["image_dir"])
    lbl_dir = Path(ds_cfg["label_dir"])
    train_split_file = Path(ds_cfg["splits_dir"]) / "train.txt"

    if not train_split_file.exists():
        print(f"[ERROR] {train_split_file} not found. Run `python scripts/01_prepare_data.py` first.")
        sys.exit(1)

    with open(train_split_file, "r", encoding="utf-8") as f:
        train_ids = [line.strip() for line in f if line.strip()]

    rng = np.random.default_rng(args.seed)
    pos_patches = []
    pos_aspects = []
    neg_patches = []
    hard_neg_images = []
    hard_neg_person_boxes = []
    # Random images for mining (the first N images are all from the same few drives)
    n_mine = min(args.hard_neg_images, len(train_ids))
    mining_ids = set(rng.choice(train_ids, size=n_mine, replace=False).tolist())

    for img_id in tqdm(train_ids, desc="Collecting HOG training patches"):
        img_path = img_dir / f"{img_id}.png"
        if not img_path.exists():
            img_path = img_dir / f"{img_id}.jpg"
        if not img_path.exists():
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        H, W = img.shape[:2]
        objects = parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=cfg.get("class_mapping"))

        # All person-like boxes in this image. The class mapping above removes
        # Person_sitting, so we read the raw labels again. Negatives must not touch these.
        raw_objects = parse_kitti_label_file(lbl_dir / f"{img_id}.txt", class_mapping=None)
        person_boxes = np.array(
            [o.bbox for o in raw_objects if o.cls_name in PERSON_CLASSES], dtype=np.float64
        ).reshape(-1, 4)

        for obj in objects:
            if obj.cls_name != "Pedestrian":
                continue
            box_w = obj.bbox[2] - obj.bbox[0]
            box_h = obj.bbox[3] - obj.bbox[1]
            # Only clear examples: tall enough, not heavily occluded, not cut by the image edge
            if box_h < args.min_pos_height or obj.occlusion > args.max_occlusion or obj.truncation > 0.3:
                continue
            # Crop a 1:2 window with some background border around the person
            # (Dalal & Triggs style), instead of stretching the tight box to 64x128.
            crop = crop_with_border(img, person_box_to_window(obj.bbox))
            if crop is None:
                continue
            pos_patches.append(crop)
            # Horizontal flip augmentation for pedestrians
            pos_patches.append(cv2.flip(crop, 1))
            pos_aspects.append(box_w / box_h)

        # Sample random negative patches from background regions.
        # A random patch can fall on a pedestrian by luck, so we check it and try
        # again if it overlaps a person box.
        n_added, n_tries = 0, 0
        while n_added < 3 and n_tries < 30:
            n_tries += 1
            nw = int(rng.integers(32, 128))
            nh = nw * 2
            if nh >= H or nw >= W:
                break
            nx1 = int(rng.integers(0, W - nw))
            ny1 = int(rng.integers(0, H - nh))
            if boxes_touch_any([nx1, ny1, nx1 + nw, ny1 + nh], person_boxes)[0]:
                continue
            neg_patches.append(img[ny1 : ny1 + nh, nx1 : nx1 + nw])
            n_added += 1

        if img_id in mining_ids:
            hard_neg_images.append(img)
            hard_neg_person_boxes.append(person_boxes)

    if not pos_patches:
        print("[ERROR] No usable pedestrian crops found in the train split.")
        sys.exit(1)

    # Typical pedestrian width/height. The detector uses it to turn a window back into a person box.
    person_aspect = float(np.median(pos_aspects))
    print(
        f"[INFO] Training HOG+LinearSVC on {len(pos_patches)} positive and {len(neg_patches)} negative patches "
        f"(median pedestrian w/h = {person_aspect:.2f}, {len(hard_neg_images)} images for mining)..."
    )
    detector = HogSvmPedestrianDetector(upscale=args.upscale)
    detector.train_on_kitti(
        pos_patches=pos_patches,
        neg_patches=neg_patches,
        hard_neg_images=hard_neg_images,
        hard_neg_person_boxes=hard_neg_person_boxes,
        c_param=args.c_param,
        seed=args.seed,
        save_path=args.output,
        person_aspect=person_aspect,
        mining_rounds=args.mining_rounds,
        max_negs_per_image=args.max_negs_per_image,
    )


if __name__ == "__main__":
    main()
