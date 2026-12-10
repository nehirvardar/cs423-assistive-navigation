"""Classical Baseline Detector: Dalal & Triggs (2005) HOG + Linear SVM for Pedestrians.

Supports:
1. Custom training on KITTI Pedestrian crops + background negative crops with Hard Negative Mining.
2. Saving/loading trained SVM weights via joblib.
3. Fallback to OpenCV's pre-calibrated Dalal & Triggs DefaultPeopleDetector when custom weights
   have not yet been trained, ensuring the pipeline can always be tested immediately.
"""

from pathlib import Path
import time
from typing import List, Optional, Tuple
import cv2
import joblib
import numpy as np
from sklearn.svm import LinearSVC
from tqdm import tqdm

from src.detectors.base_detector import BaseDetector, CLASS_TO_ID, Detection


def boxes_touch_any(boxes: np.ndarray, person_boxes: np.ndarray) -> np.ndarray:
    """For each [x1, y1, x2, y2] box, True if it has a positive-area overlap with any person box."""
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    person_boxes = np.asarray(person_boxes, dtype=np.float64).reshape(-1, 4)
    if len(boxes) == 0 or len(person_boxes) == 0:
        return np.zeros(len(boxes), dtype=bool)
    inter_w = np.minimum(boxes[:, None, 2], person_boxes[None, :, 2]) - np.maximum(
        boxes[:, None, 0], person_boxes[None, :, 0]
    )
    inter_h = np.minimum(boxes[:, None, 3], person_boxes[None, :, 3]) - np.maximum(
        boxes[:, None, 1], person_boxes[None, :, 1]
    )
    return np.any((inter_w > 0) & (inter_h > 0), axis=1)


# Like in Dalal & Triggs, the person fills only the middle 75% of the window height.
# The rest is a small border of background above and below the person.
PERSON_HEIGHT_FRAC = 0.75


def person_box_to_window(bbox) -> np.ndarray:
    """Turns a tight person box into a 1:2 HOG window around it (with the context border).

    We don't stretch the person to 64x128 anymore. A thin pedestrian keeps its shape,
    and the window gets wider instead.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    win_h = (y2 - y1) / PERSON_HEIGHT_FRAC
    win_w = win_h / 2.0
    return np.array([cx - win_w / 2, cy - win_h / 2, cx + win_w / 2, cy + win_h / 2])


def crop_with_border(img: np.ndarray, box) -> Optional[np.ndarray]:
    """Crops [x1, y1, x2, y2] from the image. Parts outside the image are filled by repeating the edge."""
    H, W = img.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    if x2 <= x1 or y2 <= y1:
        return None
    crop = img[max(0, y1) : min(H, y2), max(0, x1) : min(W, x2)]
    if crop.size == 0:
        return None
    pad_t, pad_b = max(0, -y1), max(0, y2 - H)
    pad_l, pad_r = max(0, -x1), max(0, x2 - W)
    if pad_t or pad_b or pad_l or pad_r:
        crop = cv2.copyMakeBorder(crop, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
    return crop


def non_max_suppression_fast(
    boxes: np.ndarray,
    scores: np.ndarray,
    iou_threshold: float = 0.4,
) -> List[int]:
    """Applies Non-Maximum Suppression (NMS) on [x1, y1, x2, y2] boxes."""
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]
    return keep


class HogSvmPedestrianDetector(BaseDetector):
    """Dalal & Triggs HOG + Linear SVM Pedestrian Detector (64x128 canonical window)."""

    WIN_SIZE: Tuple[int, int] = (64, 128)
    BLOCK_SIZE: Tuple[int, int] = (16, 16)
    BLOCK_STRIDE: Tuple[int, int] = (8, 8)
    CELL_SIZE: Tuple[int, int] = (8, 8)
    NBINS: int = 9

    def __init__(
        self,
        weights_path: Optional[str | Path] = None,
        upscale: float = 2.0,
        require_weights: bool = False,
    ):
        # The HOG window is 64x128, so detectMultiScale can not find people shorter
        # than 128 px. Most KITTI pedestrians are smaller than this, so we enlarge
        # the image before detection and scale the boxes back after.
        self.upscale = float(upscale) if upscale and upscale > 0 else 1.0
        self.hog = cv2.HOGDescriptor(
            self.WIN_SIZE,
            self.BLOCK_SIZE,
            self.BLOCK_STRIDE,
            self.CELL_SIZE,
            self.NBINS,
        )
        self.weights_path = Path(weights_path) if weights_path else None
        # Typical width/height of a KITTI pedestrian, learned in training. We use it to
        # turn a detection window back into a tight person box (None = keep the window).
        self.person_aspect: Optional[float] = None

        if self.weights_path and self.weights_path.exists():
            saved = joblib.load(self.weights_path)
            support_vec = saved["svm_detector"].astype(np.float32)
            self.hog.setSVMDetector(support_vec)
            self.person_aspect = saved.get("person_aspect")
            self.is_custom_trained = True
            print(f"[INFO] Loaded our trained HOG+SVM weights from {self.weights_path}")
        elif require_weights:
            # In evaluation we must not fall back to the OpenCV detector without
            # noticing, otherwise the table shows OpenCV's results and not ours.
            raise FileNotFoundError(
                f"HOG+SVM weights not found: {self.weights_path}. "
                "Train first with `python scripts/02_train_hog.py`."
            )
        else:
            # OpenCV built-in Dalal & Triggs 64x128 pedestrian detector vector
            self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
            self.is_custom_trained = False

    def extract_feature(self, patch_bgr: np.ndarray) -> np.ndarray:
        """Resizes image patch to 64x128 and computes 3,780-D HOG feature vector."""
        resized = cv2.resize(patch_bgr, self.WIN_SIZE, interpolation=cv2.INTER_LINEAR)
        feat = self.hog.compute(resized)
        return np.asarray(feat, dtype=np.float32).reshape(-1)

    def _detect_raw(
        self,
        image_bgr: np.ndarray,
        hit_threshold: float = 0.0,
        padding: Tuple[int, int] = (16, 16),
        scale: float = 1.05,
        group_threshold: int = 0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Runs detectMultiScale on the upscaled image and returns boxes in original image pixels.

        group_threshold=0 turns off OpenCV's own grouping. That grouping averages nearby
        windows (also wrong ones) and needs 3+ hits, so the boxes moved away from the
        pedestrian. On 40 val frames it found 7/81 pedestrians at IoU 0.5, without it
        (and with our score-based NMS) 45/81. So we use raw windows + NMS.
        """
        if self.upscale != 1.0:
            big = cv2.resize(
                image_bgr, None, fx=self.upscale, fy=self.upscale, interpolation=cv2.INTER_LINEAR
            )
        else:
            big = image_bgr

        rects, weights = self.hog.detectMultiScale(
            big,
            hitThreshold=hit_threshold,
            winStride=(8, 8),
            padding=padding,
            scale=scale,
            groupThreshold=group_threshold,
        )
        if len(rects) == 0:
            return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)

        # Go back to the original image size, so boxes match the KITTI labels
        rects = np.asarray(rects, dtype=np.float64) / self.upscale
        weights = np.asarray(weights, dtype=np.float64).reshape(-1)
        return rects, weights

    def predict(self, image_bgr: np.ndarray, conf_thresh: float = 0.0) -> List[Detection]:
        """Detects pedestrians using multi-scale sliding window HOG + SVM + NMS."""
        rects, weights = self._detect_raw(image_bgr, hit_threshold=0.0, padding=(16, 16), scale=1.05)
        if len(rects) == 0:
            return []

        boxes = []
        scores = []
        for (x, y, w, h), weight in zip(rects, weights):
            score = float(weight)
            # Convert SVM margin to [0, 1] pseudo-probability via sigmoid for mAP sorting
            prob = float(1.0 / (1.0 + np.exp(-score)))
            if prob < conf_thresh:
                continue
            if self.person_aspect:
                # Our model was trained with a border around the person, so the window
                # is bigger than the person. Cut it back to the person part so the box
                # can match the tight KITTI label (IoU >= 0.5).
                ph = h * PERSON_HEIGHT_FRAC
                pw = ph * self.person_aspect
                cx, cy = x + w / 2.0, y + h / 2.0
                boxes.append([cx - pw / 2, cy - ph / 2, cx + pw / 2, cy + ph / 2])
            else:
                boxes.append([float(x), float(y), float(x + w), float(y + h)])
            scores.append(prob)

        if not boxes:
            return []

        boxes_np = np.array(boxes, dtype=np.float64)
        scores_np = np.array(scores, dtype=np.float64)
        keep_indices = non_max_suppression_fast(boxes_np, scores_np, iou_threshold=0.4)

        detections: List[Detection] = []
        for idx in keep_indices:
            detections.append(
                Detection(
                    bbox=boxes_np[idx],
                    score=float(scores_np[idx]),
                    class_id=CLASS_TO_ID["Pedestrian"],
                    class_name="Pedestrian",
                )
            )
        return detections

    def train_on_kitti(
        self,
        pos_patches: List[np.ndarray],
        neg_patches: List[np.ndarray],
        hard_neg_images: Optional[List[np.ndarray]] = None,
        c_param: float = 0.01,
        seed: int = 42,
        save_path: Optional[str | Path] = None,
        hard_neg_person_boxes: Optional[List[np.ndarray]] = None,
        person_aspect: Optional[float] = None,
        mining_rounds: int = 3,
        max_negs_per_image: int = 30,
        easy_neg_margin: float = -1.0,
    ) -> LinearSVC:
        """Trains Linear SVM on HOG features with several rounds of Hard Negative Mining.

        `hard_neg_person_boxes[i]` holds the labelled person boxes (Pedestrian,
        Person_sitting, Cyclist) of `hard_neg_images[i]`. A detection that touches
        one of them may contain a real person, so it is not used as a hard negative.
        `pos_patches` should already be window crops (see `person_box_to_window`).
        """
        self.person_aspect = person_aspect

        def fit_and_save(stage: str) -> np.ndarray:
            """Trains the SVM, puts it into the HOG detector and saves it.

            We save after every round: the full training takes ~1 hour on Colab CPU and
            the session was once stopped in the last round. Now we keep the last
            finished round instead of losing everything.
            """
            t0 = time.time()
            print(f"[INFO] Training LinearSVC ({stage}) on {len(X)} samples, this can take a few minutes...", flush=True)
            svm.fit(X, y)
            vec = np.append(svm.coef_.flatten(), svm.intercept_[0]).astype(np.float32)
            self.hog.setSVMDetector(vec)
            self.is_custom_trained = True
            if save_path:
                out_file = Path(save_path)
                out_file.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "svm_detector": vec,
                        "C": c_param,
                        "seed": seed,
                        "upscale": self.upscale,
                        "person_aspect": person_aspect,
                        "mining_rounds_done": stage,
                    },
                    out_file,
                )
                print(f"[INFO] Saved model after {stage} to {out_file} ({time.time() - t0:.0f}s)", flush=True)
            return vec

        n_pos, n_neg = len(pos_patches), len(neg_patches)
        X = np.empty((n_pos + n_neg, self.hog.getDescriptorSize()), dtype=np.float32)
        for k, p in enumerate(pos_patches):
            X[k] = self.extract_feature(p)
        for k, n in enumerate(neg_patches):
            X[n_pos + k] = self.extract_feature(n)
        y = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
        # The image crops are not needed anymore after we have the features. They take
        # around 1 GB, and Colab ran out of RAM in the last round, so we free them here
        # (this also empties the lists of the caller).
        pos_patches.clear()
        neg_patches.clear()

        svm = LinearSVC(C=c_param, class_weight="balanced", random_state=seed, max_iter=5000)
        primal_vector = fit_and_save("initial training")

        # Hard Negative Mining. With only easy random negatives (road, sky) the first
        # model fires almost everywhere, so we run the detector on training images,
        # take its wrong detections as new negatives and train again. One round was
        # not enough (~78 detections per frame), so we repeat it a few times.
        for rnd in range(mining_rounds if hard_neg_images else 0):
            hard_negs: List[np.ndarray] = []
            skipped_people = 0
            for i, img in enumerate(tqdm(hard_neg_images, desc=f"Mining round {rnd + 1}/{mining_rounds}")):
                rects, weights = self._detect_raw(img, hit_threshold=0.0, padding=(8, 8), scale=1.08)
                if len(rects) == 0:
                    continue

                # Before, every detection here was taken as a negative, but these
                # images also have real pedestrians in them. Then the SVM learns that
                # real people are "not a person", which makes the detector worse.
                # So we drop the detections that overlap a labelled person.
                det_boxes = np.column_stack(
                    [rects[:, 0], rects[:, 1], rects[:, 0] + rects[:, 2], rects[:, 1] + rects[:, 3]]
                )
                # We don't use IoU here: a big window around a small pedestrian has a
                # very low IoU (e.g. 20x30 inside 64x128 is only ~0.07), but it still
                # has a person in it. So any window that touches a person is skipped.
                people = None
                if hard_neg_person_boxes is not None and i < len(hard_neg_person_boxes):
                    people = hard_neg_person_boxes[i]
                if people is not None and len(people) > 0:
                    is_false_pos = ~boxes_touch_any(det_boxes, np.asarray(people, dtype=np.float64))
                    skipped_people += int((~is_false_pos).sum())
                    det_boxes, weights = det_boxes[is_false_pos], weights[is_false_pos]

                # Without grouping there are hundreds of windows, many almost the same.
                # NMS keeps different ones, then we take the most confident wrong
                # detections, they are the "hardest" ones. The detection is a full
                # window, the same kind of crop as the positives.
                if len(det_boxes) == 0:
                    continue
                keep = non_max_suppression_fast(det_boxes, weights, iou_threshold=0.4)
                det_boxes, weights = det_boxes[keep], weights[keep]
                for k in np.argsort(-weights)[:max_negs_per_image]:
                    crop = crop_with_border(img, det_boxes[k])
                    if crop is not None:
                        hard_negs.append(self.extract_feature(crop))

            print(
                f"[INFO] Hard negative mining round {rnd + 1}/{mining_rounds}: "
                f"{len(hard_negs)} hard negatives, {skipped_people} detections skipped "
                f"because they touch a labelled person.",
                flush=True,
            )
            if len(hard_negs) == 0:
                break

            # Keep the training set small: negatives that the current model already
            # rejects with a big margin (score < easy_neg_margin) don't help anymore,
            # so we drop them (like the "data mining" cache in Felzenszwalb et al.).
            # Without this, the set grew every round and Colab ran out of RAM.
            neg_idx = np.where(y == 0)[0]
            easy = svm.decision_function(X[neg_idx]) < easy_neg_margin
            keep = np.ones(len(y), dtype=bool)
            keep[neg_idx[easy]] = False
            X = np.concatenate([X[keep], np.array(hard_negs, dtype=np.float32)], axis=0)
            y = np.concatenate([y[keep], np.zeros(len(hard_negs), dtype=np.int32)], axis=0)
            del hard_negs
            print(f"[INFO] Dropped {int(easy.sum())} easy negatives, training set is now {len(y)} samples.", flush=True)
            primal_vector = fit_and_save(f"mining round {rnd + 1}/{mining_rounds}")

        if save_path:
            print(f"[SUCCESS] Saved trained HOG+SVM Pedestrian detector to {save_path}")

        return svm
