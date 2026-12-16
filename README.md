# Monocular Obstacle Detection and Distance Estimation for Assistive Navigation

**Course:** CS 423/523 Computer Vision (Fall 2026) — **Track A (Application)**  
**Team Members:** Esma Nehir Vardar (S040236), Ali Raza Mustafa (S026665), Emirhan Tarlabaşı (S033747)  
**GitHub Repository:** https://github.com/nehirvardar/cs423-assistive-navigation

---

## 1. Overview & Architecture

This repository implements and compares **three monocular obstacle detection and distance estimation pipelines** on the **KITTI Object Detection & LiDAR Benchmark** under a single unified, zero-leakage drive-sequence evaluation protocol:

1. **Pipeline 1 (Main):** `YOLOv10-Nano` (fine-tuned at `1280px` across 3 random seeds: `42, 123, 999`) + `Depth Anything V2` (*Metric Outdoor VKITTI2 checkpoint*, zero-shot dense depth in meters).
2. **Pipeline 2 (Secondary):** `YOLOv8-Nano` (fine-tuned at `1280px` across 3 random seeds: `42, 123, 999`) + `MiDaS Small` (*relative inverse depth aligned per-image via least-squares scale-and-shift fitting to ground-truth LiDAR*).
3. **Pipeline 3 (Classical Baseline):** `Dalal & Triggs HOG + Linear SVM` (Pedestrian detector, 4-round hard negative mining, `hog_upscale=2.0`, raw windows + NMS) + `Pinhole Camera Geometry` ($Z = \frac{f_y \cdot H}{h}$, $H = 1.70\text{ m}$).

---

## 2. Environment Setup

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# Linux / Google Colab:
# source .venv/bin/activate

pip install -r requirements.txt
```

---

## 3. Dataset & Pretrained Weights

### KITTI Dataset
Per course submission guidelines, raw KITTI images (~12 GB), Velodyne LiDAR point clouds (~26 GB), and trained model checkpoints are excluded from this ZIP archive.

* **Official KITTI Source:** https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d
* **Automated Downloader (recommended on Google Colab / Linux):**
  ```bash
  python scripts/download_kitti.py
  ```
  *(Pass `--skip-velodyne` if you only want to train the YOLO/HOG detectors before downloading the 26 GB LiDAR archive.)*

### Trained Model Weights
All fine-tuned checkpoints (`yolov10n_kitti_seed{42,123,999}.pt`, `yolov10n_kitti_seed42_size640.pt`, `yolov8n_kitti_seed{42,123,999}.pt`, `hog_svm_pedestrian.joblib`) and full evaluation JSON/PNG artifacts are archived in our shared Google Drive folder (`CS423_Shared_Project`) and can be reproduced deterministically using the commands below.

---

## 4. Reproducing All Main Results

### Step 1: Drive-Sequence Split (70/10/20), LiDAR Projection & YOLO Export
Groups all 7,481 KITTI frames strictly by drive sequence (`5,247 train / 803 val / 1,431 test`, zero drive leakage), projects 3D Velodyne point clouds to 2D sparse metric depth maps (`data/processed/depth_maps/`), and exports YOLO labels:
```bash
python scripts/01_prepare_data.py
```

### Step 2: Train Classical Baseline (HOG + Linear SVM Pedestrian Detector)
Trains the 4-round hard-negative-mining HOG+SVM pedestrian detector (`checkpoints/hog_svm_pedestrian.joblib`):
```bash
python scripts/02_train_hog.py
```

### Step 3: Fine-Tune YOLOv10-Nano and YOLOv8-Nano Across 3 Random Seeds
Trains both detectors under identical hyperparameters (`epochs=60, imgsz=1280, batch=16, cos_lr=True, close_mosaic=15, patience=15`) across seeds `42, 123, 999`:
```bash
python scripts/03_train_yolo.py --model yolov10n --seeds 42 123 999 --epochs 60 --imgsz 1280 --batch 16 --device 0
python scripts/03_train_yolo.py --model yolov8n  --seeds 42 123 999 --epochs 60 --imgsz 1280 --batch 16 --device 0
```
*(Optional baseline for Resolution Ablation at `640px`, Seed 42:)*
```bash
python scripts/03_train_yolo.py --model yolov10n --seeds 42 --epochs 50 --imgsz 640 --batch 32 --tag _imgsz640 --device 0
```

### Step 4: Unified Test Evaluation, Multi-Seed Summary & Ablation Studies
```bash
# 1. Resolution & Schedule Ablation (640px vs. 1280px, Seed 42 on test split)
python scripts/06_ablation_resolution.py --model yolov10n --split test --device cuda

# 2. Full 3-Pipeline Test Evaluation + 3-Seed Mean+/-Std + BBox Filtering Ablation
python scripts/04_evaluate_all.py --split test --pipelines pipeline1 pipeline2 pipeline3 --multi-seed-summary --output-dir results/final_combined --device cuda

# 3. Curated Qualitative & Failure-Case Figures (Pedestrian, Cyclist, Occluded)
python scripts/07_generate_qualitative_samples.py --split test --pipelines pipeline1 pipeline2 pipeline3 --output-dir results/final_combined/qualitative --device cuda
```

### Step 5: Synchronized Single-GPU Latency & FPS Benchmark
```bash
python scripts/05_benchmark_speed.py --warmup 20 --runs 100 --device cuda --output-json results/final_combined/speed_benchmark.json
```

### Step 6: Unit & Integration Tests
```bash
python tests/test_pipelines.py
```

---

## 5. Code Attribution
We reuse official pretrained model libraries from Ultralytics (`ultralytics`), Hugging Face Transformers (`Depth-Anything-V2-Metric-Outdoor-Small-hf`), PyTorch Hub (`intel-isl/MiDaS`), OpenCV (`cv2.HOGDescriptor`), and scikit-learn (`LinearSVC`). All KITTI calibration/LiDAR projection modules, drive-sequence splitting, YOLO label conversion, 4-round hard-negative-mining HOG+SVM training and NMS, per-image least-squares MiDaS alignment, pinhole distance estimation, bounding-box background filtering, unified evaluation metrics, and Colab notebooks were written by our team.
