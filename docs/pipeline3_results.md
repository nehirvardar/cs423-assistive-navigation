# Pipeline 3 (HOG+SVM + Pinhole) Results

Owner: Emirhan. Date: 14 December 2026.

## Settings

- HOG window 64x128, LinearSVC with C = 0.01, seed 42
- 4 rounds of hard negative mining on 200 training images
- Image is enlarged 2x before detection (`hog_upscale: 2.0`)
- Person height for the pinhole model: 1.70 m

I did not compare other values of C or the upscale on the full val split.

## Results (Pedestrian only)

| Split | Frames | Labelled pedestrians | Matched (IoU >= 0.5) | AP@0.5 | AbsRel | RMSE |
|---|---|---|---|---|---|---|
| val | 803 | 663 | 227 | 0.069 | 0.105 | 2.62 m |
| **test** | 1431 | 535 | 361 | **0.231** | **0.131** | **2.74 m** |

- Other test values: AP@0.5:0.95 = 0.094, delta < 1.25 = 0.856 (361 matched pedestrians).
- Real distance: LiDAR on test, KITTI 3D labels on val (LiDAR was not downloaded yet).
- Distance errors use only the matched pedestrians.
- The first version of the HOG code had AP 0.010 on test. Please do not use that number anymore.
- Test is easier than val for HOG. Median pedestrian height is 89 px in test and 55 px in val, and 67% of them are not occluded in test (45% in val).
- The detector keeps every window with a positive SVM score, so it also has many false alarms.

## Speed

About 1.6 s per frame on a Colab CPU. The speed test on the T4 must be run again with the new model, because the old value (2.97 FPS) is from the old code.
