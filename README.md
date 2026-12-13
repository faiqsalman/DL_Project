# Does weather-balanced training make object detection more robust?

A controlled study on BDD100K with YOLO11.

**Team 10, Deep Learning final project:** Muhammad Faiq Salman, Sanjay Bharvad, Mansi Deshmukh, Kshitija Shinde

---

## Summary

Driving datasets are dominated by clear scenes, so a single average mAP can hide failures in rain, fog and darkness. We tested whether balancing the training data across weather conditions fixes that.

**It did not, in our setup.** Weather-balanced oversampling lowered held-out mAP@[0.50:0.95] from **0.218 to 0.207** (two-seed mean, about -5% relative). None of the five condition groups improved, and night dropped the most. Switching from YOLO11n to YOLO11s helped far more (+0.039) than any change to the sampling.

This is a negative result, reported with confidence intervals and stated limitations.

![Held-out mAP by condition](results/map_by_condition.png)

## Research question and hypotheses

> How does balancing clear, rainy, foggy and night images in training change detection performance across conditions in BDD100K?

| | Hypothesis | Outcome |
|---|---|---|
| **H1** | Ordinary training is worse on adverse-weather and night images than on clear daytime images. | **Partly supported.** Night is lowest (0.203 vs 0.218 clear, intervals overlap); rainy is not worse than clear. |
| **H2** | Balanced sampling improves the rare adverse conditions, with little change or a small drop on clear. | **Not supported.** Rainy and foggy gained nothing; the other groups lost a little. |

## Data

Source: [BDD100K](https://www.bdd100k.com/) detection labels, 10 classes: pedestrian, rider, car, truck, bus, train, motorcycle, bicycle, traffic light, traffic sign.

Each image gets exactly one condition group. Night wins first; otherwise the weather label decides clear, rainy or foggy; everything else (overcast, snowy, partly cloudy, undefined) is "other".

| Condition | Train | Val | Held-out test |
|---|---:|---:|---:|
| Clear | 1,482 | 212 | 2,072 |
| Rainy | 279 | 40 | 452 |
| Foggy | 55 | 8 | 6 |
| Night | 2,743 | 392 | 3,929 |
| Other | 2,440 | 349 | 3,541 |
| **Total** | **6,999** | **1,001** | **10,000** |

- The training pool is 8,000 images from the official train set (all foggy images kept), split by condition into train and val.
- The held-out test set is the official 10,000-image validation split.
- Foggy has only 6 held-out images, so every foggy number is exploratory.

## Experiments

One detector, five training configurations. Only the training list changes between runs.

| Run | Model | Training distribution | Role |
|---|---|---|---|
| R0 | YOLO11s | Natural, 2 epochs | Pilot, timing only |
| R1 | YOLO11n | Natural (ordinary) | Reference: smaller model |
| R2 | YOLO11s | Natural (ordinary) | Strong baseline |
| R3 | YOLO11s | Weather-balanced: oversample rare groups | Proposed method |
| R4 | YOLO11s | Undersample common groups | Ablation 1: how to balance |
| R5 | YOLO11s | R3 + synthetic rain/fog on 30% of clear, night and other entries | Ablation 2: add augmentation |

R2 and R3 were each trained with seeds 0 and 1. That pair is the main comparison.

**Held constant for every run**

- COCO-pretrained start, 640 px, batch 16
- AdamW, learning rate 0.0007, 24 epochs, no early stopping
- 6,999 list entries per epoch, so every run makes the same number of optimizer updates
- Same val split, same held-out set, same evaluator
- Tesla T4 on Colab

**Share of training entries per epoch**

| | Clear | Rainy | Foggy | Night | Other |
|---|---:|---:|---:|---:|---:|
| Ordinary (R2) | 21.2% | 4.0% | 0.8% | 39.2% | 34.9% |
| Weather-balanced (R3) | 23.0% | 23.0% | 7.9% | 23.0% | 23.0% |

Foggy is capped at 10 repeats per image (550 entries), so it does not reach an equal share. Undersampling (R4) keeps only 1,171 unique images.

## Results

Held-out test, 10,000 images, mAP@[0.50:0.95] over all 10 classes.

| Run | All | Clear | Rainy | Foggy (n=6) | Night | Other |
|---|---:|---:|---:|---:|---:|---:|
| R1 YOLO11n ordinary | 0.179 | 0.175 | 0.217 | 0.229 | 0.171 | 0.186 |
| R2 ordinary, seed 0 | 0.218 | 0.219 | 0.249 | 0.238 | 0.204 | 0.228 |
| R2 ordinary, seed 1 | 0.217 | 0.217 | 0.260 | 0.268 | 0.202 | 0.227 |
| R3 weather-balanced, seed 0 | 0.206 | 0.211 | 0.245 | 0.218 | 0.184 | 0.216 |
| R3 weather-balanced, seed 1 | 0.208 | 0.211 | 0.244 | 0.238 | 0.188 | 0.219 |
| R4 undersample | 0.159 | 0.162 | 0.181 | 0.192 | 0.133 | 0.173 |
| R5 balanced + aug | 0.202 | 0.209 | 0.232 | 0.221 | 0.177 | 0.212 |

**Balanced minus ordinary (R3 - R2), seed 0, paired bootstrap**

| Group | Change | 95% CI | Interval excludes 0 |
|---|---:|---|:---:|
| All | -0.012 | [-0.015, -0.009] | yes |
| Clear | -0.008 | [-0.013, -0.002] | yes |
| Rainy | -0.004 | [-0.022, +0.012] | no |
| Foggy (n=6) | -0.020 | [-0.048, +0.017] | no |
| Night | -0.020 | [-0.027, -0.013] | yes |
| Other | -0.012 | [-0.016, -0.008] | yes |

Seed 1 shows the same direction in every group.

**Other comparisons (seed 0)**

| Comparison | Change | 95% CI | Reading |
|---|---:|---|---|
| Oversample vs undersample (R3 - R4) | +0.047 | [+0.044, +0.050] | Undersampling overfits its 1,171 images |
| Synthetic rain/fog (R5 - R3) | -0.004 | [-0.007, -0.002] | Our simple augmentation did not help |
| Capacity (R2 - R1) | +0.039 | [+0.036, +0.042] | A larger model helps far more than rebalancing |

**Error analysis.** The weakest classes are motorcycle, rider, bicycle and traffic light. Recall on small objects is lower for the balanced model in every condition (for example 0.39 vs 0.49 at night), though part of that gap comes from the different confidence thresholds chosen on val (0.20 for ordinary, 0.30 for balanced). Large objects are within 0.03. Class `train` has only 15 held-out instances and scores AP 0 for both models.

## Repository layout

```
DL_Project-main/
├── Scripts/                 Python package (imported as `wd` in the notebooks)
│   ├── config.py            classes, condition groups, IoU thresholds, group rule
│   ├── prep.py              BDD100K -> study dataset (splits, resize, YOLO labels, zip)
│   ├── getdata.py           download helpers for Colab
│   ├── sampling.py          natural / oversample / undersample training lists
│   ├── weather_aug.py       synthetic fog and rain (Ablation 2)
│   ├── train.py             RunConfig and resumable training
│   └── evaluate.py          COCO-style per-condition mAP, bootstrap CIs, PR, recall by size
├── Notebooks/
│   ├── 01_train .ipynb      pilot run and the main training queue
│   └── 02_evaluate.ipynb    sanity check, thresholds, test results, CIs, figures
├── Runs_Output/             one folder per run: config.json, results.csv, results.png, DONE.json
└── results/
    ├── group_table.csv      mAP50-95 and mAP50 per run and condition
    ├── bootstrap_ci.csv     95% bootstrap intervals per run and condition
    └── map_by_condition.png main figure
```

Trained weights (`best.pt`) and the prepared dataset are not in the repository because of their size. They are stored in Google Drive under `weather_det/`.

## How to reproduce

**Requirements:** Python 3.10+, `ultralytics`, `torch`, `numpy`, `pandas`, `pillow`, `matplotlib`, `tqdm`. The reported runs used Ultralytics 8.4.221 (R0, R2-R5 seed 0) and 8.4.235 (R1 and the seed-1 runs).

The notebooks import the code as a package named `wd`. Before running them, copy or rename the `Scripts/` folder to `wd/` (or zip it as `wd.zip`).

**1. Prepare the data** (on the machine that holds the raw BDD100K downloads)

```bash
python -m wd.prep --images_zip bdd100k_images_100k.zip --labels_zip det_20_labels.zip --out bdd_prepared
```

This assigns condition groups, draws the 8,000-image pool (seed 0, 12.5% held out for val), resizes images to 640 px wide, writes YOLO labels and metadata, and produces `weather_det_data.zip`.

**2. Upload to Google Drive**

Put `weather_det_data.zip` and `wd.zip` in `MyDrive/weather_det/`.

**3. Train** with `Notebooks/01_train .ipynb` on a Colab GPU

The notebook times a 2-epoch pilot, fixes the epoch budget, then runs all seven configurations. Runs are resumable: a finished run is skipped, and an interrupted one continues from `last.pt`. A single run looks like this:

```python
from wd.train import RunConfig, run
run(RunConfig("R3_s_over", mode="over", seed=0, epochs=24, cache="disk"),
    data_root="/content/data", runs_dir="/content/drive/MyDrive/weather_det/runs")
```

**4. Evaluate** with `Notebooks/02_evaluate.ipynb`

It checks our evaluator against Ultralytics on val, picks each run's confidence threshold on val, freezes the protocol, then scores the held-out set once and writes the tables and figure in `results/`.

## Evaluation protocol

- Checkpoint and confidence threshold are chosen on the fixed 1,001-image val set, never on the held-out set.
- The held-out set was scored once, after the protocol was frozen.
- The metric is mAP@[0.50:0.95] over all 10 classes, computed by our own COCO-style evaluator.
- Confidence intervals come from 200 bootstrap resamples of images within each group. All models see the same resamples, so differences between models are paired.
- Val and held-out numbers are not interchangeable: they use different image sets, and our evaluator reads about 0.015 lower than Ultralytics on val (0.247 vs 0.262 for R2).

## Limitations

- **Foggy is exploratory.** There are 6 held-out and 55 training images, and the intervals are very wide. We draw no conclusion about fog.
- **Limited data and compute.** The pool is 8,000 images, training is 24 epochs, and there are only 2 seeds.
- **Leakage not verified.** We did not independently check for frames from the same video across splits; we rely on BDD100K's one-frame-per-video sampling.
- **Mixed groups.** "Night" is a time-of-day group and can contain rain or other weather.
- **Simple augmentation.** The synthetic fog and rain are basic haze and streaks.
- **Scope.** The findings hold for this dataset, YOLO11s, two seeds and our budget. They compare these runs reliably; they are not a general rule.

## Compute

About 5.4 GPU-hours of training on a Tesla T4 for 8 runs. A YOLO11s run takes 47-51 minutes and YOLO11n takes 26 minutes. Inference on the T4 is about 2.6 ms of model time per image.

## Future work

More seeds and a larger training pool, loss re-weighting instead of repeating images, real fog data, and an explicit leakage check.

## Acknowledgements

- [BDD100K](https://www.bdd100k.com/) dataset (Yu et al., CVPR 2020), used under its own license terms.
- [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) and its COCO-pretrained weights.

Our own contributions are the condition grouping, the sampling lists, the synthetic fog and rain, and the per-condition evaluator with bootstrap intervals.
