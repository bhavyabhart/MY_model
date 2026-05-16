# Tube Lid Angle Detector — 5-Fold Ensemble

Detects tube lids and predicts their orientation angle using a
**5-fold ensemble of YOLOv8-pose models**.

---

## How It Works

```
Image → 5 Fold Models → DBSCAN Clustering → Weighted Average → Angle Output
```

1. All 5 trained models run on the image independently
2. Detections from different models are clustered by position (DBSCAN)
3. Each cluster is averaged (weighted by confidence) → one final prediction
4. `min_votes` filters out detections not agreed on by enough models

---

## Setup (run once)

```bash
git clone https://github.com/bhavyabhart/MY_model
cd MY_model
pip install -r requirements.txt
```

---

## Run

```bash
# Basic — any model must detect it, saves result image automatically
python predict.py --image your_image.png

# Stricter — at least 2 models must agree (recommended)
python predict.py --image your_image.png --min_votes 2

# Most strict — majority vote (3+ models must agree)
python predict.py --image your_image.png --min_votes 3

# Save result to a specific path
python predict.py --image your_image.png --save result.png

# Adjust confidence threshold
python predict.py --image your_image.png --conf 0.3 --min_votes 2
```

> **Weights download automatically** on first run (~50MB zip).
> After that they are cached in the `weights/` folder.
> If Automatic Download fails, Download the zip manually from the Releases page, then:
> Unzip tube_lid_weights.zip
> Place all .pt files into a folder named weights/ in the project root

---

## Example Output

```
=======================================================
  Image      : test_tube.png
  Detections : 3  (min_votes≥2)
=======================================================
  Tube 1:
    Angle      : 143.2°
    Confidence : 0.921
    Votes      : 5/5 models agreed
    Center     : (312, 408)
  Tube 2:
    Angle      : 87.5°
    Confidence : 0.874
    Votes      : 4/5 models agreed
    Center     : (510, 220)
  Tube 3:
    Angle      : 271.0°
    Confidence : 0.803
    Votes      : 3/5 models agreed
    Center     : (128, 315)
=======================================================

Annotated image saved → test_tube_result.png
```

---

## Arguments

| Argument | Default | Description |
|---|---|---|
| `--image` | required | Path to input image |
| `--conf` | `0.25` | Detection confidence threshold |
| `--min_votes` | `2` | Min number of models that must agree |
| `--save` | auto | Path to save annotated output image |
| `--weights_dir` | `weights/` | Folder containing fold weight files |

---

## Cross-Validation Results

| Fold | Precision | Recall | F1 | MAE Angle |
|------|-----------|--------|----|-----------|
| 1    | 1.000     | 1.000  | 1.000 | 2.5° |
| 2    | 1.000     | 1.000  | 1.000 | 5.1° |
| 3    | 1.000     | 1.000  | 1.000 | 5.2° |
| 4    | 1.000     | 1.000  | 1.000 | 4.8° |
| 5    | 1.000     | 1.000  | 1.000 | 5.2° |
| **Mean** | **1.000±0.000** | **1.000±0.000** | **1.000±0.000** | **4.6±1.1°** |
