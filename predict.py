# predict.py  —  Tube Lid Angle Detector  (5-Fold Ensemble)
# Mirrors exactly:
#   Cell 1 : load fold models
#   Cell 2 : ensemble_predict  (DBSCAN clustering + weighted average)
#   Cell 3 : visualize_ensemble (GT green arrows + pred red arrows + vote label)
#
# Usage:
#   python predict.py --image test.png
#   python predict.py --image test.png --min_votes 3 --conf 0.3 --save out.png
#   python predict.py --image test.png --min_votes 1  # most permissive

import argparse
import urllib.request
import zipfile
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from ultralytics import YOLO
from sklearn.cluster import DBSCAN

# ─────────────────────────────────────────────────────────────────────────────
# CONFIG  —  replace with your actual GitHub release URL after uploading
# ─────────────────────────────────────────────────────────────────────────────
WEIGHTS_URL = (
    "https://github.com/YOUR_USERNAME/YOUR_REPO"
    "/releases/download/v1.0/tube_lid_weights.zip"
)
WEIGHTS_DIR = "weights"   # local folder where .pt files are stored


# ─────────────────────────────────────────────────────────────────────────────
# STEP 0  —  download weights if not already present
# ─────────────────────────────────────────────────────────────────────────────
def download_weights():
    first_weight = os.path.join(WEIGHTS_DIR, "fold_1_best.pt")
    if os.path.exists(first_weight):
        print("Weights already downloaded — skipping.")
        return

    print("Downloading 5-fold ensemble weights …")
    os.makedirs(WEIGHTS_DIR, exist_ok=True)
    zip_path = "tube_lid_weights.zip"
    urllib.request.urlretrieve(WEIGHTS_URL, zip_path)
    with zipfile.ZipFile(zip_path, "r") as z:
        z.extractall(WEIGHTS_DIR)
    os.remove(zip_path)
    print("Download complete.\n")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1  —  load all fold models  (mirrors your "Load all fold models" cell)
# ─────────────────────────────────────────────────────────────────────────────
def load_fold_models(weights_dir=WEIGHTS_DIR):
    fold_models = []
    for fold in range(1, 6):
        weight_path = os.path.join(weights_dir, f"fold_{fold}_best.pt")
        if os.path.exists(weight_path):
            fold_models.append(YOLO(weight_path))
            print(f"  Loaded fold {fold} → {weight_path}")
        else:
            print(f"  WARNING: fold {fold} weights not found at {weight_path}")

    print(f"\nEnsemble ready: {len(fold_models)} / 5 models loaded\n")
    return fold_models


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS  —  angle utilities (same logic as your notebook)
# ─────────────────────────────────────────────────────────────────────────────
def keypoints_to_angle(kp0, kp1):
    """Convert two keypoints to an angle in [0, 360)."""
    dx = kp1[0] - kp0[0]
    dy = kp1[1] - kp0[1]
    return float(np.degrees(np.arctan2(dy, dx)) % 360)


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2  —  ensemble_predict  (exact copy of your notebook function)
# ─────────────────────────────────────────────────────────────────────────────
def ensemble_predict(img_path, models, conf=0.25, iou_match=25):
    """
    Run all fold models, cluster detections with DBSCAN,
    return confidence-weighted averaged predictions.
    Returns list of dicts: {cx, cy, angle_deg, kp0, kp1, conf, votes}
    """
    all_dets = []

    for m_idx, model in enumerate(models):
        res = model.predict(img_path, conf=conf, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            continue
        boxes = res.boxes.xywh.cpu().numpy()
        kpts  = res.keypoints.xy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()

        for i, (cx, cy, bw, bh) in enumerate(boxes):
            all_dets.append({
                "cx":    float(cx),
                "cy":    float(cy),
                "bw":    float(bw),
                "bh":    float(bh),
                "kp0":   kpts[i][0],
                "kp1":   kpts[i][1],
                "conf":  float(confs[i]),
                "model": m_idx,
            })

    if not all_dets:
        return []

    # DBSCAN cluster by (cx, cy) — same tube seen by multiple models
    coords = np.array([[d["cx"], d["cy"]] for d in all_dets])
    labels = DBSCAN(eps=iou_match, min_samples=1).fit(coords).labels_

    results = []
    for label in np.unique(labels):
        cluster = [all_dets[i] for i, l in enumerate(labels) if l == label]

        weights  = np.array([d["conf"] for d in cluster])
        weights  = weights / weights.sum()

        cx_avg   = np.average([d["cx"]  for d in cluster], weights=weights)
        cy_avg   = np.average([d["cy"]  for d in cluster], weights=weights)
        kp0_avg  = np.average([d["kp0"] for d in cluster], weights=weights, axis=0)
        kp1_avg  = np.average([d["kp1"] for d in cluster], weights=weights, axis=0)
        conf_avg = float(np.mean([d["conf"] for d in cluster]))
        n_votes  = len(set(d["model"] for d in cluster))

        results.append({
            "cx":        cx_avg,
            "cy":        cy_avg,
            "angle_deg": keypoints_to_angle(kp0_avg, kp1_avg),
            "kp0":       kp0_avg,
            "kp1":       kp1_avg,
            "conf":      conf_avg,
            "votes":     n_votes,
        })

    results.sort(key=lambda x: x["conf"], reverse=True)
    return results


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3  —  visualize_ensemble  (mirrors your notebook cell exactly)
#            Green  = ground-truth arrows  (skipped if no CSV provided)
#            Red    = ensemble predictions
#            Orange = vote-count label
# ─────────────────────────────────────────────────────────────────────────────
def visualize_ensemble(img_path, models, min_votes=2, conf=0.25,
                       gt_rows=None, save_path=None, show=True):
    """
    gt_rows : list of dicts with keys center_x, center_y, angle_deg
              (optional — pass None when no ground truth is available)
    """
    img_bgr = cv2.imread(img_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB).copy()

    # ── Ground truth  (green) ────────────────────────────────────────────
    if gt_rows:
        for r in gt_rows:
            cx, cy = int(r["center_x"]), int(r["center_y"])
            cv2.circle(img, (cx, cy), 12, (60, 220, 60), 2)
            rad = np.deg2rad(r["angle_deg"])
            cv2.arrowedLine(
                img, (cx, cy),
                (int(cx + 30 * np.cos(rad)), int(cy - 30 * np.sin(rad))),
                (60, 220, 60), 2, tipLength=0.4,
            )

    # ── Ensemble predictions  (red) ───────────────────────────────────────
    preds = ensemble_predict(img_path, models, conf=conf)
    preds = [p for p in preds if p["votes"] >= min_votes]

    for p in preds:
        cx, cy = int(p["cx"]), int(p["cy"])
        cv2.circle(img, (cx, cy), 12, (255, 80, 80), 2)
        rad = np.deg2rad(p["angle_deg"])
        cv2.arrowedLine(
            img, (cx, cy),
            (int(cx + 30 * np.cos(rad)), int(cy - 30 * np.sin(rad))),
            (255, 80, 80), 2, tipLength=0.4,
        )
        # vote count label  (orange)
        cv2.putText(
            img, f"{p['votes']}v",
            (cx - 10, cy - 15),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 180, 0), 1,
        )

    # ── Print detections to terminal ─────────────────────────────────────
    fname = os.path.basename(img_path)
    print(f"\n{'='*55}")
    print(f"  Image      : {fname}")
    print(f"  Detections : {len(preds)}  (min_votes≥{min_votes})")
    print(f"{'='*55}")
    for i, p in enumerate(preds):
        print(f"  Tube {i+1}:")
        print(f"    Angle      : {p['angle_deg']:.1f}°")
        print(f"    Confidence : {p['conf']:.3f}")
        print(f"    Votes      : {p['votes']}/5 models agreed")
        print(f"    Center     : ({p['cx']:.0f}, {p['cy']:.0f})")
    print(f"{'='*55}\n")

    # ── Plot ─────────────────────────────────────────────────────────────
    gt_patch   = mpatches.Patch(color=(60/255, 220/255, 60/255), label="Ground Truth")
    pred_patch = mpatches.Patch(color=(255/255, 80/255, 80/255), label=f"Ensemble (min_votes={min_votes})")
    legend_handles = [pred_patch] + ([gt_patch] if gt_rows else [])

    plt.figure(figsize=(10, 8))
    plt.imshow(img)
    plt.title(f"{fname}   🔴 Ensemble" + ("   🟢 GT" if gt_rows else ""),
              fontsize=11)
    plt.legend(handles=legend_handles, loc="upper right", fontsize=9)
    plt.axis("off")
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"Annotated image saved → {save_path}")
    if show:
        plt.show()
    plt.close()

    return preds


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Tube Lid Angle Detector — 5-Fold Ensemble"
    )
    parser.add_argument("--image",      required=True,       help="Path to input image")
    parser.add_argument("--conf",       default=0.25, type=float,
                        help="Detection confidence threshold (default 0.25)")
    parser.add_argument("--min_votes",  default=2,    type=int,
                        help="Min models that must agree: 1=any, 2=default, 3=majority (default 2)")
    parser.add_argument("--save",       default=None,
                        help="Path to save annotated output image (optional)")
    parser.add_argument("--weights_dir", default=WEIGHTS_DIR,
                        help=f"Folder containing fold weights (default: {WEIGHTS_DIR})")
    args = parser.parse_args()

    # Step 0 — download weights
    download_weights()

    # Step 1 — load 5 fold models
    print("Loading 5-fold ensemble models …")
    fold_models = load_fold_models(args.weights_dir)

    if len(fold_models) == 0:
        print("ERROR: No models loaded. Check weights folder or download URL.")
        exit(1)

    # Step 2 + 3 — predict and visualize
    save_path = args.save or args.image.rsplit(".", 1)[0] + "_result.png"
    visualize_ensemble(
        img_path   = args.image,
        models     = fold_models,
        min_votes  = args.min_votes,
        conf       = args.conf,
        gt_rows    = None,   # no ground truth at test time
        save_path  = save_path,
        show       = True,
    )