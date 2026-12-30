r"""extract_sequences.py
Turns the FSL-105 and Transactional FSL videos into ONE set of hand-landmark
sequences, ready for training the movement-sign (word) model.

Run inside your fsl-translator folder.

  1) Quick test (about 20 videos per dataset, a few minutes):
        py extract_sequences.py --limit 20

  2) Full run (can take 2 to 4 hours; keep the laptop plugged in and awake):
        py extract_sequences.py --step 2
     --step 2 analyses every 2nd frame (about twice as fast). Each clip is cut down
     to 30 frames anyway, so little is lost.
     You can also do one dataset at a time:  --only transactional   or   --only fsl105

If it stops, just run it again. Finished videos are cached and skipped.

Output (in data\seq):
    sequences.f32   all sequences as raw 32-bit floats, shape [count, 30, 130]
    meta.json       label names, source, category, and original file of each sequence

Each frame has 130 numbers:
    [ left hand 63 ][ right hand 63 ][ left wrist x,y ][ right wrist x,y ]
Hand numbers are wrist-relative and scaled, the same as collect.html.
A hand that is not visible is all zeros.

Data credit (CC BY 4.0): FSL-105 (Tupal and Cabatuan, De La Salle University,
DOI 10.17632/48y2y99mb9.2) and Transactional Filipino Sign Language Dataset
(Columna and Cardano, Mapua University, DOI 10.17632/jdyrr7cm4z.1).
"""
import argparse
import csv
import json
import os
import random
import sys
import time
import urllib.request
import zipfile

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

T = 30    # frames per sequence
F = 130   # numbers per frame
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/1/hand_landmarker.task")
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".webm"}


def norm_label(text):
    return " ".join(text.replace("_", " ").replace("-", " ").upper().split())


def ensure_model(path):
    if os.path.exists(path):
        return path
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print("Downloading the hand model (about 8 MB) ...")
    urllib.request.urlretrieve(MODEL_URL, path)
    return path


# ---------- one hand -> 63 numbers (same maths as normalize() in collect.html) ----------
def hand_vec(lm):
    pts = np.array([[p.x, p.y, p.z] for p in lm], dtype=np.float32)
    rel = pts - pts[0]
    m = float(np.max(np.linalg.norm(rel, axis=1)))
    if m == 0:
        m = 1.0
    return (rel / m).reshape(-1), float(pts[0, 0]), float(pts[0, 1])


def frame_vec(result):
    v = np.zeros(F, dtype=np.float32)
    used = set()
    for lm, hd in zip(result.hand_landmarks, result.handedness):
        slot = 0 if hd[0].category_name == "Left" else 1
        if slot in used:
            slot = 1 - slot
            if slot in used:
                continue
        used.add(slot)
        vec, wx, wy = hand_vec(lm)
        v[slot * 63:(slot + 1) * 63] = vec
        v[126 + slot * 2] = wx
        v[127 + slot * 2] = wy
    return v, len(used) > 0


def video_features(path, model_path, step=1):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.VIDEO,
        num_hands=2,
    )
    frames, has = [], []
    with vision.HandLandmarker.create_from_options(options) as landmarker:
        i = 0
        while True:
            if i % step != 0:          # skipped frame: decode it but do not analyse it
                if not cap.grab():
                    break
                i += 1
                continue
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect_for_video(image, int(i * 1000.0 / fps))
            v, h = frame_vec(result)
            frames.append(v)
            has.append(h)
            i += 1
    cap.release()
    return np.array(frames, dtype=np.float32), np.array(has, dtype=bool)


def to_sequence(frames, has):
    """Cut to the part where a hand is visible, then pick T evenly spaced frames."""
    idx = np.where(has)[0]
    if len(idx) < 3:
        return None
    seg = frames[idx[0]: idx[-1] + 1]
    pick = np.linspace(0, len(seg) - 1, T).round().astype(int)
    return seg[pick]


# ---------- find the videos of each dataset ----------
def fsl105_items(d):
    clips = os.path.join(d, "clips")
    zp = os.path.join(d, "clips.zip")
    if not os.path.isdir(clips) and os.path.exists(zp):
        print("Unzipping clips.zip (one time only, can take a few minutes) ...")
        with zipfile.ZipFile(zp) as z:
            z.extractall(d)

    index = {}
    for dp, _dn, fns in os.walk(d):
        for f in fns:
            if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                key = tuple(os.path.join(dp, f).replace("\\", "/").lower().split("/")[-2:])
                index[key] = os.path.join(dp, f)

    items, missing = [], 0
    for split in ("train", "test"):
        p = os.path.join(d, split + ".csv")
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                rel = row["vid_path"].replace("\\", "/")
                path = os.path.join(d, *rel.split("/"))
                if not os.path.exists(path):
                    path = index.get(tuple(rel.lower().split("/")[-2:]))
                if not path:
                    missing += 1
                    continue
                items.append({"path": path, "label": norm_label(row["label"]), "source": "fsl105",
                              "split": split, "category": row.get("category", "").strip().upper(),
                              "key": "fsl105__" + rel.replace("/", "_")})
    if missing:
        print("FSL-105: %d videos listed in the csv files were not found." % missing)
    return items


def transactional_items(d):
    base = None
    for dp, _dn, _fn in os.walk(d):
        if os.path.basename(dp) == "recorded_data":
            base = dp
            break
    if not base:
        print("Transactional: folder 'recorded_data' not found.")
        return []
    items = []
    for label in sorted(os.listdir(base)):
        folder = os.path.join(base, label)
        if not os.path.isdir(folder):
            continue
        for f in sorted(os.listdir(folder)):
            if os.path.splitext(f)[1].lower() in VIDEO_EXT:
                items.append({"path": os.path.join(folder, f), "label": norm_label(label),
                              "source": "transactional", "split": "", "category": "",
                              "key": "transactional__%s__%s" % (label, f)})
    return items


def find_dir(root, prefix):
    for name in sorted(os.listdir(root)):
        if name.lower().startswith(prefix.lower()) and os.path.isdir(os.path.join(root, name)):
            return os.path.join(root, name)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join("..", "datasets"), help="folder that holds the datasets")
    ap.add_argument("--out", default=os.path.join("data", "seq"))
    ap.add_argument("--limit", type=int, default=0, help="only this many videos per dataset (for a test)")
    ap.add_argument("--only", choices=["fsl105", "transactional"], help="process just one dataset")
    ap.add_argument("--step", type=int, default=1,
                    help="analyse every Nth frame (2 = about twice as fast, 3 = about three times)")
    args = ap.parse_args()

    model_path = ensure_model(os.path.join("models", "hand_landmarker.task"))
    cache_dir = os.path.join(args.out, "cache")
    os.makedirs(cache_dir, exist_ok=True)

    items = []
    if args.only != "transactional":
        d = find_dir(args.root, "FSL-105")
        items += fsl105_items(d) if d else (print("FSL-105 folder not found in", args.root) or [])
    if args.only != "fsl105":
        d = find_dir(args.root, "Transactional")
        items += transactional_items(d) if d else (print("Transactional folder not found in", args.root) or [])

    if args.limit:
        rng = random.Random(0)
        picked = []
        for src in ("fsl105", "transactional"):
            group = [it for it in items if it["source"] == src]
            rng.shuffle(group)
            picked += group[:args.limit]
        items = picked

    print("Videos to process:", len(items))
    done, failed = [], []
    start = time.time()
    for n, it in enumerate(items, 1):
        cache = os.path.join(cache_dir, "".join(c if c.isalnum() or c in "._-" else "_" for c in it["key"]) + ".npy")
        try:
            if os.path.exists(cache):
                seq = np.load(cache)
            else:
                frames, has = video_features(it["path"], model_path, max(1, args.step))
                seq = to_sequence(frames, has)
                if seq is None:
                    failed.append((it["path"], "no hand found"))
                    continue
                np.save(cache, seq.astype(np.float32))
            done.append((it, seq))
        except Exception as e:
            failed.append((it["path"], "%s: %s" % (type(e).__name__, e)))
        if n % 25 == 0 or n == len(items):
            el = time.time() - start
            eta = el / n * (len(items) - n)
            print("%d / %d done | %.0f min elapsed | about %.0f min left" % (n, len(items), el / 60, eta / 60))

    if not done:
        print("Nothing was extracted.")
        return

    labels = sorted({it["label"] for it, _ in done})
    li = {l: i for i, l in enumerate(labels)}
    X = np.stack([s for _, s in done]).astype("<f4")
    X.tofile(os.path.join(args.out, "sequences.f32"))
    meta = {
        "T": T, "F": F, "count": int(X.shape[0]), "labels": labels,
        "layout": "[left hand 63][right hand 63][left wrist xy][right wrist xy]",
        "items": [{"label": li[it["label"]], "source": it["source"], "split": it["split"],
                   "category": it["category"], "file": os.path.basename(it["path"])} for it, _ in done],
    }
    with open(os.path.join(args.out, "meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)

    print("\nSaved %d sequences, %d different signs, to %s" % (X.shape[0], len(labels), args.out))
    for src in ("fsl105", "transactional"):
        print("  %s: %d" % (src, sum(1 for it, _ in done if it["source"] == src)))
    if failed:
        print("\n%d videos skipped (first 10):" % len(failed))
        for p, why in failed[:10]:
            print("  ", p, "->", why)


if __name__ == "__main__":
    main()
