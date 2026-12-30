"""extract_body.py - hand features (130) plus 8 body-relative numbers = 138 per frame.

Put next to extract_sequences.py. It reuses that file and does not change it.
Test:  py extract_body.py --limit 20 --out data\\seq_body
Full:  py extract_body.py --step 2 --out data\\seq_body

Extra numbers: [L wrist - nose][R wrist - nose][L wrist - shoulder middle][R wrist - shoulder middle],
x,y in pixels divided by shoulder width. Missing hand or body = zeros.
"""
import os
import sys
import urllib.request

import numpy as np
import extract_sequences as es

POSE_URL = ("https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
            "pose_landmarker_lite/float16/1/pose_landmarker_lite.task")
POSE_PATH = os.path.join("models", "pose_landmarker_lite.task")
es.F = 138
stats = {"frames": 0, "body": 0}


def body_vec(v, pose, w, h):
    stats["frames"] += 1
    if not pose.pose_landmarks:
        return
    p = pose.pose_landmarks[0]
    px = lambda i: np.array([p[i].x * w, p[i].y * h], dtype=np.float32)
    nose, mid = px(0), (px(11) + px(12)) / 2
    width = float(np.linalg.norm(px(11) - px(12)))
    if width < 1:
        return
    stats["body"] += 1
    for slot in (0, 1):
        if not v[slot * 63:(slot + 1) * 63].any():
            continue
        wrist = np.array([v[126 + slot * 2] * w, v[127 + slot * 2] * h], dtype=np.float32)
        v[130 + slot * 2:132 + slot * 2] = (wrist - nose) / width
        v[134 + slot * 2:136 + slot * 2] = (wrist - mid) / width


def video_features(path, model_path, step=1):
    cv2, mp, vision, base = es.cv2, es.mp, es.vision, es.mp_python.BaseOptions
    mode = vision.RunningMode.VIDEO
    hands_opt = vision.HandLandmarkerOptions(base_options=base(model_asset_path=model_path), running_mode=mode, num_hands=2)
    pose_opt = vision.PoseLandmarkerOptions(base_options=base(model_asset_path=POSE_PATH), running_mode=mode, num_poses=1)
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames, has = [], []
    with vision.HandLandmarker.create_from_options(hands_opt) as hands, \
            vision.PoseLandmarker.create_from_options(pose_opt) as poses:
        i = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if i % step == 0:
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                t = int(i * 1000.0 / fps)
                v, h = es.frame_vec(hands.detect_for_video(image, t))
                body_vec(v, poses.detect_for_video(image, t), bgr.shape[1], bgr.shape[0])
                frames.append(v)
                has.append(h)
            i += 1
    cap.release()
    return np.array(frames, dtype=np.float32), np.array(has, dtype=bool)


if __name__ == "__main__":
    if not any("seq_body" in a for a in sys.argv):
        sys.exit("Add  --out data\\seq_body  so your old data is not overwritten.")
    if not os.path.exists(POSE_PATH):
        os.makedirs("models", exist_ok=True)
        print("Downloading the body model ...")
        urllib.request.urlretrieve(POSE_URL, POSE_PATH)
    es.video_features = video_features
    es.main()
    if stats["frames"]:
        print("Shoulders found in %d%% of newly analysed frames." % (100 * stats["body"] // stats["frames"]))
