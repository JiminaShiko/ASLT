r"""Test the trained ASL digit model with a photo or webcam.

Run from Model/numberModel:
    python src/predict.py --image path\to\hand.jpg
    python src/predict.py --camera 0
Press Q or Escape to close the webcam window.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config  # noqa: E402

# The shared feature/model/MediaPipe code reads the selected config by name.
sys.modules["config"] = config
if str(config.SHARED_SRC) not in sys.path:
    sys.path.insert(0, str(config.SHARED_SRC))

import hand_backend as hb  # noqa: E402
import model as M  # noqa: E402
import normalize  # noqa: E402


def load_runtime():
    meta_path = config.meta_path("numbers")
    if not meta_path.is_file():
        raise SystemExit("No trained number model metadata found; train first.")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    labels = meta["labels"]
    if labels != [str(i) for i in range(10)]:
        raise SystemExit(
            "This checkpoint is not the 0-9 model. Retrain with "
            "python src/train.py --profile numbers.")
    if normalize.feature_dim() != int(meta["model"]["in_dim"]):
        raise SystemExit("Feature size differs from the checkpoint; retrain the model.")
    net = M.load_model(
        config.model_path("numbers", must_exist=True),
        int(meta["model"]["in_dim"]),
        len(labels),
        tuple(meta["model"]["hidden"]),
        float(meta["model"]["dropout"]),
    )
    return net, labels


def classify(frame, detector, net, labels, video=False):
    result = (hb.detect_video(detector, frame, int(time.monotonic() * 1000))
              if video else hb.detect_image(detector, frame))
    if result.landmarks is None:
        return result, None
    feats = normalize.features(result.landmarks)
    with torch.no_grad():
        logits = net(torch.from_numpy(np.asarray(feats, dtype=np.float32)[None, :]))
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    return result, probs


def show_result(frame, result, probs, labels):
    if result.landmarks is None:
        cv2.putText(frame, "No hand detected", (18, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2, cv2.LINE_AA)
        return frame
    hb.draw_landmarks(frame, result.landmarks)
    order = np.argsort(probs)[::-1][:3]
    y = 38
    for rank, index in enumerate(order):
        label = f"{labels[index]}  {100 * probs[index]:.1f}%"
        color = (40, 240, 40) if rank == 0 else (235, 235, 235)
        cv2.putText(frame, label, (18, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, color, 2, cv2.LINE_AA)
        y += 34
    return frame


def read_image(path: str):
    data = np.fromfile(path, dtype=np.uint8)
    frame = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if frame is None:
        raise SystemExit(f"Could not read image: {path}")
    return frame


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", help="classify one photo")
    parser.add_argument("--camera", type=int, help="webcam index (usually 0)")
    args = parser.parse_args()
    if args.image and args.camera is not None:
        parser.error("choose either --image or --camera")
    net, labels = load_runtime()

    if args.image:
        detector = hb.create_detector(static=True)
        try:
            frame = read_image(args.image)
            result, probs = classify(frame, detector, net, labels)
            if probs is None:
                print("No hand detected in the image.")
                return 1
            for index in np.argsort(probs)[::-1][:3]:
                print(f"{labels[index]}: {100 * probs[index]:.1f}%")
            cv2.imshow("ASL digit prediction", show_result(frame, result, probs, labels))
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        finally:
            detector.close()
        return 0

    camera_index = 0 if args.camera is None else args.camera
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(
            f"Could not open camera {camera_index}. Try --camera 1 or close "
            "another app using the webcam.")
    detector = hb.create_detector(static=False)
    try:
        print("Show one ASL digit at a time. Press Q or Escape to quit.")
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Could not read a frame from the webcam.")
                break
            result, probs = classify(frame, detector, net, labels, video=True)
            cv2.imshow("ASL digits 0-9 (Q/Esc to quit)",
                       show_result(frame, result, probs, labels))
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        cap.release()
        detector.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
