"""Locate repeated views of the two goals in match_extended, in image space only."""
from pathlib import Path

import cv2
import numpy as np

from pitch_pilot import FRAMES, SOURCE, cached, require, sha256
from tracking_experiments import sampled_images

# Visually selected examples from this camera, in 960 x 537 previews.
# frame, end, crop (left, top, right, bottom), goal base midpoint and apparent width.
# The last crop sees only part of the right goal. Its center and width are approximate.
TEMPLATES = [
    (1505, "left", (318, 168, 397, 202), (363, 196, 61)),
    (1474, "left", (144, 159, 245, 200), (203, 193, 73)),
    (1596, "right", (751, 168, 854, 210), (794, 201, 75)),
    (2530, "right", (555, 171, 639, 205), (590, 198, 60)),
    (1409, "right", (878, 184, 955, 232), (937, 231, 108)),
]


def contrast(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return cv2.subtract(gray, cv2.GaussianBlur(gray, (9, 9), 2))


def templates(images):
    for frame, side, (x, y, u, v), (gx, gy, width) in TEMPLATES:
        crop = images[frame][y:v, x:u]
        for scale in (.90, 1., 1.10):
            pattern = cv2.resize(crop, None, fx=scale, fy=scale)
            yield frame, side, pattern, scale*np.array([gx-x, gy-y, width])


def match(image, patterns):
    candidates = []
    for frame, side, pattern, offset in patterns:
        x0 = 0 if side == "left" else 400
        area = image[120:310, x0:x0+560]
        response = cv2.matchTemplate(area, pattern, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(response)
        if score >= .50:
            gx, gy, w = offset + [x+x0, y+120, 0]
            candidates.append(dict(side=side, template=frame, score=score, x=gx, y=gy, width=w))
    if not candidates:
        return None
    best = max(candidates, key=lambda a: a["score"])
    if any(abs(c["x"]-best["x"]) > best["width"] and c["score"] > best["score"]-.08 for c in candidates):
        return None
    return best


def locate(images):
    patterns = list(templates(images))
    return {str(i): m for i, image in images.items() if (m := match(image, patterns))}


def views(meta):
    require(meta["source_sha256"] == SOURCE, "Goal crops are specific to match_extended")
    def extract():
        selected = set(range(0, meta["processed_frames"], 11)) | set(FRAMES[::3])
        selected.update(t[0] for t in TEMPLATES)
        previews = {}
        for i, frame in sampled_images(meta, 0, meta["processed_frames"]):
            if i in selected:
                previews[i] = contrast(cv2.resize(frame, (960, 537), interpolation=cv2.INTER_AREA))
            if i % 1000 == 0:
                print(f"Goal views {i}/{meta['processed_frames']}", flush=True)
        return locate(previews)
    key = [SOURCE, sha256(Path(__file__)), cv2.__version__, meta["sample_stride"]]
    data = cached(Path("outputs/keeper-context-cache/goals.json"), key, extract)
    return {int(i): v for i,v in data.items()}
