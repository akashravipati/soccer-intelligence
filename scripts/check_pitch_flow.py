"""Check chained motion against direct SIFT matches at the nominal anchor cadence.
This is an image-space stress test. No calibrated pitch or reference IDs required.
"""
import cv2
import numpy as np

from map_pitch import project
from pitch_geometry import PERIOD, paint_map
from pitch_pilot import CACHE, SOURCE, START, flow_cache, images, inputs, save
from pitch_report import summary


def features(frame, boxes):
    _, turf = paint_map(frame, boxes)
    turf[:400] = 0
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.SIFT_create(nfeatures=5000).detectAndCompute(gray, turf)


def direct_matches(first, last):
    a, left = first
    b, right = last
    if left is None or right is None or min(len(left), len(right)) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(left, right, k=2)
    matches = [m for m, n in pairs if m.distance < .75*n.distance]
    if len(matches) < 12:
        return None
    p = np.float32([a[m.queryIdx].pt for m in matches])
    q = np.float32([b[m.trainIdx].pt for m in matches])
    # Filter outliers using only the pair, independent of the LK chain.
    _, mask = cv2.findHomography(p, q, cv2.RANSAC, 3.)
    if mask is None or mask.sum() < 12 or mask.mean() < .5:
        return None
    keep = mask.ravel().astype(bool)
    if (np.ptp(p[keep], axis=0) < [380, 120]).any():
        return None
    return p[keep], q[keep]


def main():
    meta, _, boxes = inputs()
    motion = flow_cache(meta, boxes)
    checks = []
    for i, frame in images(meta):
        if (i-START) % PERIOD:
            continue
        current = features(frame, boxes[i])
        if i > START:
            chain = np.eye(3)
            row = dict(first=i-PERIOD, last=i, reason="insufficient_direct_matches")
            pairs = direct_matches(previous, current)
            for j in range(i-PERIOD+1, i+1):
                if not motion[j]["accepted"]:
                    row["reason"] = "missing_step"
                    break
                chain = np.asarray(motion[j]["transform"]) @ chain
            else:
                if pairs is not None:
                    p, q = pairs
                    errors = np.linalg.norm(project(p, chain)-q, axis=1)
                    row.update(reason="", matches=len(p), transfer_px=summary(errors),
                               direct_displacement_px=summary(np.linalg.norm(p-q, axis=1)))
            checks.append(row)
        previous = current
    good = [r for r in checks if not r["reason"]]
    result = dict(pairs=len(checks), supported=len(good),
                  pair_median_transfer_px=summary(r["transfer_px"]["median"] for r in good),
                  pair_median_motion_px=summary(r["direct_displacement_px"]["median"] for r in good))
    print(result)
    save(CACHE/"flow_audit.json", dict(result, source=SOURCE, checks=checks))


if __name__ == "__main__":
    main()
