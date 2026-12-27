"""Frozen pitch pilot input contract and local, resumable evidence caches."""
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from time import perf_counter

import cv2
import numpy as np

from classify_teams import load_inputs, read_csv
from detect_clip import sha256
from map_pitch import motion_step, read_team_cache
from tracking_experiments import require, sampled_images

START, END = 1339, 1618
FRAMES = range(START, END)
SIZE = (1920, 1074)
DETECT = Path("outputs/phase1-extended")
TRACK = Path("outputs/team-pilot-tracking-25s/D")
TEAM = Path("outputs/team-pilot-classification-25s")
CACHE = Path("outputs/pitch-cache-25s")
SOURCE = "c89e9c1f287e54661a48eb7017eaa8e9dde4dfdc61ce86bdcb86ae0cc4a799e5"


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":"),
                      default=lambda x: x.tolist())


def fingerprint(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = encode(value)
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(data + "\n")
    os.replace(f.name, path)


def cached(path, identity, compute):
    """Atomically publish each completed item. Fail closed on stale or corrupt data."""
    if path.exists():
        record = json.loads(path.read_text())
        require(record["identity"] == identity and
                record["sha256"] == fingerprint([identity, record["value"]]),
                f"Cache mismatch at {path}")
        return record["value"]
    result = compute()
    save(path, dict(identity=identity, value=result, sha256=fingerprint([identity, result])))
    return result


def check_time(row, metrics):
    frame = int(row["output_frame"])
    require(frame in FRAMES and int(row["source_frame"]) == 3 * frame and
            abs(float(row["timestamp_ms"]) - frame * 3000 / metrics["source_fps"]) <= .001,
            "Misaligned pilot frame or timestamp")


def inputs():
    metrics, _, tracking, detections, _ = load_inputs(DETECT, TRACK)
    settings = tracking["tracker_config"]
    require(metrics["source_sha256"] == SOURCE and Path(metrics["source"]).resolve()
            == Path("data/match_extended.mov").resolve() and tuple(metrics["output_size"]) == SIZE
            and metrics["sample_stride"] == 3 and abs(metrics["output_fps"] - 11.15877) < .0001
            and (tracking["start_frame"], tracking["end_frame_exclusive"]) == (START, END)
            and tracking["configuration"] == "D" and settings["proximity_thresh"] == .1
            and settings["appearance_thresh"] == .8 and settings["gmc_method"] == "sparseOptFlow",
            "Expected the extended 120–145 s D-p10-a80 pilot")
    team, rows = read_team_cache(TEAM, DETECT, TRACK, read_csv(TRACK / "tracks.csv"))
    require((team["start_frame"], team["end_frame_exclusive"]) == (START, END),
            "Team window mismatch")
    groups = defaultdict(list)
    for row in rows:
        check_time(row, metrics)
        groups[int(row["output_frame"])].append(row)
    require(set(groups) == set(FRAMES), "Missing pilot observations")
    boxes = {i: [dict(zip(("x1", "y1", "x2", "y2"), d[3])) for d in detections[i]]
             for i in FRAMES}
    return metrics, groups, boxes


def images(metrics):
    yield from sampled_images(metrics, START, END)


def field_gray(image):
    # Suppress distant stands/sky. Keep white markings and small occlusions inside turf.
    reduced = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
    green = cv2.inRange(cv2.cvtColor(reduced, cv2.COLOR_BGR2HSV), (22, 35, 22), (90, 255, 255))
    turf = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((19, 19), np.uint8))
    # Smooth transitions avoid introducing trackable artificial mask edges.
    alpha = cv2.GaussianBlur(turf, (31, 31), 8).astype(float) / 255
    return np.uint8(cv2.cvtColor(reduced, cv2.COLOR_BGR2GRAY) * alpha)


def flow_cache(metrics, boxes):
    def calculate():
        result = {}
        previous = None
        for i, image in images(metrics):
            start = perf_counter()
            gray = field_gray(image)
            if previous is not None:
                transform, stats = motion_step(previous, gray, boxes[i-1], .5, .5)
                result[str(i)] = dict(stats, transform=transform, seconds=perf_counter()-start)
            previous = gray
            if (i-START+1) % 50 == 0:
                print(f"Motion {i-START+1}/{len(FRAMES)}", flush=True)
        return result

    key = [SOURCE, START, END, sha256(DETECT/"detections.csv"),
           sha256(Path(__file__)), sha256(Path(__file__).with_name("map_pitch.py")), cv2.__version__]
    data = cached(CACHE/"motion.json", key, calculate)
    require(set(map(int, data)) == set(FRAMES[1:]), "Incomplete motion cache")
    return {int(i): row for i, row in data.items()}


if __name__ == "__main__":
    meta, groups, boxes = inputs()
    print(f"Verified {sum(map(len, groups.values()))} observations", flush=True)
    flow = flow_cache(meta, boxes)
    print("Accepted motion steps", sum(s["accepted"] for s in flow.values()), "/", len(flow))
