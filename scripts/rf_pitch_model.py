"""Official Roboflow Sports soccer checkpoint acquisition and local 32-point inference."""
from importlib.metadata import version
import os
from pathlib import Path
import pickletools
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
import zipfile

import cv2
import numpy as np

from detect_clip import verify_inference_device
from pitch_checks import read
from pitch_pilot import (CACHE, FRAMES, SIZE, SOURCE, cached, fingerprint, require, save, sha256)

URL = "https://drive.google.com/uc?id=1Ma5Kt86tgpdjCTKfum79YMgNnSjcoOyf"
WEIGHTS = Path("models/football-pitch-detection.pt")
MANIFEST = WEIGHTS.with_suffix(".manifest.json")
SIDE = 640
BOX_CONF = .25


def inspect_archive(path):
    """Check a PyTorch archive and metadata without unpickling model objects."""
    with zipfile.ZipFile(path) as z:
        names = [k for k in z.namelist() if k.endswith("/data.pkl")]
        require(len(names) == 1 and z.getinfo(names[0]).file_size < 8_000_000
                and sum(f.file_size for f in z.infolist()) < 800_000_000
                and any("/data/" in f for f in z.namelist()), "Unexpected checkpoint layout")
        require(z.testzip() is None, "Bad checkpoint CRC")
        metadata = z.read(names[0])
        strings = [arg for _, arg, _ in pickletools.genops(metadata) if isinstance(arg, str)]
        require(any(v.endswith("PoseModel") for v in strings) and "kpt_shape" in strings,
                "Expected Ultralytics pose metadata")
        return {"sha256": sha256(path), "bytes": path.stat().st_size,
                "license_metadata": [v[:180] for v in strings if "AGPL" in v][:2],
                "architecture_metadata": [v[:180] for v in strings if "yolov8" in v.lower()][:4]}


def setup():
    WEIGHTS.parent.mkdir(exist_ok=True)
    if MANIFEST.exists():
        print(verify())
        return
    with TemporaryDirectory(dir=WEIGHTS.parent) as tmp:
        path = Path(tmp)/WEIGHTS.name
        subprocess.run([sys.executable, "-m", "gdown", "--no-cookies", "--retries", "2",
                        URL, "-O", str(path)], check=True)
        manifest = dict(inspect_archive(path), source=URL, upstream_sha256=None,
                        license="AGPL-3.0 per Roboflow Sports soccer README")
        if WEIGHTS.exists():
            require(sha256(WEIGHTS) == manifest["sha256"], "Different checkpoint already present")
        else:
            path.rename(WEIGHTS)
        save(MANIFEST, manifest)
    print(verify())


def verify():
    require(MANIFEST.is_file() and WEIGHTS.is_file(), "Run .venv/bin/python scripts/rf_pitch_model.py")
    manifest = read(MANIFEST)
    require(manifest["source"] == URL and manifest["sha256"] == sha256(WEIGHTS)
            and manifest["bytes"] == WEIGHTS.stat().st_size, "Checkpoint provenance or hash changed")
    return manifest


def validate_architecture(model):
    layers = model.model.model
    head = layers[-1]
    types = [type(m).__name__ for m in layers]
    require(model.task == "pose" and type(model.model).__name__ == "PoseModel"
            and types[:10] == ["Conv", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "Conv", "C2f", "SPPF"]
            and types[-1] == "Pose" and list(head.kpt_shape) == [32, 3] and head.nc == 1,
            f"Expected YOLOv8 single pitch pose model with 32 scored points, got {types}")
    return dict(task=model.task, layers=types, kpt_shape=list(head.kpt_shape),
                scale=model.model.yaml.get("scale"), first_channels=layers[0].conv.out_channels,
                parameters=sum(p.numel() for p in model.model.parameters()), classes=list(model.names.values()))


def decode(scores, keypoints):
    """Undo the nonuniform square stretch. Keep all predictions, including low confidence."""
    scores = np.asarray(scores, float)
    keypoints = np.asarray(keypoints, float)
    require(scores.ndim == 1 and keypoints.shape == (len(scores), 32, 3)
            and np.isfinite(scores).all() and np.isfinite(keypoints).all()
            and ((scores >= 0) & (scores <= 1)).all()
            and ((keypoints[:, :, 2] >= 0) & (keypoints[:, :, 2] <= 1)).all(),
            "Invalid pose output")
    poses = []
    for score, landmarks in zip(scores, keypoints):
        points = {str(j): dict(x=x*SIZE[0]/SIDE, y=y*SIZE[1]/SIDE, p=p)
                  for j, (x, y, p) in enumerate(landmarks, 1)}
        poses.append(dict(confidence=float(score), points=points))
    return sorted(poses, key=lambda p: -p["confidence"])


class Roboflow:
    def __init__(self):
        self.manifest = verify()
        self.versions = {p: version(p) for p in ("torch", "ultralytics", "numpy", "opencv-python")}
        self.key = [SOURCE, self.manifest, self.versions, platform.machine(), platform.python_version(),
                    "mps", SIDE, BOX_CONF, sha256(Path(__file__))]
        self.base = CACHE/"roboflow"/fingerprint(self.key)
        self.model = None
        self.new_frames = 0
        self.load_seconds = 0.
        self.verified_forwards = 0

    def load(self):
        start = perf_counter()
        os.environ.update(YOLO_CONFIG_DIR=str(Path(".cache/ultralytics").resolve()),
                          YOLO_AUTOINSTALL="false", ULTRALYTICS_SAFE_LOAD="1",
                          PYTORCH_ENABLE_MPS_FALLBACK="0")
        import torch
        from ultralytics import YOLO, settings
        from ultralytics.nn.tasks import SAFE_LOAD, _SafeLoad
        require(SAFE_LOAD and _SafeLoad.SUPPORTED, "Use the verified safe-loading Ultralytics environment")
        settings.update({"sync": False})
        require(torch.backends.mps.is_available(), "MPS unavailable, no CPU fallback")
        self.model = YOLO(str(WEIGHTS.resolve()))
        self.architecture = validate_architecture(self.model)
        print(self.architecture, flush=True)

        def check_forward(module, args, output):
            primary = output[0] if isinstance(output, (tuple, list)) else output
            require(args[0].device.type == primary.device.type == "mps", "Non-MPS native pose forward")
            self.verified_forwards += 1

        def attach(predictor):
            verify_inference_device(predictor, "mps")
            if not hasattr(self, "hook"):
                self.hook = predictor.model.model.register_forward_hook(check_forward)

        self.model.add_callback("on_predict_start", attach)
        self.load_seconds = perf_counter()-start

    def predict(self, image):
        if self.model is None:
            self.load()
        import torch
        start = perf_counter()
        before = self.verified_forwards
        square = cv2.resize(image, (SIDE, SIDE), interpolation=cv2.INTER_LINEAR)
        result = self.model.predict(square, imgsz=SIDE, device="mps", conf=BOX_CONF, quantize=32,
                                    verbose=False, save=False)[0]
        torch.mps.synchronize()
        device = verify_inference_device(self.model.predictor, "mps")
        require(self.verified_forwards > before and result.orig_shape == (SIDE, SIDE),
                "Missing native MPS forward or unexpected input dimensions")
        require(result.keypoints is not None, "No pose head in prediction")
        poses = decode(result.boxes.conf.cpu().numpy(), result.keypoints.data.cpu().numpy())
        self.new_frames += 1
        return dict(poses=poses, device=device, architecture=self.architecture,
                    mps_driver_bytes=torch.mps.driver_allocated_memory(),
                    prediction_s=perf_counter()-start, forward_s=result.speed["inference"]/1000)

    def get(self, i, image):
        require(i in FRAMES and image.shape == (SIZE[1], SIZE[0], 3), "Outside pilot or wrong size")
        result = cached(self.base/f"raw/{i}.json", [*self.key, i, 3*i], lambda: self.predict(image))
        require(result["device"] == "mps", "Cached device mismatch")
        return result


if __name__ == "__main__":
    setup()
