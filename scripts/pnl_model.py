"""Local adapter for Gutiérrez-Pérez & Agudo PnLCalib, SV release.
Only explicit setup downloads anything. Heavy imports are lazy for cache replay.
"""
import json
from importlib.metadata import version
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np

from pitch_pilot import CACHE, SOURCE, SIZE, cached, fingerprint, require, save, sha256

PIN = "8c87391d6f4ea40c5e4d65e61529916c7a49ce62"
REPO = "mguti97/PnLCalib"
ROOT = Path(".cache/PnLCalib")
MODELS = Path("models/pnl")
ASSETS = ("SV_kp", "SV_lines")
THRESHOLDS = [.3434, .7867]
NETWORK_SIZE = (960, 540)
SCALE = np.array(SIZE) / NETWORK_SIZE


def command(*cmd):
    return subprocess.check_output(cmd, text=True).strip()


def verify():
    require((ROOT/".git").is_dir(), "Run bash scripts/setup_pnl.sh first")
    require(command("git", "-C", ROOT, "rev-parse", "HEAD") == PIN and
            not command("git", "-C", ROOT, "status", "--porcelain", "--untracked-files=all"),
            "Expected clean pinned PnLCalib checkout")
    manifest = json.loads((MODELS/"manifest.json").read_text())
    for name in ASSETS:
        info = manifest[name]
        require(info["sha256"] == sha256(MODELS/name) and
                info["size"] == (MODELS/name).stat().st_size, f"Changed asset {name}")
    return manifest


def setup():
    ROOT.parent.mkdir(exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    if not ROOT.exists():
        with TemporaryDirectory(dir=ROOT.parent) as tmp:
            command("git", "init", "-q", tmp)
            command("git", "-C", tmp, "fetch", "--depth=1", f"https://github.com/{REPO}.git", PIN)
            command("git", "-C", tmp, "checkout", "--detach", PIN)
            Path(tmp).rename(ROOT)
    if not (MODELS/"manifest.json").exists():
        curl = ["curl", "--fail", "--location", "--retry", "3", "--proto", "=https"]
        release = json.loads(command(*curl, f"https://api.github.com/repos/{REPO}/releases/tags/v1.0.0"))
        assets = {item["name"]: item for item in release["assets"]}
        manifest = {}
        with TemporaryDirectory(dir=MODELS) as tmp:
            for name in ASSETS:
                item = assets[name]
                url = f"https://github.com/{REPO}/releases/download/v1.0.0/{name}"
                require(item["browser_download_url"] == url, "Unexpected release URL")
                path = Path(tmp)/name
                command(*curl, "-o", path, url)
                digest = sha256(path)
                expected = item.get("digest")
                require(path.stat().st_size == item["size"] > 100_000_000 and
                        (not expected or expected == "sha256:" + digest), f"Bad asset {name}")
                manifest[name] = dict(url=url, sha256=digest, upstream_digest=expected, size=item["size"])
                if (MODELS/name).exists():
                    require(sha256(MODELS/name) == digest, "Refusing to overwrite different weights")
            for name in ASSETS:
                if not (MODELS/name).exists():
                    (Path(tmp)/name).rename(MODELS/name)
            save(MODELS/"manifest.json", manifest)
    print(json.dumps(verify(), indent=2))


class Backend:
    def __init__(self, device):
        self.device = device
        self.models = []
        self.manifest = verify()
        self.versions = {p: version(p) for p in ("torch", "numpy", "opencv-python", "shapely", "scipy", "pyyaml")}
        self.key = [self.versions, SOURCE, PIN, self.manifest, THRESHOLDS, device, platform.machine(),
                    platform.python_version(), sha256(Path("configs/pnl-requirements.txt")),
                    sha256(Path(__file__))]
        self.base = CACHE/fingerprint(self.key)
        self.load_seconds = 0.
        self.new_frames = 0
        os.environ["MPLCONFIGDIR"] = str(Path(".cache/matplotlib").resolve())
        sys.path.insert(0, str(ROOT.resolve()))
        sys.dont_write_bytecode = True

    def load(self):
        start = perf_counter()
        import torch
        import yaml
        from model.cls_hrnet import get_cls_net
        from model.cls_hrnet_l import get_cls_net as get_lines
        if self.device == "mps":
            require(torch.backends.mps.is_available() and
                    os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") == "0",
                    "Native MPS required with automatic fallback disabled")
        print("Torch", torch.__version__, platform.machine(), self.device, flush=True)
        for name, create, suffix in zip(ASSETS, (get_cls_net, get_lines), ("", "_l")):
            model = create(yaml.safe_load((ROOT/f"config/hrnetv2_w48{suffix}.yaml").read_text()))
            state = torch.load(MODELS/name, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            model.to(self.device).eval()
            require(all(t.device.type == self.device for t in (*model.parameters(), *model.buffers())),
                    f"Device mismatch for {name}")
            self.models.append(model)
        self.load_seconds = perf_counter()-start

    def predict(self, image):
        if not self.models:
            self.load()
        import torch
        from utils.utils_heatmap import (get_keypoints_from_heatmap_batch_maxpool as points,
                                         get_keypoints_from_heatmap_batch_maxpool_l as lines,
                                         coords_to_dict)
        start = perf_counter()
        with torch.inference_mode():
            x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None]
            x = torch.nn.functional.interpolate(x.float()/255, (540, 960), mode="bilinear",
                                                 align_corners=False, antialias=True).to(self.device)
            if self.device == "mps":
                torch.mps.synchronize()
            forward = perf_counter()
            outputs = [m(x) for m in self.models]
            memory = None
            if self.device == "mps":
                torch.mps.synchronize()
                memory = torch.mps.driver_allocated_memory()
            seconds = perf_counter()-forward
            require(x.device.type == self.device and all(t.device.type == self.device for t in outputs),
                    "Network input/output placement failure")
            require([tuple(t.shape[:2]) for t in outputs] == [(1, 58), (1, 24)],
                    "Unexpected SV point/line channels")
            decoded = []
            for t, fn, threshold in zip(outputs, (points, lines), THRESHOLDS):
                heat = t[:, :-1].cpu()
                require(torch.isfinite(heat).all().item(), "Nonfinite heatmaps")
                raw = coords_to_dict(fn(heat), threshold=threshold)[0]
                decoded.append({str(i): v for i, v in raw.items()})
        self.new_frames += 1
        return dict(points=decoded[0], lines=decoded[1], forward_s=seconds, device=self.device,
                    torch_version=str(torch.__version__), mps_driver_bytes=memory,
                    prediction_s=perf_counter()-start)

    def get(self, i, image):
        key = [*self.key, i, 3*i]
        raw = cached(self.base/f"raw/{i}.json", key, lambda: self.predict(image))
        require(raw["device"] == self.device, "Unexpected cached network device")
        camera = cached(self.base/f"camera/{i}.json", [fingerprint(raw), i, PIN],
                        lambda: solve(raw))
        if camera["reason"] == "solver_error":
            print(f"Camera {i} rejected: {camera['detail']}", flush=True)
        return raw, camera


def solve(raw):
    from utils.utils_heatmap import complete_keypoints
    from utils.utils_calib import FramebyFrameCalib, keypoint_world_coords_2D
    start = perf_counter()
    points, lines = ({int(i): dict(v) for i, v in raw[k].items()} for k in ("points", "lines"))
    ground = {i: v for i, v in points.items() if i not in (12, 15, 16, 19)}
    result = dict(reason="insufficient_points", params=None, image=[], world=[])
    if len(ground) >= 4:
        result.update(image=[(SCALE*[v["x"], v["y"]]).tolist() for v in ground.values()],
                      world=[keypoint_world_coords_2D[i-1] for i in ground])
        try:
            kp, ln = complete_keypoints(points, lines, w=960, h=540, normalize=True)
            camera = FramebyFrameCalib(iwidth=SIZE[0], iheight=SIZE[1], denormalize=True)
            camera.update(kp, ln)
            estimate = camera.heuristic_voting(refine_lines=True)
            result["reason"] = "no_solution"
            if estimate:
                params = estimate["cam_params"]
                fingerprint(params)  # reject NaN/inf before writing
                error = float(estimate["rep_err"])
                if np.isfinite(error):
                    result.update(reason="", params=params, solver_error_px=error, mode=estimate["mode"])
        except (cv2.error, np.linalg.LinAlgError, ArithmeticError, ValueError) as e:
            result.update(reason="solver_error", detail=str(e)[:300])
    return dict(result, geometry_s=perf_counter()-start)


if __name__ == "__main__":
    setup()
