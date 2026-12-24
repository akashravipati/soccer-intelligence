"""Cache SoccerNet OSNet FP32 embeddings for measured human detection boxes."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

import numpy as np

from detect_clip import sha256
from track_clip import load_phase1
from tracking_experiments import (DEFAULT_PHASE1, load_embeddings, progress, provenance,
                                  require, sampled_images, write_json)

CHECKPOINT_URL = ("https://storage.googleapis.com/com-roboflow-marketing/trackers/"
                  "trackers_reid_finetuned_encoders/reid_soccernet_osnet_x1_0/weights.safetensors")
OSNET_FEATURE_DIM = 512
TRAINING_CLASSIFIER_KEYS = ("classifier.weight", "classifier.bias")


def normalized_features(values, expected):
    values = np.asarray(values, dtype=np.float32)
    require(values.ndim == 2 and values.shape[0] == expected and values.shape[1] > 0
            and np.isfinite(values).all(), "Malformed encoder result")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    require(np.isfinite(norms).all() and (norms > 1e-8).all(), "Invalid or zero embedding")
    return values / norms


def load_embedding_weights(backbone, state):
    """Strictly load the inference backbone, excluding only the training head."""
    require(backbone.feature_dim == OSNET_FEATURE_DIM and not hasattr(backbone, "classifier"),
            "Expected a classifier-free OSNet 512-dimensional embedding backbone")
    required = backbone.state_dict()
    require(not any(key in required for key in TRAINING_CLASSIFIER_KEYS),
            "Classifier parameters are required by this backbone")
    excluded = [key for key in TRAINING_CLASSIFIER_KEYS if key in state]
    if excluded:
        require(len(excluded) == len(TRAINING_CLASSIFIER_KEYS), "Incomplete OSNet training classifier")
        weight, bias = (state[key] for key in TRAINING_CLASSIFIER_KEYS)
        require(weight.ndim == 2 and weight.shape[1] == OSNET_FEATURE_DIM
                and weight.shape[0] > 0 and bias.shape == (weight.shape[0],),
                "Unexpected OSNet training classifier shape")
    embedding_state = {key: value for key, value in state.items() if key not in excluded}
    # All other unexpected, missing or shape-incompatible keys must still fail.
    backbone.load_state_dict(embedding_state, strict=True)
    return excluded


def build_encoder(checkpoint, device):
    # Keep the actual model execution outside the restricted sandbox.
    import torch
    from reid import ReIDModel
    from safetensors.torch import load_file

    if device == "mps":
        require(torch.backends.mps.is_built() and torch.backends.mps.is_available(),
                "MPS unavailable; explicitly select --device cpu for a separate run")
        test = torch.ones(2, device=device) + 2
        require(test.device.type == device and test.cpu().tolist() == [3, 3], "MPS tensor test failed")
    model = ReIDModel("osnet_x1_0", device="cpu")
    state = load_file(str(checkpoint), device="cpu")
    require(all(torch.isfinite(value).all().item() for value in state.values()), "Checkpoint contains nonfinite weights")
    excluded = load_embedding_weights(model._backbone, state)
    print(f"Strict OSNet embedding backbone loaded; excluded training parameters: {excluded}", flush=True)
    del state
    model.to(device)
    model._backbone.eval()
    require(model.device.type == device
            and all(p.device.type == device and p.dtype == torch.float32 for p in model._backbone.parameters()),
            "Encoder parameters are not on the requested FP32 device")
    stats = {"forward_calls": 0, "input_device": device, "output_device": device,
             "excluded_training_parameters": excluded, "embedding_dimension": OSNET_FEATURE_DIM}

    def check_forward(module, inputs, output):
        require(inputs[0].device.type == device and inputs[0].dtype == torch.float32
                and output.device.type == device and output.dtype == torch.float32,
                "Actual OSNet forward tensors differ from requested device/precision")
        require(not module.training and tuple(output.shape) == (inputs[0].shape[0], OSNET_FEATURE_DIM),
                "OSNet forward did not return one 512-dimensional embedding per crop in eval mode")
        stats["forward_calls"] += 1

    hook = model._backbone.register_forward_hook(check_forward)
    return model, hook, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True,
                        help="Digest from completed trusted download; publisher digest was not available")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--reuse-cache", type=Path, help="Reuse an immutable pilot cache with matching provenance")
    args = parser.parse_args()
    require(args.checkpoint.is_file() and args.checkpoint.suffix == ".safetensors", "Local safetensors file required")
    require(sha256(args.checkpoint) == args.expected_sha256.lower(), "Checkpoint SHA-256 differs")
    require(not args.output_dir.exists(), "Output directory already exists")
    require(1 <= args.batch_size <= 128, "Invalid embedding batch size")
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"
    metrics, by_frame, _ = load_phase1(args.phase1_dir)
    facts = provenance(args.phase1_dir, metrics)
    end = args.end if args.end is not None else metrics["processed_frames"]
    require(0 <= args.start < end <= metrics["processed_frames"], "Invalid sampled-frame range")
    requested = [d[0] for frame in by_frame[args.start:end] for d in frame]
    require(bool(requested), "No human detection crops in requested range")
    cached, old = {}, None
    versions = {name: version(name) for name in ("reid", "torch", "torchvision", "opencv-python",
                                                 "supervision", "safetensors", "pillow", "numpy")}
    if args.reuse_cache:
        cached, old = load_embeddings(args.reuse_cache, facts, [])
        require(old["checkpoint_sha256"] == args.expected_sha256.lower()
                and old["device"] == args.device and old["precision"] == "fp32"
                and old["versions"] == versions,
                "Pilot cache differs in checkpoint, device, precision or preprocessing environment")
    reused = sum(i in cached for i in requested)
    missing = len(requested)-reused
    require(missing > 0, "Requested rows already cached; use existing appearance cache directly")
    started = time.perf_counter()
    model, hook, stats = build_encoder(args.checkpoint, args.device)
    import torch
    import supervision as sv
    preprocessing = model.preprocessing.to_dict()
    if old:
        require(old["preprocessing"] == json.loads(json.dumps(preprocessing)), "Pilot preprocessing differs")
    decode_time = inference_time = 0.0
    encoded = {}
    prior_driver_peak = 0
    images = iter(sampled_images(metrics, args.start, end))
    try:
        for frame in range(args.start, end):
            tick = time.perf_counter()
            actual_frame, image = next(images)
            decode_time += time.perf_counter()-tick
            require(frame == actual_frame, "Image and cache frame mismatch")
            pending = [d for d in by_frame[frame] if d[0] not in cached]
            if pending:
                boxes = sv.Detections(xyxy=np.asarray([d[3] for d in pending], dtype=np.float32))
                tick = time.perf_counter()
                values = normalized_features(model.extract_embeddings(boxes, image, batch_size=args.batch_size),
                                             len(pending))
                if args.device == "mps":
                    torch.mps.synchronize()
                    prior_driver_peak = max(prior_driver_peak, torch.mps.driver_allocated_memory())
                inference_time += time.perf_counter()-tick
                encoded.update({d[0]: value for d, value in zip(pending, values)})
            progress("OSNet embeddings", frame-args.start+1, end-args.start, started)
    finally:
        images.close()
        hook.remove()
    require(stats["forward_calls"] > 0 and len(encoded) == missing, "Embedding inference incomplete")
    features = np.stack([cached[i] if i in cached else encoded[i] for i in requested]).astype(np.float32)
    require(features.shape[1] == OSNET_FEATURE_DIM, "Unexpected OSNet embedding dimension")
    require(sha256(args.checkpoint) == args.expected_sha256.lower(), "Checkpoint changed during extraction")
    manifest = {
        "provenance": facts, "architecture": "osnet_x1_0", "checkpoint_kind": "soccernet",
        "checkpoint_url": CHECKPOINT_URL, "checkpoint_sha256": args.expected_sha256.lower(),
        "checkpoint_integrity": "local SHA-256 and strict embedding state_dict excluding only training classifier; no publisher digest available",
        "device": args.device, "precision": "fp32", "preprocessing": preprocessing,
        "versions": versions,
        "start_frame": args.start, "end_frame_exclusive": end, "detection_count": len(requested),
        "embedding_dimension": features.shape[1], "reused_embeddings": reused,
        "new_embeddings": missing, "device_verification": stats, "batch_size": args.batch_size,
        "decode_seconds": decode_time, "embedding_seconds": inference_time,
        "new_crops_per_second": missing/max(inference_time, 1e-9),
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sampled_peak_mps_driver_bytes": prior_driver_peak if args.device == "mps" else None,
        "total_seconds": time.perf_counter()-started, "python": sys.version,
    }
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temp:
        output = Path(temp)/"result"
        output.mkdir()
        np.save(output/"detection_rows.npy", np.asarray(requested, dtype=np.int64), allow_pickle=False)
        np.save(output/"features.npy", features, allow_pickle=False)
        manifest["files"] = {name: sha256(output/name) for name in ("detection_rows.npy", "features.npy")}
        write_json(output/"manifest.json", manifest)
        load_embeddings(output, facts, requested)
        output.rename(args.output_dir)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
