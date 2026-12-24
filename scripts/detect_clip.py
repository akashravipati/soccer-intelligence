"""Run a short, local soccer detection experiment and save auditable results."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import resource
import statistics
import tempfile
import time


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--sample-fps", type=float, default=10)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--start-source-frame", type=int, default=0)
    parser.add_argument("--end-source-frame", type=int, help="Exclusive absolute source frame")
    parser.add_argument("--no-render", action="store_true", help="Cache detections without an annotated video")
    args = parser.parse_args()
    for name in ("seconds", "sample_fps"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"{name} must be finite and positive")
    if args.imgsz <= 0 or not 0 <= args.confidence <= 1:
        parser.error("imgsz must be positive and confidence must be between 0 and 1")
    if args.start_source_frame < 0 or (args.end_source_frame is not None and args.end_source_frame <= args.start_source_frame):
        parser.error("Invalid source-frame interval")
    for path in (args.source, args.model):
        if not path.is_file():
            parser.error(f"Local file not found: {path}")
    if args.output_dir.exists():
        parser.error(f"Output directory already exists: {args.output_dir}")
    return args


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def confidence_summary(scores):
    return {
        "count": len(scores),
        "mean": statistics.fmean(scores) if scores else None,
        "median": statistics.median(scores) if scores else None,
        "min": min(scores) if scores else None,
        "max": max(scores) if scores else None,
    }


def verify_inference_device(predictor, requested_device):
    """Check the initialized predictor and the native model it actually executes."""
    backend = predictor.model
    predictor_device = predictor.device.type
    backend_device = backend.device.type
    parameter_devices = {parameter.device.type for parameter in backend.model.parameters()}
    if (
        predictor_device != requested_device
        or backend_device != requested_device
        or parameter_devices != {requested_device}
    ):
        raise RuntimeError(
            f"Requested {requested_device}, but predictor={predictor_device}, "
            f"backend={backend_device}, model parameters={sorted(parameter_devices)}."
        )
    return predictor_device


def detect(args, destination):
    # Keep Ultralytics' local configuration and downloads inside the project.
    project = Path(__file__).resolve().parents[1]
    os.environ["YOLO_CONFIG_DIR"] = str(project / ".cache" / "ultralytics")
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "0"

    import cv2
    import torch
    import ultralytics
    from ultralytics import YOLO, settings

    settings.update({"sync": False})
    if args.device == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("PyTorch MPS is unavailable in this environment.")
        matrix = torch.ones((2, 2), device="mps")
        assert (matrix @ matrix).sum().item() == 8
        torch.mps.synchronize()
        print("MPS tensor calculation succeeded.", flush=True)

    model_load_start = time.perf_counter()
    model = YOLO(str(args.model.resolve()))
    if model.task != "detect":
        raise ValueError(f"Expected a detection checkpoint, got {model.task}.")
    # Ultralytics creates a separate native model when initializing the predictor.
    # Check it before warmup or frame inference, rather than the original checkpoint.
    model.add_callback(
        "on_predict_start",
        lambda predictor: verify_inference_device(predictor, args.device),
    )
    names = model.names
    model_load_seconds = time.perf_counter() - model_load_start
    print(f"Classes: {names}", flush=True)

    capture = cv2.VideoCapture(str(args.source))
    writer = None
    frame_count = 0
    source_index = 0
    prediction_seconds = 0.0
    peak_mps_tensor_bytes = 0
    peak_mps_driver_bytes = 0
    scores = {name: [] for name in names.values()}
    start = time.perf_counter()
    try:
        if not capture.isOpened():
            raise RuntimeError(f"Cannot decode video: {args.source}")
        source_fps = capture.get(cv2.CAP_PROP_FPS)
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if not math.isfinite(source_fps) or source_fps <= 0 or min(width, height) <= 0:
            raise RuntimeError("Invalid video FPS or dimensions.")
        stride = max(1, round(source_fps / args.sample_fps))
        output_fps = source_fps / stride
        source_start = args.start_source_frame
        frame_limit = args.end_source_frame if args.end_source_frame is not None else source_start + math.ceil(args.seconds * source_fps)
        video_path = destination / "annotated.mp4"

        # Coordinates in the CSV correspond to the annotated video's pixels.
        scale = min(1.0, 1920 / max(width, height))
        output_width = max(2, 2 * round(width * scale / 2))
        output_height = max(2, 2 * round(height * scale / 2))
        output_size = (output_width, output_height)
        if not args.no_render:
            writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), output_fps, output_size)
            if not writer.isOpened():
                raise RuntimeError("OpenCV could not establish an MP4 video writer.")
        # Sequential grab avoids seek/keyframe ambiguities and matches the replay decoder.
        for _ in range(source_start):
            if not capture.grab():
                raise RuntimeError("Source ended before requested interval")
        source_index = source_start

        with (destination / "detections.csv").open("w", newline="") as file:
            csv_writer = csv.writer(file)
            csv_writer.writerow(
                ["output_frame", "source_frame", "timestamp_ms", "class_id", "class",
                 "confidence", "x1", "y1", "x2", "y2"]
            )
            while source_index < frame_limit:
                ok, frame = capture.read()
                if not ok:
                    break
                index = source_index
                source_index += 1
                if (index-source_start) % stride:
                    continue
                if (frame.shape[1], frame.shape[0]) != output_size:
                    frame = cv2.resize(frame, output_size, interpolation=cv2.INTER_AREA)

                inference_start = time.perf_counter()
                result = model.predict(
                    frame, device=args.device, imgsz=args.imgsz,
                    conf=args.confidence, iou=0.7, quantize=32,
                    verbose=False, save=False,
                )[0]
                actual_device = verify_inference_device(model.predictor, args.device)
                if frame_count == 0:
                    print(f"Verified inference device: {actual_device} (predictor and model parameters)", flush=True)
                if args.device == "mps":
                    torch.mps.synchronize()
                    peak_mps_tensor_bytes = max(
                        peak_mps_tensor_bytes, torch.mps.current_allocated_memory()
                    )
                    peak_mps_driver_bytes = max(
                        peak_mps_driver_bytes, torch.mps.driver_allocated_memory()
                    )
                prediction_seconds += time.perf_counter() - inference_start

                boxes = result.boxes
                for coords, confidence, class_id in zip(
                    boxes.xyxy.cpu().tolist(),
                    boxes.conf.cpu().tolist(),
                    boxes.cls.int().cpu().tolist(),
                ):
                    name = names[class_id]
                    scores[name].append(confidence)
                    csv_writer.writerow(
                        [frame_count, index, round(index * 1000 / source_fps, 3),
                         class_id, name, confidence, *coords]
                    )
                if writer is not None:
                    writer.write(result.plot())
                frame_count += 1
                if frame_count % 10 == 0:
                    print(f"Processed {frame_count} frames on {actual_device}", flush=True)
    finally:
        capture.release()
        if writer is not None:
            writer.release()

    elapsed = time.perf_counter() - start
    if not frame_count:
        raise RuntimeError("No frames were processed.")
    if args.end_source_frame is not None and source_index != frame_limit:
        raise RuntimeError("Source ended before requested exclusive frame")
    if frame_count != math.ceil((source_index-source_start)/stride):
        raise RuntimeError("Detection sampling count mismatch")

    # Decode the complete short output to verify frame count and dimensions.
    decoded_frames = None
    if not args.no_render:
        verification = cv2.VideoCapture(str(video_path))
        decoded_frames = 0
        try:
            while True:
                ok, frame = verification.read()
                if not ok:
                    break
                if (frame.shape[1], frame.shape[0]) != output_size:
                    raise RuntimeError("Annotated video dimensions are inconsistent.")
                decoded_frames += 1
        finally:
            verification.release()
        if decoded_frames != frame_count:
            raise RuntimeError(f"Output verification decoded {decoded_frames}/{frame_count} frames.")

    report = {
        "source": str(args.source),
        "source_sha256": sha256(args.source),
        "model": str(args.model),
        "model_sha256": sha256(args.model),
        "classes": names,
        "device_requested": args.device,
        "device_actual": actual_device,
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "mps_tensor_test_passed": True if args.device == "mps" else None,
        "versions": {
            "python": platform.python_version(),
            "architecture": platform.machine(),
            "torch": torch.__version__,
            "opencv": cv2.__version__,
            "ultralytics": ultralytics.__version__,
        },
        "source_fps": source_fps,
        "source_size": [width, height],
        "output_size": list(output_size),
        "source_seconds_decoded": (source_index-source_start) / source_fps,
        "source_frame_start": source_start,
        "source_frame_end_exclusive": source_index,
        "rendered_video": not args.no_render,
        "detections_sha256": sha256(destination / "detections.csv"),
        "sample_stride": stride,
        "output_fps": output_fps,
        "processed_frames": frame_count,
        "verified_output_frames": decoded_frames,
        "output_seconds": frame_count / output_fps,
        "timestamp_method": "source frame index divided by reported FPS",
        "imgsz": args.imgsz,
        "precision": "fp32",
        "confidence_threshold": args.confidence,
        "nms_iou_threshold": 0.7,
        "model_load_seconds": model_load_seconds,
        "prediction_seconds_including_first_frame": prediction_seconds,
        "prediction_fps": frame_count / prediction_seconds,
        "processing_seconds": elapsed,
        "processing_fps": frame_count / elapsed,
        "peak_process_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "sampled_peak_mps_tensor_bytes": (
            peak_mps_tensor_bytes if args.device == "mps" else None
        ),
        "sampled_peak_mps_driver_bytes": (
            peak_mps_driver_bytes if args.device == "mps" else None
        ),
        "detections_per_class": {name: confidence_summary(values) for name, values in scores.items()},
    }
    (destination / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


def main():
    args = arguments()
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Publish a run directory only after its output has been verified.
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as temporary:
        destination = Path(temporary) / "result"
        destination.mkdir()
        detect(args, destination)
        destination.rename(args.output_dir)
    print(f"Results: {args.output_dir}")


if __name__ == "__main__":
    main()
