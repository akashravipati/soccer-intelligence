"""Shared detection-cache metadata contract."""

import math


def source_frame_index(metrics, output_frame):
    return metrics.get("source_frame_start", 0) + output_frame * metrics["sample_stride"]


def validate_detection_metadata(metrics):
    """Check the detection runner's sampling contract for any recorded clip."""
    for key in ("processed_frames", "sample_stride", "imgsz"):
        if type(metrics[key]) is not int or metrics[key] <= 0:
            raise ValueError(f"Detection metadata {key} must be a positive integer.")
    for key in ("source_size", "output_size"):
        size = metrics[key]
        if len(size) != 2 or any(type(value) is not int or value <= 0 for value in size):
            raise ValueError(f"Detection metadata {key} must contain positive pixel dimensions.")
    for key in ("source_fps", "output_fps", "source_seconds_decoded", "output_seconds",
                "prediction_seconds_including_first_frame", "processing_seconds"):
        if not math.isfinite(metrics[key]) or metrics[key] <= 0:
            raise ValueError(f"Detection metadata {key} must be finite and positive.")
    for key in ("confidence_threshold", "nms_iou_threshold"):
        if not 0 <= metrics[key] <= 1:
            raise ValueError(f"Detection metadata {key} must be between 0 and 1.")

    frames = metrics["processed_frames"]
    stride = metrics["sample_stride"]
    source_fps = metrics["source_fps"]
    output_fps = metrics["output_fps"]
    decoded = metrics["source_seconds_decoded"] * source_fps
    decoded_frames = round(decoded)
    if metrics.get("rendered_video", True):
        if type(metrics["verified_output_frames"]) is not int or metrics["verified_output_frames"] != frames:
            raise ValueError("Verified output frame count differs from processed frame count.")
    elif metrics["verified_output_frames"] is not None or not metrics.get("detections_sha256"):
        raise ValueError("Detection-only cache must record a CSV digest and no video verification count.")
    source_start = metrics.get("source_frame_start", 0)
    source_end = metrics.get("source_frame_end_exclusive", source_start + decoded_frames)
    if type(source_start) is not int or type(source_end) is not int or source_start < 0 or source_end-source_start != decoded_frames:
        raise ValueError("Absolute source interval differs from decoded duration.")
    if not math.isclose(output_fps, source_fps / stride, rel_tol=1e-6):
        raise ValueError("Output FPS differs from source FPS divided by sampling stride.")
    if (
        not math.isclose(decoded, decoded_frames, rel_tol=0, abs_tol=1e-4)
        or decoded_frames <= 0
        or (decoded_frames + stride - 1) // stride != frames
    ):
        raise ValueError("Decoded source duration, sampling stride and processed frame count disagree.")
    if not math.isclose(metrics["output_seconds"], frames / output_fps, rel_tol=1e-6):
        raise ValueError("Output duration differs from processed frames divided by output FPS.")
    if metrics["timestamp_method"] != "source frame index divided by reported FPS":
        raise ValueError("Unsupported detection timestamp method.")
    if metrics["device_actual"] != metrics["device_requested"]:
        raise ValueError("Recorded detection device differs from the requested device.")
