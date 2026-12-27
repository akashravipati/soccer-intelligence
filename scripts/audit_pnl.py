"""Read-only check of the frozen native pilot against the pinned CPU solver."""
from collections import Counter
from pathlib import Path

import numpy as np

from calibrate_pilot import check_video
from map_pitch import project
from pitch_checks import AUDIT, DENSE, READINGS, comparison, load, read
from pitch_geometry import reference
from pitch_pilot import FRAMES, SIZE, inputs, require, save, sha256
from pitch_report import summary
from pnl_model import Backend, SCALE


def audit():
    meta, _, _ = inputs()
    config = read(DENSE/"calibration.json")
    for name, digest in config["implementation"].items():
        require(sha256(Path("scripts")/(name+".py")) == digest, "Pilot implementation changed")
    backend = Backend("mps")
    require(str(backend.base) == config["evidence_cache"], "Unexpected evidence cache")
    from utils.utils_calib import FramebyFrameCalib, keypoint_world_coords_2D
    # With zero lines complete_keypoints only sorts and divides by network dimensions.
    # Reuse the upstream camera instance across frames as in the video example.
    solver = FramebyFrameCalib(iwidth=SIZE[0], iheight=SIZE[1], denormalize=True)
    dense = load(DENSE)
    check_video(DENSE.parent/"A.mp4", meta["output_fps"])
    results, details, frequency = Counter(), {}, Counter()
    errors, focal, heights = [], [], []
    for i in FRAMES:
        require(all((backend.base/k/f"{i}.json").is_file() for k in ("raw", "camera")),
                "Audit requires a complete native cache")
        raw, camera = backend.get(i, None)
        require(not raw["lines"] and raw["device"] == "mps", "Expected line-free native pilot")
        points = {int(k): dict(x=v["x"]/960, y=v["y"]/540, p=v["p"])
                  for k, v in sorted(raw["points"].items(), key=lambda pair: int(pair[0]))}
        frequency.update(points.keys())
        solver.update(points, {})
        result = solver.heuristic_voting(refine_lines=True)
        row, h = dense[i]
        require(len(points) == int(row["detected_points"]), "Point count drift")
        if result is None:
            require(camera["params"] is None and h is None, "Solution mismatch")
            results["no_solution"] += 1
            continue
        params = result["cam_params"]
        for key in params:
            np.testing.assert_allclose(params[key], camera["params"][key], rtol=1e-6, atol=1e-6)
        results["matched_solutions"] += 1
        ids = [k for k in points if k not in (12, 15, 16, 19)]
        world = np.array([keypoint_world_coords_2D[k-1] for k in ids])
        image = np.array([SCALE*[raw["points"][str(k)][axis] for axis in ("x","y")] for k in ids])
        # Cached raw dictionary order may differ on a resumed run. Compare paired rows.
        np.testing.assert_allclose(sorted(np.c_[world, image].tolist()),
                                   sorted(np.c_[camera["world"], camera["image"]].tolist()))
        if h is None:
            continue
        ref, _ = reference(camera)
        np.testing.assert_allclose(ref, h)
        # Mirror official 3D projection directly, independent of project() or plane extraction.
        x, y = params["principal_point"]
        k = np.array([[params["x_focal_length"], 0, x], [0, params["y_focal_length"], y], [0, 0, 1]])
        xyz = np.c_[world, np.zeros(len(ids))]-params["position_meters"]
        pixels = xyz @ np.asarray(params["rotation_matrix"]).T @ k.T
        xy = pixels[:, :2]/pixels[:, 2:]
        errors.extend(np.linalg.norm(project(world, np.linalg.inv(h))-xy, axis=1))
        np.testing.assert_allclose(project(xy, h), world, atol=1e-7)
        residual = np.linalg.norm(xy-image, axis=1)
        far = np.max(np.abs(world), axis=1) > 10
        results["only_midfield"] += int(not far.any())
        results["no_distant_inlier"] += int(not (far & (residual <= 24)).any())
        results["any_over_24px"] += int((residual > 24).any())
        results["any_over_100px"] += int((residual > 100).any())
        focal.append(params["x_focal_length"])
        heights.append(-params["position_meters"][2])
        details[str(i)] = dict(ransac=result["use_ransac"], focal_px=focal[-1], height_m=heights[-1],
                               errors_px={str(key): float(d) for key,d in zip(ids, residual)})
    require(backend.new_frames == 0 and max(errors) < 1e-6, "Projection mismatch")
    report = dict(counts=results, landmark_frequency={str(i): n for i,n in frequency.items()},
                  projection_difference_px=summary(errors), focal_px=summary(focal),
                  estimated_height_m=summary(heights), measurements=comparison(),
                  readings_sha256=sha256(READINGS) if READINGS.exists() else None, accepted=details)
    save(AUDIT/"audit.json", report)
    print(results, report["projection_difference_px"], report["focal_px"], report["estimated_height_m"])


if __name__ == "__main__":
    audit()
