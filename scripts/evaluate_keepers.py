"""Compare goalkeeper decisions on the fixed ten-frame person evaluation."""
import csv
import json
from pathlib import Path

from evaluate_person_annotations import decode_category, evaluate, ratio, validate_reference
from keeper_context import DETECT, ROLES, TEAMS, provenance, require, sha256


def metrics(report):
    matches = report["matches"]
    known = [(m, *decode_category(m["reference_category"])) for m in matches
             if m["reference_category"] != "unknown"]
    keepers = [(m, team) for m, role, team in known if role == "goalkeeper"]
    predicted = sum(m["predicted_role"] == "goalkeeper" for m, _, _ in known)
    hits = sum(m["predicted_role"] == "goalkeeper" for m, _ in keepers)
    assigned = sum(m["aggregated_team"] in TEAMS for m, _ in keepers)
    correct = sum(m["aggregated_team"] == t for m, t in keepers)
    joint = sum(m["aggregated_team"] == t and m["predicted_role"] == "goalkeeper"
                for m, t in keepers)
    return dict(role=report["role"], team=report["team"]["aggregated_team"],
                keepers=dict(reference=len(keepers), predicted=predicted, tp=hits,
                             fp=predicted-hits, fn=len(keepers)-hits,
                             precision=ratio(hits, predicted), recall=ratio(hits, len(keepers)),
                             team_assigned=assigned, team_correct=correct,
                             team_accuracy_when_assigned=ratio(correct, assigned),
                             role_and_team_correct=joint))


def compare(decisions, meta):
    """Use all human detections, including those without tracks. Never refit from labels."""
    package = Path("outputs/person-annotation-10")
    frozen = Path("outputs/person-evaluation-10")
    original = json.loads((package/"predictions.json").read_text())
    saved = json.loads(frozen.read_text())
    require(original["provenance"] == provenance(DETECT, meta)
            and saved["reference_sha256"] == sha256(package/"reference.json")
            and saved["prediction_package_sha256"] == sha256(package/"predictions.json"),
            "Annotation cache mismatch")
    pairs = validate_reference(original, json.loads((package/"reference.json").read_text()))
    require(len(pairs) == 10, "Incomplete ten-frame evaluation")
    keys = {str(p["detection_row"]) for f, _ in pairs for p in f["predictions"]}
    with (ROLES/"roles.csv").open() as file:
        rows = {r["detection_row"]: r for r in csv.DictReader(file) if r["detection_row"] in keys}
    require(rows.keys() == keys, "Missing baseline rows")

    def predict(p, overrides):
        key = str(p["detection_row"])
        r = rows[key]
        require(p["role"] == r["class"], "Baseline detector mismatch")
        d = overrides.get(key, {})
        return dict(p, role=d.get("role", r["class"]), raw_team=r["baseline_raw_team"],
                    aggregated_team=d.get("team", r["baseline_aggregated_team"]))

    def score(overrides):
        return evaluate([(dict(f, predictions=[predict(p, overrides) for p in f["predictions"]]), g)
                         for f, g in pairs], saved["iou_threshold"])

    before, after = score({}), score(decisions)
    def match_keys(report):
        return [(m["output_frame"], m["annotation_id"], m["detection_row"], m["iou"])
                for m in report["matches"]]
    require(match_keys(before) == match_keys(after) == match_keys(saved)
            and before["detection"] == after["detection"] == saved["detection"],
            "Person matching changed")
    baseline = json.loads((ROLES/"metrics.json").read_text())["baseline"]
    require(before["role"] == saved["role"] and before["team"] == baseline["team"],
            "Frozen baseline scores changed")
    audit = []
    for old, new in zip(before["matches"], after["matches"], strict=True):
        key = str(old["detection_row"])
        if key in decisions or decode_category(old["reference_category"])[0] == "goalkeeper":
            audit.append(dict(frame=old["output_frame"], seconds=old["output_frame"]/meta["output_fps"],
                              detection_row=key, reference=old["reference_category"],
                              baseline_role=old["predicted_role"], baseline_team=old["aggregated_team"],
                              role=new["predicted_role"], team=new["aggregated_team"],
                              reason=decisions.get(key, {}).get("reason")))
    return dict(frames=len(pairs), iou_threshold=saved["iou_threshold"], detection=saved["detection"],
                saved_evaluation_sha256=sha256(frozen), reference_sha256=saved["reference_sha256"],
                scope="Matched known labels only. Same-recording development sample. Cumulative teams.",
                baseline=metrics(before), context=metrics(after), audit=audit)
