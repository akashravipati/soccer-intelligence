"""Offline goalkeeper evidence for one uninterrupted camera orientation / period."""
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

from classify_teams import TEAMS
from goal_views import views
from pitch_pilot import DETECT, FRAMES, SIZE, require, sha256
from tracking_experiments import provenance

ROLES = Path("outputs/role-refinement-extended")
ENDS = ("left", "right")


def observations(meta, pilot):
    """Verify cached full-recording baseline votes and local role cues, never use refined teams."""
    header = json.loads((ROLES/"metrics.json").read_text())
    require(header["provenance"] == provenance(DETECT, meta) and
            header["frames"] == meta["processed_frames"], "Wrong recording or detector cache")
    for folder, digest in header["track_hashes"].items():
        require(sha256(Path(folder)/"tracks.csv") == digest, "Changed tracking input")
    expected = {r["detection_row"]: r for group in pilot.values() for r in group}
    frames = defaultdict(list)
    with (ROLES/"roles.csv").open() as f, (DETECT/"detections.csv").open() as d:
        detections = ((j, r) for j, r in enumerate(csv.DictReader(d), 1) if r["class"] != "ball")
        for (j, original), p in zip(detections, csv.DictReader(f), strict=True):
            i = int(p["output_frame"])
            require(int(p["detection_row"]) == j and p["output_frame"] == original["output_frame"]
                    and p["class"] == original["class"] and
                    all(float(p["det_"+k]) == float(original[k]) for k in ("x1","x2","y1","y2")),
                    "Mismatched role evidence")
            if not p["track_id"]:
                continue
            if i in FRAMES:
                r = expected.pop(str(j))
                require(p["track_id"] == "D:"+r["track_id"] and all(
                        p["baseline_"+k] == r[k] for k in ("raw_team", "aggregated_team")),
                        "Pilot identity or team mismatch")
            else:
                require(p["track_id"].startswith("A:"), "Unexpected tracker namespace")
            p["frame"] = i
            p["xy"] = np.array([(float(p["det_x1"])+float(p["det_x2"]))/4, float(p["det_y2"])/2])
            frames[i].append(p)
    require(not expected, "Incomplete pilot")
    return frames


def relative(p, goal):
    return (p["xy"]-[goal["x"], goal["y"]])/goal["width"]


def vote(values, margin, minimum):
    if len(values) < minimum:
        return 0
    delta = median(values)
    return 1 if delta > margin else -1 if delta < -margin else 0


def reliable_player(p):
    team = p["baseline_aggregated_team"]
    return (p["class"] == "player" and p["color_role"] != "goalkeeper"
            and float(p["confidence"]) >= .5 and team in TEAMS
            and team == p["baseline_raw_team"])


def ball_direction(frames, start, end, fps):
    """Weak cross-check only. A nearby player need not have possessed or played the ball."""
    balls = defaultdict(list)
    with (DETECT/"detections.csv").open() as f:
        for r in csv.DictReader(f):
            if r["class"] == "ball" and float(r["confidence"]) >= .5:
                balls[int(r["output_frame"])].append(np.array(
                    [(float(r[k+"1"])+float(r[k+"2"]))/4 for k in "xy"]))
    votes = {t: Counter() for t in TEAMS}
    step = round(.5*fps)
    for i in range(start, end-step, step):
        if len(balls[i]) != 1 or len(balls[i+step]) != 1:
            continue
        ball = balls[i][0]
        people = frames.get(i, [])
        nearby = [p for p in people if np.linalg.norm(p["xy"]-ball)
                  <= .35*(float(p["det_y2"])-float(p["det_y1"]))]
        if len(nearby) != 1:
            continue
        p = nearby[0]
        team = p["baseline_raw_team"]
        if (team not in TEAMS or p["baseline_aggregated_team"] != team
                or p["class"] != "player" or p["color_role"] == "goalkeeper"):
            continue
        # Remove shared lateral motion using the same surrounding tracks at both endpoints.
        future = {q["track_id"]: q["xy"][0] for q in frames.get(i+step, [])}
        shifts = [future[q["track_id"]]-q["xy"][0] for q in people
                  if q is not p and q["track_id"] in future]
        if len(shifts) >= 5:
            dx = balls[i+step][0][0]-ball[0]-median(shifts)
            if abs(dx) >= .03*SIZE[0]/2:
                votes[team]["right" if dx > 0 else "left"] += 1
    return votes


def consensus(signs, minimum):
    decisive = [v for v in signs if v]
    if len(decisive) < minimum:
        return 0
    if decisive.count(1) >= .75*len(decisive):
        return 1
    if decisive.count(-1) >= .75*len(decisive):
        return -1
    return 0


def infer_ends(frames, goals, start, end, fps):
    """One vote per ten seconds. Positive evidence means T1 left / T2 right."""
    blocks = []
    step = round(10*fps)
    for begin in range(start, end, step):
        deltas, distances = [], {side: [] for side in ENDS}
        for i in range(begin, min(begin+step, end)):
            players = {team: [] for team in TEAMS}
            for p in frames.get(i, []):
                team = p["baseline_aggregated_team"]
                if reliable_player(p):
                    players[team].append(p)
            a, b = players.values()
            if min(len(a), len(b)) >= 3:
                # Within-frame separation cancels shared image translation.
                deltas.append((median(p["xy"][0] for p in b)-median(p["xy"][0] for p in a))/(SIZE[0]/2))
            if i in goals and min(len(a), len(b)) >= 2:
                g = goals[i]
                def defenders(group):
                    return sum(sorted(float(np.linalg.norm(relative(p, g))) for p in group)[:2])/2
                delta = defenders(b)-defenders(a)
                distances[g["side"]].append(delta if g["side"] == "left" else -delta)
        blocks.append(dict(first=begin, frames=len(deltas), separation=median(deltas) if deltas else None,
                           order=vote(deltas, .05, round(2*fps)),
                           **{side: vote(distances[side], .25, 2) for side in ENDS},
                           goal_samples=distances))
    order = [b["order"] for b in blocks]
    direction = consensus(order, 4)
    # A sustained reversal invalidates a pooled period. Do not carry labels across a break.
    reversal = bool(direction and any(order[j:j+3] == [-direction]*3 for j in range(len(order)-2)))
    support = {k: [b[k] for b in blocks if b[k]] for k in ENDS}
    local = {side: consensus(support[side], 2) for side in ENDS}
    confirmed = bool(direction and not reversal and all(v == direction for v in local.values()))
    teams = TEAMS if direction == 1 else TEAMS[::-1]
    mapping = {s: t if confirmed else "unknown" for s,t in zip(ENDS,teams)}
    return dict(start=start, end_exclusive=end, direction=direction, reversal=reversal,
                agreement=order.count(direction) if direction else 0, decisive=sum(bool(s) for s in order),
                goal_votes=support, mapping=mapping,
                inferred_attacking_end={t: ("right" if s == "left" else "left")
                                        for s,t in mapping.items() if t != "unknown"},
                confidence="moderate" if confirmed else "unknown", blocks=blocks)


def fragments(frames, start, end):
    """Split on missing support or a large image jump. IDs remain local to each tracker."""
    active = {}
    for i in range(start, end):
        for p in frames.get(i, []):
            track = p["track_id"]
            group = active.setdefault(track, [])
            if group and (i-group[-1]["frame"] > 4 or np.linalg.norm(p["xy"]-group[-1]["xy"]) > 125):
                yield group
                group = active[track] = []
            group.append(p)
    yield from active.values()


def inspect(group, goals, fps):
    labels = Counter(p["class"] for p in group)
    colors = [p for p in group if p["role_lab_a"]]
    cue = sum(p["color_role"] == "goalkeeper" for p in group)
    lab = np.median([[float(p[k]) for k in ("role_lab_l_scaled", "role_lab_a", "role_lab_b")]
                     for p in colors], axis=0).tolist() if colors else None
    samples = defaultdict(list)
    for p in group:
        i = p["frame"]
        if i in goals:
            g = goals[i]
            dx, dy = relative(p, g)
            samples[g["side"]].append((i, float(dx), float(dy)))
    near = {}
    for side, observations in samples.items():
        hits = [(i,x,y) for i,x,y in observations if abs(x) <= 2.75 and -.4 <= y <= .85]
        if len(hits) < 3 or len(hits) < .65*len(observations):
            continue
        span = (hits[-1][0]-hits[0][0])/fps
        if span < .5:
            continue
        xy = np.array([h[1:] for h in hits])
        scatter = np.linalg.norm(xy-np.median(xy, axis=0), axis=1)
        near[side] = dict(hits=len(hits), span_s=span, median_distance=float(np.median(np.linalg.norm(xy, axis=1))),
                          median_deviation=float(np.median(scatter)))
    side = next(iter(near)) if len(near) == 1 else None
    if labels["referee"]:
        reason = "official_conflict"
    elif not side:
        reason = "insufficient_or_conflicting_goal_views"
    elif near[side]["median_deviation"] > .5:
        reason = "unstable_goal_relative_position"
    elif cue < .60*len(group) or cue < 6:
        reason = "weak_keeper_appearance_history"
    else:
        reason = "detector_supported" if labels["goalkeeper"] else "needs_corroboration"
    return dict(track=group[0]["track_id"], first=group[0]["frame"], last=group[-1]["frame"],
                n=len(group), detector_goalkeepers=labels["goalkeeper"], color_cues=cue, lab=lab,
                side=side, near=near, samples=dict(samples), reason=reason)


def flank_support(a, group, seeds, positions, fps):
    """Recover an advanced keeper or one whose goal is cropped out of the picture."""
    if (a["reason"] != "insufficient_or_conflicting_goal_views" or not a["lab"]
            or a["color_cues"] < max(round(fps), .60*a["n"])):
        return
    matches = {}
    for side in ENDS:
        refs = [b for b in seeds if b["side"] == side and b["track"] != a["track"]
                and (b["last"] < a["first"] or b["first"] > a["last"])]
        if len({b["track"] for b in refs}) < 2:
            continue
        center = np.median([b["lab"] for b in refs], axis=0)
        delta = a["lab"] - center
        # Low-chroma kits are particularly easy to confuse with dark clothing.
        if np.linalg.norm(delta) <= 10 and (np.linalg.norm(center[1:]) >= 10
                                           or np.linalg.norm(delta[1:]) <= 5):
            matches[side] = refs
    if len(matches) != 1:
        return
    side, refs = next(iter(matches.items()))
    if any(s != side for s in a["samples"]):
        return
    ranks = {}
    for p in group:
        i = p["frame"]
        xs = [x for track, x in positions[i] if track != a["track"]]
        if len(xs) >= 4:
            ranks[i] = sum(x < p["xy"][0] for x in xs)/len(xs)
    anchors = [i for i, rank in ranks.items() if (rank <= .25 if side == "left" else rank >= .75)]
    if len(anchors) < max(round(fps), .60*len(ranks)) or anchors[-1]-anchors[0] < fps:
        return
    a.update(reason="kit_and_depth", side=side, depth_frames=len(ranks), depth_hits=anchors,
             corroborating_tracks=[b["track"] for b in refs])


def short_support(a, group, confirmed, fps):
    """A brief glimpse needs a nearby goal-supported kit. Never chain these estimates."""
    if (a["reason"] != "insufficient_or_conflicting_goal_views" or a["n"] != a["color_cues"]
            or a["last"]-a["first"] >= .5*fps or not a["lab"]):
        return
    nearby = []
    for b, observations in confirmed:
        gap = max(b["first"]-a["last"], a["first"]-b["last"])
        if not 0 < gap <= .3*fps or np.linalg.norm(np.subtract(a["lab"], b["lab"])) > 4:
            continue
        edge = observations[0] if b["first"] > a["last"] else observations[-1]
        if all(float(p["confidence"]) >= .65 and np.linalg.norm(p["xy"]-edge["xy"])
               <= float(p["det_y2"])-float(p["det_y1"]) for p in group):
            nearby.append(b)
    if len(nearby) == 1 and all(s == nearby[0]["side"] for s in a["samples"]):
        a.update(reason="nearby_kit", side=nearby[0]["side"], corroborating_track=nearby[0]["track"])


def conflicting_role(p, group, fps):
    """Only overturn a detector GK with consistent local evidence of another role."""
    local = [q for q in group if abs(q["frame"] - p["frame"]) <= fps]
    colors = Counter(q["color_role"] for q in local)
    if colors["goalkeeper"] or len(local) < 6:
        return None
    if colors["referee"] >= .75*len(local) and sum(q["class"] == "referee" for q in local) >= 3:
        return dict(role="referee", team="unknown", reason="official_history")
    votes = Counter(q["baseline_raw_team"] for q in local if reliable_player(q))
    if (len(votes) == 1 and votes.total() >= 3 and
            sum(q["class"] == "player" for q in local) >= .75*len(local)):
        return dict(role="player", team=next(iter(votes)), reason="outfield_history")
    return None


def assign(frames, goals, period, fps):
    """Infer the end first. Appearance can corroborate a role but never chooses a team."""
    candidates = []
    for group in fragments(frames, period["start"], period["end_exclusive"]):
        if any(p["class"] == "goalkeeper" or p["color_role"] == "goalkeeper" for p in group):
            candidates.append((inspect(group, goals, fps), group))
    seeds = [a for a, _ in candidates if a["reason"] == "detector_supported"]
    positions = {i: [(p["track_id"], p["xy"][0]) for p in rows if reliable_player(p)]
                 for i, rows in frames.items()}
    for a, group in candidates:
        flank_support(a, group, seeds, positions, fps)
        if a["reason"] != "needs_corroboration":
            continue
        for b in seeds:
            if (b["side"] == a["side"] and (b["last"] < a["first"] or a["last"] < b["first"])
                    and np.linalg.norm(np.subtract(a["lab"], b["lab"])) <= 10):
                a.update(reason="corroborated_candidate", corroborating_track=b["track"])
                break
    direct = ("detector_supported", "corroborated_candidate")
    confirmed = [(a, g) for a, g in candidates if a["reason"] in direct]
    for a, group in candidates:
        short_support(a, group, confirmed, fps)
    accepted = (*direct, "kit_and_depth", "nearby_kit")
    selected = [(a, g) for a, g in candidates if a["reason"] in accepted]
    counts = Counter((a["side"], p["frame"]) for a,g in selected for p in g)
    decisions = {}
    for a, group in candidates:
        if a["reason"] in accepted and any(counts[a["side"], p["frame"]] > 1 for p in group):
            a["reason"] = "competing_candidates"
        supported = a["reason"] in accepted
        team = period["mapping"].get(a["side"], "unknown") if supported else "unknown"
        a.update(team=team, confidence=("unknown" if team == "unknown" else
                 "moderate" if a["reason"] == "detector_supported" else "low"))
        # Limit extension through pans and intermittent classifications. No new identity links.
        if supported:
            cues = [p["frame"] for p in group if p["color_role"] == "goalkeeper"]
            if a["reason"] == "nearby_kit":
                anchors = cues
            elif a["reason"] == "kit_and_depth":
                anchors = a["depth_hits"]
            else:
                anchors = [i for i,x,y in a["samples"][a["side"]] if abs(x) <= 2.75 and -.4 <= y <= .85]
        else:
            anchors, cues = [], []
        for p in group:
            if (any(abs(p["frame"]-i) <= 2*fps for i in anchors)
                    and any(abs(p["frame"]-i) <= fps for i in cues)):
                decisions[p["detection_row"]] = dict(role="goalkeeper", team=team, side=a["side"],
                    confidence=a["confidence"], reason=a["reason"])
            elif p["class"] == "goalkeeper":
                decisions[p["detection_row"]] = conflicting_role(p, group, fps) or dict(
                    role="goalkeeper", team="unknown", confidence="unknown",
                    reason="outside_support" if anchors else a["reason"])
    return decisions, [a for a,_ in candidates]


def context(meta, pilot):
    frames = observations(meta, pilot)
    goals = views(meta)
    fps = meta["output_fps"]
    # This contiguous recording is treated as one period. Run both stages separately per half.
    period = infer_ends(frames, goals, 0, meta["processed_frames"], fps)
    period["ball_motion_after_proximity"] = ball_direction(frames, 0, meta["processed_frames"], fps)
    decisions, evidence = assign(frames, goals, period, fps)
    return decisions, dict(period=period, views={str(i): g for i,g in goals.items()}, evidence=evidence,
                           roles_sha256=sha256(ROLES/"roles.csv"))
