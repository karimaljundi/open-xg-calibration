"""Build the E3 shot table: event context (Arm A) plus StatsBomb 360 frame features (Arm B)."""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

from extract_shots import match_shots
from prepare_data import CACHE, MANIFEST, load_json

GOAL_X, LEFT_POST, RIGHT_POST = 120.0, (120.0, 36.0), (120.0, 44.0)
# Distance assigned when no outfield opponent is visible; the indicator carries the information.
NO_DEFENDER_DISTANCE = 40.0
CATEGORIES = {
    "body_part": {"Head": "head", "Right Foot": "foot", "Left Foot": "foot"},
    "shot_type": {"Open Play": "open_play", "Free Kick": "free_kick", "Corner": "corner"},
    "technique": {"Normal": "normal", "Volley": "volley", "Half Volley": "half_volley"},
    "play_pattern": {"Regular Play": "regular", "From Counter": "counter", "From Corner": "corner",
                     "From Free Kick": "free_kick", "From Throw In": "throw_in"},
}
SOURCE_KEYS = {"shot_type": "type"}


def coverage_matches(manifest):
    competitions = pd.DataFrame(load_json("competitions.json"))
    covered = competitions[competitions.match_available_360.notna()][["competition_id", "season_id"]]
    return manifest.merge(covered, on=["competition_id", "season_id"])


def in_triangle(p, a, b, c):
    """Point in the closed triangle abc (signs of the three edge cross products agree)."""
    def cross(o, u, v):
        return (u[0] - o[0]) * (v[1] - o[1]) - (u[1] - o[1]) * (v[0] - o[0])
    d1, d2, d3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    return not ((min(d1, d2, d3) < 0) and (max(d1, d2, d3) > 0))


def frame_features(shot_xy, frame):
    """Visible defenders in the shooting cone, nearest visible defender, keeper position."""
    usable = frame is not None and len(frame.get("visible_area") or []) >= 6  # >= 3 (x, y) vertices
    row = {"has_frame": int(frame is not None), "usable_frame": int(usable)}
    if not usable:
        return row
    # Reflect to the attacking side if a frame point lies beyond the goal line, as extract_shots does.
    sx, sy = shot_xy
    opponents = [p["location"] for p in frame["freeze_frame"] if not p["teammate"] and not p["keeper"]]
    keepers = [p["location"] for p in frame["freeze_frame"] if not p["teammate"] and p["keeper"]]
    distances = [math.hypot(x - sx, y - sy) for x, y in opponents]
    row["defenders_in_cone"] = sum(in_triangle((x, y), (sx, sy), LEFT_POST, RIGHT_POST)
                                   for x, y in opponents)
    row["defender_missing"] = int(not distances)
    row["nearest_defender"] = min(distances) if distances else NO_DEFENDER_DISTANCE
    row["keeper_missing"] = int(not keepers)
    if keepers:
        kx, ky = keepers[0]
        # Depth off the goal line and perpendicular offset from the shot-to-goal-centre line.
        dx, dy = GOAL_X - sx, 40.0 - sy
        length = math.hypot(dx, dy) or 1.0
        row["keeper_depth"] = GOAL_X - kx
        row["keeper_off_line"] = abs((kx - sx) * dy - (ky - sy) * dx) / length
    else:
        row["keeper_depth"] = row["keeper_off_line"] = 0.0
    row["visible_opponents"] = len(opponents)
    return row


def match_rows(match):
    events = load_json(f"events/{match['match_id']}.json")
    frames_path = CACHE / f"three-sixty/{match['match_id']}.json"
    frames = {}
    if frames_path.is_file():
        frames = {f["event_uuid"]: f for f in json.loads(frames_path.read_text(encoding="utf-8"))}
    by_id = {e["id"]: e for e in events}
    for base in match_shots(events, match):
        event = by_id[base["shot_id"]]
        shot = event["shot"]
        row = dict(base, match_file=int(frames_path.is_file()),
                   first_time=int(bool(shot.get("first_time"))),
                   under_pressure=int(bool(event.get("under_pressure"))))
        for name, mapping in CATEGORIES.items():
            source = event["play_pattern"] if name == "play_pattern" else shot[SOURCE_KEYS.get(name, name)]
            row[name] = mapping.get(source["name"], "other")
        row.update(frame_features(event["location"], frames.get(base["shot_id"])))
        yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("output/e3/shots_360.csv"))
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    matches = coverage_matches(manifest).astype({"match_id": str}).to_dict("records")
    rows = [row for match in matches for row in match_rows(match)]
    table = pd.DataFrame(rows)
    if table.shot_id.duplicated().any():
        raise ValueError("Duplicate shot UUID")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output, index=False)
    print(table.groupby("split").agg(matches=("match_id", "nunique"), match_files=("match_file", "sum"),
                                     shots=("shot_id", "size"), usable=("usable_frame", "sum"),
                                     goals=("goal", "sum")))


if __name__ == "__main__":
    main()
