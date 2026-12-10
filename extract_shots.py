"""Extract non-penalty shots from nested StatsBomb Open Data events."""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from prepare_data import MANIFEST, load_json

COLUMNS = (
    "match_id", "shot_id", "competition", "season", "split", "x", "y",
    "distance_to_goal", "shot_angle", "goal", "statsbomb_xg",
)


def shot_geometry(x, y):
    """Return distance in StatsBomb pitch units and goal opening in radians."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"Non-finite shot location: {(x, y)}")
    # Reflect across the goal line for bearings only. The unsigned opening
    # is identical on either side, including for slightly out-of-bounds shots.
    dx = abs(120 - x)
    distance = math.hypot(dx, 40 - y)
    # Difference of the bearings to the two posts. At a post, atan2(0, 0)
    # gives the limiting bearing for a perpendicular approach from the field.
    angle = math.atan2(44 - y, dx) - math.atan2(36 - y, dx)
    return distance, angle


def match_shots(events, match):
    for event in events:
        if event["type"]["name"] != "Shot" or event["period"] not in (1, 2, 3, 4):
            continue
        shot = event["shot"]
        if shot["type"]["name"] == "Penalty":
            continue
        x, y = event["location"]
        distance, angle = shot_geometry(x, y)
        yield {
            "match_id": match["match_id"], "shot_id": event["id"],
            "competition": match["competition"], "season": match["season"],
            "split": match["split"], "x": x, "y": y,
            "distance_to_goal": distance, "shot_angle": angle,
            "goal": int(shot["outcome"]["name"] == "Goal"),
            "statsbomb_xg": shot.get("statsbomb_xg"),
        }


def select_matches(manifest, match_id, sample, all_splits, seed, split="train"):
    with manifest.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        required = {"match_id", "competition", "season", "split"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Split manifest is missing columns: {sorted(missing)}")
        matches = sorted(reader, key=lambda row: int(row["match_id"]))
    if len({int(row["match_id"]) for row in matches}) != len(matches):
        raise ValueError("Duplicate match ID in the split manifest")
    if match_id is not None:
        matches = [row for row in matches if int(row["match_id"]) == match_id]
    elif not all_splits:
        matches = [row for row in matches if row["split"] == split]
    if sample is not None:
        if not 1 <= sample <= len(matches):
            raise ValueError(f"Sample size must be between 1 and {len(matches)}")
        matches = random.Random(seed).sample(matches, sample)
    if not matches:
        raise ValueError("No matches selected from the split manifest")
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--events-dir", type=Path,
                        help="Read local pinned <match_id>.json files instead of the download cache")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--match-id", type=int)
    group.add_argument("--sample", type=int, help="Sample whole train matches")
    group.add_argument("--split", choices=("train", "calibration", "test"), default="train")
    group.add_argument("--all-splits", action="store_true", help="Extract the entire manifest")
    parser.add_argument("--seed", type=int, default=4900)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    matches = select_matches(args.manifest, args.match_id, args.sample, args.all_splits,
                             args.seed, args.split)

    seen = set()
    goals = 0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temporary_dir:
        temporary_path = Path(temporary_dir) / "shots.csv"
        with temporary_path.open("w", encoding="utf-8", newline="") as destination:
            writer = csv.DictWriter(destination, fieldnames=COLUMNS)
            writer.writeheader()
            for match in matches:
                filename = match["match_id"] + ".json"
                if args.events_dir is None:
                    events = load_json(f"events/{filename}")
                else:
                    with (args.events_dir / filename).open(encoding="utf-8") as source:
                        events = json.load(source)
                for shot in match_shots(events, match):
                    shot_id = shot["shot_id"]
                    if not shot_id or shot_id in seen:
                        raise ValueError(f"Missing or duplicate shot ID in {filename}: {shot_id}")
                    seen.add(shot_id)
                    writer.writerow(shot)
                    goals += shot["goal"]
        temporary_path.replace(args.output)
    print(f"{len(matches)} matches, {len(seen)} eligible shots, {goals} goals -> {args.output}")


if __name__ == "__main__":
    main()
