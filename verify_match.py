"""Reconcile a one-match shot CSV with its pinned StatsBomb event file."""

import argparse
import csv
import math
from pathlib import Path

from prepare_data import load_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    args = parser.parse_args()
    with args.table.open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    match_ids = {row["match_id"] for row in rows}
    if len(match_ids) != 1:
        raise ValueError("Supply a CSV containing shots from one match")
    match_id = match_ids.pop()
    # Use the numeric provider codes to check the extractor's name-based filters.
    shots = [e for e in load_json(f"events/{match_id}.json") if e["type"]["id"] == 16]
    in_play = [e for e in shots if 1 <= e["period"] <= 4]
    eligible = [e for e in in_play if e["shot"]["type"]["id"] != 88]
    by_id = {row["shot_id"]: row for row in rows}
    if len(by_id) != len(rows) or len(rows) != len(eligible) or set(by_id) != {e["id"] for e in eligible}:
        raise ValueError("Raw and extracted shot IDs differ, or an ID is duplicated")
    goals = 0
    for event in eligible:
        row = by_id[event["id"]]
        shot = event["shot"]
        x, y = event["location"]
        goal = int(shot["outcome"]["id"] == 97)
        goals += goal
        if [float(row["x"]), float(row["y"])] != [x, y] or int(row["goal"]) != goal:
            raise ValueError(f"Shot location or goal mismatch for {event['id']}")
        xg = float(row["statsbomb_xg"]) if row["statsbomb_xg"] else None
        if xg != shot.get("statsbomb_xg"):
            raise ValueError(f"Provider xG mismatch for {event['id']}")
        dx = 120 - x
        dot = dx**2 + (36 - y) * (44 - y)
        cross = 8 * abs(dx)
        angle = math.atan2(cross, dot) if (cross or dot) else math.pi / 2
        if not (math.isclose(float(row["distance_to_goal"]), math.dist([x, y], [120, 40]))
                and math.isclose(float(row["shot_angle"]), angle, abs_tol=1e-12)):
            raise ValueError(f"Geometry mismatch for {event['id']}")
    print(f"Match {match_id}: {len(shots)} raw shots, {len(shots) - len(in_play)} outside periods 1-4, "
          f"{len(in_play) - len(eligible)} in-match penalties, {len(rows)} eligible shots, {goals} goals")
    for event in eligible[:3]:
        print(event["id"], event["location"], event["shot"]["outcome"]["name"], by_id[event["id"]]["goal"])


if __name__ == "__main__":
    main()
