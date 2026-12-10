"""Freeze the match split and cache StatsBomb Open Data from a single revision."""

import csv
import json
import math
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen

REVISION = "3bfbffe1de5750ebd47d770be0bb924a10cde54f"
BASE_URL = f"https://raw.githubusercontent.com/hudl/open-data/{REVISION}/data"
CACHE = Path("data") / REVISION
MANIFEST = Path("output/match_splits.csv")
# UEFA Euro and UEFA Women's Euro, including every season present at the pin.
EURO_IDS = {55, 53}
SPLIT_SEED = 4900


def load_json(relative_path):
    path = CACHE / relative_path
    if path.is_file():
        with path.open(encoding="utf-8") as source:
            return json.load(source)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        download = Path(temp) / "download.json"
        url = f"{BASE_URL}/{relative_path}"
        try:
            with urlopen(url, timeout=90) as response:
                download.write_bytes(response.read())
        except URLError as error:
            raise SystemExit(f"Could not download {url}: {error.reason}. "
                             f"Retry with internet access or put the pinned file at {path}.") from error
        with download.open(encoding="utf-8") as source:
            records = json.load(source)
        download.replace(path)
    return records


def main():
    matches = {}
    for entry in load_json("competitions.json"):
        competition_id, season_id = entry["competition_id"], entry["season_id"]
        for match in load_json(f"matches/{competition_id}/{season_id}.json"):
            match_id = match["match_id"]
            row = {
                "match_id": match_id, "competition_id": competition_id, "season_id": season_id,
                "competition": entry["competition_name"], "season": entry["season_name"],
                "split": "test" if competition_id in EURO_IDS else "train",
            }
            if match_id in matches and matches[match_id] != row:
                raise ValueError(f"Conflicting match metadata for {match_id}")
            matches[match_id] = row

    eligible = sorted(key for key, row in matches.items() if row["split"] == "train")
    calibration_ids = random.Random(SPLIT_SEED).sample(eligible, math.ceil(0.15 * len(eligible)))
    for match_id in calibration_ids:
        matches[match_id]["split"] = "calibration"
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=MANIFEST.parent) as temp:
        output = Path(temp) / MANIFEST.name
        with output.open("w", newline="", encoding="utf-8") as destination:
            writer = csv.DictWriter(destination, fieldnames=next(iter(matches.values())).keys(),
                                    lineterminator="\n")
            writer.writeheader()
            writer.writerows(matches[key] for key in sorted(matches))
        output.replace(MANIFEST)
    print(f"{MANIFEST}: {len(matches)} matches, {dict(Counter(r['split'] for r in matches.values()))}")


if __name__ == "__main__":
    main()
