"""Summarize explicit match traces or the visually reviewed local archive."""
import argparse
from collections import Counter
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Signed stake read from each finish.png, checked against the terminal log.
ARCHIVE = {
    "dino-cvl-live-TfGIzw": -4,
    "dino-live-order-3gZvvb": 4,
    "dino-location-live-dAjFvP": -4,
    "dino-sentinel-live-GeGOv5": 2,
    "dino-shang-live-c3L8q4": -4,
    "dino-tempo-opponent-live-EM6XAl": 2,
    "dino-tempo-opponent-ranked-PTUXCE": 1,
    "dino-tempo-ranked-hwELqM": 1,
    "dino-vision-live-PhPsB5": -2,
}
OUTCOMES = {"VICTORY": 1, "DEFEATED": -1, "DEFEAT": -1, "RETREATED": -1,
            "ESCAPED": -1, "TIE": 0, "DRAW": 0}


def summary(records):
    results = Counter()
    net = missing = 0
    for result, cubes in records:
        if result not in OUTCOMES:
            raise ValueError(f"Unconfirmed match outcome {result}")
        sign = OUTCOMES[result]
        results[sign] += 1
        if cubes is None:
            missing += 1
        elif type(cubes) is not int or (cubes > 0) - (cubes < 0) != sign:
            raise ValueError(f"Invalid signed cube change {cubes} for {result}")
        else:
            net += cubes
    total = sum(results.values())
    if not total:
        raise ValueError("No completed matches")
    balance = f"pending ({missing} missing)" if missing else f"{net:+d} ({net / total:+.2f}/match)"
    return (f"{results[1]}W {results[-1]}L {results[0]}D | "
            f"wins {results[1] / total:.1%} | cubes {balance}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="*", type=Path)
    args = parser.parse_args()
    records = {}
    if args.traces:
        for path in args.traces:
            path = path.resolve()
            if path in records:
                parser.error(f"Duplicate trace {path}")
            row = json.loads((path / "result.json").read_text())
            records[path] = row["result"], row["cube_delta"]
    else:
        for name, cubes in ARCHIVE.items():
            path = ROOT / "runs" / name
            last = (path / "console.log").read_text().strip().splitlines()[-1]
            if not (path / "finish.png").is_file() or not last.startswith("Match finished: "):
                parser.error(f"Missing match evidence in {path}")
            records[path] = last.removeprefix("Match finished: "), cubes
        print("Ranked-labeled subset", summary(v for p, v in records.items() if "-ranked-" in p.name))
    for path, (result, cubes) in records.items():
        print(path.name, result, cubes)
    print("All selected", summary(records.values()))


if __name__ == "__main__":
    main()
