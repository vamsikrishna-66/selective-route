"""Pick a classifier confidence cutoff and audit it on independent predictions."""
import argparse
import csv
import json
import math
from itertools import groupby
from operator import itemgetter
from statistics import NormalDist


def read_predictions(path, seen):
    records = []
    with open(path, newline="", encoding="utf-8-sig") as source:
        reader = csv.DictReader(source, strict=True)
        fields = {"id", "confidence", "prediction", "label", "segment"}
        if set(reader.fieldnames or []) != fields or len(reader.fieldnames) != len(fields):
            raise ValueError(f"{path}: expected columns {sorted(fields)}")
        for row in reader:
            if None in row or any(not (v or "").strip() for v in row.values()):
                raise ValueError(f"{path}:{reader.line_num}: missing or extra value")
            key = row["id"].strip()
            if key in seen:
                raise ValueError(f"{path}:{reader.line_num}: repeated ID {key}")
            seen.add(key)
            score = float(row["confidence"])
            if not 0 <= score <= 1:
                raise ValueError(f"{path}:{reader.line_num}: invalid confidence")
            records.append((score, row["prediction"] == row["label"], row["segment"]))
    if not records:
        raise ValueError(f"{path}: empty dataset")
    return records


def lower_bound(hits, size):
    """One-sided 95% Wilson lower confidence limit."""
    if not hits:
        return 0.0
    z = NormalDist().inv_cdf(.95)
    margin = z * math.sqrt(hits * (1 - hits / size) + z*z / 4)
    return (hits + z*z / 2 - margin) / (size + z*z)


def choose(rows, target):
    ordered = sorted(rows, key=itemgetter(0), reverse=True)
    hits = size = 0
    cutoff = None
    for score, tied in groupby(ordered, key=itemgetter(0)):
        for _, correct, _ in tied:
            size += 1
            hits += correct
        if lower_bound(hits, size) >= target:
            cutoff = score
    return cutoff


def audit(rows, cutoff):
    accepted = [correct for score, correct, _ in rows
                if cutoff is not None and score >= cutoff]
    size = len(accepted)
    hits = sum(accepted)
    return dict(total=len(rows), automatic=size, review=len(rows)-size,
                coverage=size/len(rows), errors=size-hits,
                accuracy=hits/size if size else None,
                lower95=lower_bound(hits, size) if size else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration")
    parser.add_argument("holdout")
    parser.add_argument("--target", type=float, default=.90)
    args = parser.parse_args()
    if not 0 < args.target < 1:
        parser.error("target must be between zero and one")
    seen = set()
    try:
        calibration = read_predictions(args.calibration, seen)
        holdout = read_predictions(args.holdout, seen)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    cutoff = choose(calibration, args.target)
    overall = audit(holdout, cutoff)
    segments = {}
    for name, rows in groupby(sorted(holdout, key=itemgetter(2)), key=itemgetter(2)):
        segments[name] = audit(list(rows), cutoff)
    passed = (overall["lower95"] or 0) >= args.target
    print(json.dumps(dict(target=args.target, cutoff=cutoff, passed=passed,
                          holdout=overall, segments=segments), indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
