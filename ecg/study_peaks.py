"""Check detection of the annotated subset of ECG-ID R peaks."""

import argparse
import json
from pathlib import Path

import numpy as np

from ecg.preprocess import SAMPLE_RATE, load_prepared, r_peaks


def audit(prepared, annotations):
    import wfdb

    records, signals = load_prepared(prepared)
    related = 0
    counts = []
    errors = []
    for record, signal in zip(records, signals):
        stem = annotations / Path(record["source_path"]).with_suffix("")
        if not stem.with_suffix(".atr").is_file():
            continue
        reference = wfdb.rdann(str(stem), "atr")
        beats = [int(sample) * SAMPLE_RATE / int(record["source_fs"])
                 for sample, symbol in zip(reference.sample, reference.symbol) if symbol == "N"]
        if not beats:
            raise ValueError("No annotated normal beats in the selected ECG-ID annotation")
        detected = r_peaks(signal).tolist()
        for beat in beats:
            if detected:
                nearest = min(detected, key=lambda value: abs(value - beat))
                error = abs(nearest - beat) / SAMPLE_RATE
                if error <= 0.050:
                    errors.append(error * 1000)
                    detected.remove(nearest)
        counts.append(len(beats))
        related += 1
    if not counts:
        raise ValueError("No ECG-ID annotation files matched the prepared signals")
    return {"records": related, "annotated_r_peaks": sum(counts), "matched_within_50_ms": len(errors),
            "median_absolute_error_ms": float(np.median(errors)) if errors else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.prepared, args.annotations), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
