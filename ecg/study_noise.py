"""Compare raw and post-filter stress on fixed Heartprint validation and test cohorts."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import sosfiltfilt

from ecg.augment import BANDPASS, NOISE_TYPES, perturb, query_rng
from ecg.preprocess import SAMPLE_RATE, load_prepared, prepare_signal, read_csv
from ecg.sources import list_records, ptb_metadata, ptb_rows, read_signal
from ecg.splits import indices
from ecg.study_metrics import gallery_scores, protocol_scores, score_summary, threshold_for
from ecg.study_transfer import reencode, source_model


def annotated_noise(prepared, raw_root, benchmark, augmented):
    records = read_csv(prepared / "records.csv")
    queries = indices(prepared, "unseen", records, "test_query")
    flags = ("baseline_drift", "static_noise", "burst_noise", "electrodes_problems")
    metadata = {row["ecg_id"]: row for row in ptb_rows(ptb_metadata(raw_root))}
    labeled = np.array([
        any(metadata[records[i]["record_id"].split(":")[-1]][flag].strip() for flag in flags)
        for i in queries
    ])
    jobs = {"pca": ("pca", benchmark / "pca"), "cnn": ("cnn", benchmark / "cnn"), "cnn_aug": ("cnn", augmented)}
    results = {}
    for name, (method, run) in jobs.items():
        values, _ = source_model(prepared, run, method, records)
        cohorts = protocol_scores(prepared, records, values)
        threshold = threshold_for(*cohorts["val"], far_target=0.01)
        scores, genuine = cohorts["test"]
        rows = {}
        for label, selection in (("has_noise_annotation", labeled), ("no_noise_annotation", ~labeled)):
            if selection.any():
                people = len({records[i]["participant"] for i, wanted in zip(queries, selection) if wanted})
                rows[label] = {"people": people, **score_summary(scores[selection], genuine[selection], threshold)}
        results[name] = rows
    return results


def audit(prepared, raw_root, benchmark, augmented):
    records, waveforms = load_prepared(prepared)
    if records[0]["dataset"] != "heartprint":
        raise ValueError("This controlled raw-noise study uses Heartprint at 250 Hz")
    enroll = indices(prepared, "unseen", records, "test_enroll")
    queries = indices(prepared, "unseen", records, "test_query")
    originals = {record.record_id: record for record in list_records("heartprint", raw_root)}
    raw_signals = []
    for i in queries:
        raw, rate = read_signal(originals[records[i]["record_id"]])
        if rate != SAMPLE_RATE or len(raw) != len(waveforms[i]):
            raise ValueError("Raw test record does not match prepared Heartprint data")
        raw_signals.append(raw - np.median(raw))
    removed = np.array([np.linalg.norm(x - sosfiltfilt(BANDPASS, x)) / np.linalg.norm(x)
                        for x in raw_signals])
    groups = np.array_split(np.argsort(removed), 3)

    conditions = {}
    for kind in NOISE_TYPES:
        for level in (0.25, 0.5):
            before, after = [], []
            for raw, i in zip(raw_signals, queries):
                key = records[i]["record_id"]
                before.append(prepare_signal(perturb(raw, kind, level, query_rng(key, 42)), SAMPLE_RATE))
                after.append(perturb(waveforms[i], kind, level, query_rng(key, 42)))
            conditions[f"{kind}-{level}"] = {"before_filter": before, "after_filter": after}

    jobs = {"pca": ("pca", benchmark / "pca"), "cnn": ("cnn", benchmark / "cnn"), "cnn_aug": ("cnn", augmented)}
    results = {}
    for name, (method, run) in jobs.items():
        values, metadata = source_model(prepared, run, method, records)
        cohorts = protocol_scores(prepared, records, values)
        threshold = threshold_for(*cohorts["val"], far_target=0.01)
        scores, genuine = cohorts["test"]
        quality = []
        for selection in groups:
            metrics = score_summary(scores[selection], genuine[selection], threshold)
            people = {records[queries[row]]["participant"] for row in selection}
            quality.append({"removed_fraction_range": [float(removed[selection].min()), float(removed[selection].max())],
                            "people": len(people), **metrics})
        noise_results = {}
        for noise, placements in conditions.items():
            noise_results[noise] = {}
            for placement, samples in placements.items():
                noisy = values.copy()
                noisy[queries] = reencode(run, method, samples, metadata)
                noise_results[noise][placement] = score_summary(
                    *gallery_scores(records, noisy, enroll, queries), threshold
                )
        results[name] = {"threshold": threshold, "clean": score_summary(scores, genuine, threshold),
                         "quality_tertiles": quality, "conditions": noise_results}
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("raw", type=Path)
    parser.add_argument("benchmark", type=Path)
    parser.add_argument("augmented_run", type=Path)
    args = parser.parse_args()
    dataset = read_csv(args.prepared / "records.csv")[0]["dataset"]
    analyze = annotated_noise if dataset == "ptb-xl" else audit
    print(json.dumps(analyze(args.prepared, args.raw, args.benchmark, args.augmented_run), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
