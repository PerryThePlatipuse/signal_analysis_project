"""Handcrafted ablations and frozen CNN window representations."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.fft import dct
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ecg.classical import features, project_features, unit_rows
from ecg.neural import encode_checkpoint
from ecg.preprocess import SAMPLE_RATE, load_prepared, r_peaks, read_csv, write_csv
from ecg.splits import indices
from ecg.study_metrics import all_pairs


def fit_projection(matrix, train, dimensions=16):
    scaler = StandardScaler().fit(matrix[train])
    standardized = scaler.transform(matrix[train])
    pca = PCA(n_components=min(dimensions, len(train) - 1, matrix.shape[1]), svd_solver="full")
    pca.fit(standardized)
    return project_features(matrix, scaler.mean_, scaler.scale_, pca.mean_, pca.components_)


def haar_log_energy(signal, levels=5):
    approximation = signal.astype(np.float64, copy=False)
    energies = []
    for _ in range(levels):
        if len(approximation) % 2:
            approximation = np.r_[approximation, approximation[-1]]
        a, b = approximation[::2], approximation[1::2]
        detail = (a - b) / np.sqrt(2)
        energies.append(np.dot(detail, detail))
        approximation = (a + b) / np.sqrt(2)
    energies = np.r_[energies, np.dot(approximation, approximation)]
    return np.log1p(100 * energies / max(float(energies.sum()), 1e-12))


def window_bounds(signal, kind):
    if kind == "fixed":
        width, hop = 2 * SAMPLE_RATE, SAMPLE_RATE
        last = len(signal) - width
        starts = sorted(set(range(0, last + 1, hop)) | {last})
        return [(start, start + width) for start in starts]
    return [(max(0, peak - 75), min(len(signal), peak + 125)) for peak in r_peaks(signal)]


def window_embedding(records, waveforms, manifest, run, metadata, kind, output):
    rows, windows, spans = [], [], []
    for record, signal in zip(records, waveforms):
        bounds = window_bounds(signal, kind) if record["record_id"] in manifest else []
        if record["record_id"] in manifest and not bounds:
            raise ValueError(f"No {kind} windows in one of the manifested records")
        for start, stop in bounds:
            rows.append(dict(record_id=record["record_id"], split=manifest[record["record_id"]],
                             start=start, stop=stop))
            windows.append(signal[start:stop])
        spans.append(len(bounds))
    encoded = encode_checkpoint(run / "model.pt", windows, metadata)
    offsets = np.r_[0, np.cumsum(spans)]
    vectors = np.stack([
        encoded[start:stop].mean(axis=0) if start < stop else np.zeros(encoded.shape[1], dtype=encoded.dtype)
        for start, stop in zip(offsets[:-1], offsets[1:])
    ])
    write_csv(output / f"{kind}_windows.csv", rows)
    return unit_rows(vectors)


def audit(prepared, run, output):
    records, waveforms = load_prepared(prepared)
    train = indices(prepared, "unseen", records, "train")
    matrix = np.stack([features(signal) for signal in waveforms])
    # features: 8 PSD bands, 6 quantiles, 1 variation, 3 explicit RR, then autocorrelation.
    welch = matrix[:, :8]
    transforms = {
        "pca_full": matrix,
        "pca_without_rr": np.c_[matrix[:, :15], matrix[:, 18:]],
        "rr_only": matrix[:, 15:18],
        "welch_only": welch,
        "welch_cepstra": dct(welch, axis=1, norm="ortho")[:, :5],
        "haar": np.stack([haar_log_energy(signal) for signal in waveforms]),
    }
    results = {name: all_pairs(prepared, records, fit_projection(matrix, train), 0.01)
               for name, matrix in transforms.items()}
    if run:
        metadata = json.loads((run / "training.json").read_text())
        expected = sorted(records[i]["record_id"] for i in train)
        if metadata["protocol"] != "unseen" or sorted(metadata["training_record_ids"]) != expected:
            raise ValueError("Frozen CNN has a different training split")
        manifest = {row["record_id"]: row["split"] for row in read_csv(prepared / "unseen.csv")}
        vectors = encode_checkpoint(run / "model.pt", waveforms, metadata)
        results["cnn_full"] = all_pairs(prepared, records, vectors, 0.01)
        for kind in ("fixed", "r_centered"):
            vectors = window_embedding(records, waveforms, manifest, run, metadata, kind, output)
            results[f"cnn_{kind}"] = all_pairs(prepared, records, vectors, 0.01)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--cnn-run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = audit(args.prepared, args.cnn_run, args.out)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
