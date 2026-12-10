"""Transfer a frozen encoder across datasets or from PTB-XL Lead I to Lead II."""

import argparse
import json
from pathlib import Path

from ecg.classical import encode_pca
from ecg.evaluate import load_embeddings
from ecg.neural import encode_checkpoint
from ecg.preprocess import load_prepared, prepare_signal, read_csv
from ecg.splits import indices
from ecg.study_metrics import gallery_scores, protocol_scores, score_summary, threshold_for


def reencode(run, method, signals, metadata):
    if method == "pca":
        return encode_pca(run / "pca.npz", signals)
    return encode_checkpoint(run / "model.pt", signals, metadata)


def source_model(prepared, run, method, records):
    train = indices(prepared, "unseen", records, "train")
    return load_embeddings(run, method, "unseen", records, train)


def lead_two(path, rows):
    import wfdb

    signals = []
    for row in rows:
        stem = path / Path(row["source_path"]).with_suffix("")
        waveform, metadata = wfdb.rdsamp(str(stem), channel_names=["II"])
        if waveform.shape[1] != 1:
            raise ValueError(f"No unique Lead II in {stem.name}")
        signals.append(prepare_signal(waveform[:, 0], int(metadata["fs"])))
    return signals


def compare_thresholds(source_val, target_pairs):
    source = threshold_for(*source_val, far_target=0.01)
    target = threshold_for(*target_pairs["val"], far_target=0.01)
    return {
        "source_threshold": source,
        "target_threshold": target,
        "target_val_at_target_threshold": score_summary(*target_pairs["val"], target),
        "target_test_at_source_threshold": score_summary(*target_pairs["test"], source),
        "target_test_at_target_threshold": score_summary(*target_pairs["test"], target),
    }


def audit(source, benchmark, target, lead_root):
    records = read_csv(source / "records.csv")
    destination, waveforms = load_prepared(target)
    if lead_root:
        if records[0]["dataset"] != "ptb-xl" or source.resolve() != target.resolve():
            raise ValueError("Cross-lead comparison expects the same PTB-XL prepared data")
        query_roles = {stage: indices(target, "unseen", destination, f"{stage}_query") for stage in ("val", "test")}
        alt = {stage: lead_two(lead_root, [destination[i] for i in ids]) for stage, ids in query_roles.items()}
    elif records[0]["dataset"] == destination[0]["dataset"]:
        raise ValueError("Cross-dataset comparison expects different datasets")

    results = {}
    for method in ("pca", "cnn"):
        run = benchmark / method
        values, metadata = source_model(source, run, method, records)
        source_val = protocol_scores(source, records, values)["val"]
        if lead_root:
            target_pairs = {}
            for stage, queries in query_roles.items():
                mixed = values.copy()
                mixed[queries] = reencode(run, method, alt[stage], metadata)
                enroll = indices(target, "unseen", destination, f"{stage}_enroll")
                target_pairs[stage] = gallery_scores(destination, mixed, enroll, queries)
        else:
            encoded = reencode(run, method, waveforms, metadata)
            target_pairs = protocol_scores(target, destination, encoded)
        results[method] = compare_thresholds(source_val, target_pairs)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("source_runs", type=Path, help="directory with fitted pca and cnn")
    parser.add_argument("target", type=Path)
    parser.add_argument("--ptb-xl-raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.source, args.source_runs, args.target, args.ptb_xl_raw),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
