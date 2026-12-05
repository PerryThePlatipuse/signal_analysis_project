"""Compare known and unseen encoders with the same gallery and training budget."""

import argparse
import json
from pathlib import Path

import numpy as np

from ecg.classical import features
from ecg.neural import encode_signals, select_device
from ecg.preprocess import load_prepared
from ecg.splits import indices
from ecg.study_features import fit_projection
from ecg.study_learning import fit_supervised
from ecg.study_metrics import gallery_scores, score_summary


def first_per_person(records, selection):
    refs = {}
    for i in sorted(selection, key=lambda i: (records[i]["session"], records[i]["record_id"])):
        refs.setdefault(records[i]["participant"], i)
    return refs


def audit(prepared, epochs, seed, device):
    records, waveforms = load_prepared(prepared)
    original_train = first_per_person(records, indices(prepared, "unseen", records, "train"))
    gallery = first_per_person(records, indices(prepared, "unseen", records, "test_enroll"))
    queries = indices(prepared, "unseen", records, "test_query")
    if len(original_train) < len(gallery):
        raise ValueError("Not enough disjoint training people for the matched comparison")
    replace = set(np.random.default_rng(seed).choice(sorted(original_train), len(gallery), replace=False))
    shared = [i for person, i in original_train.items() if person not in replace]
    samples = {"unseen": [original_train[person] for person in sorted(replace)], "known": list(gallery.values())}
    matrix = np.stack([features(waveform) for waveform in waveforms])
    results = {}
    for regime, replacement in samples.items():
        train = shared + replacement
        if set(train) & set(queries):
            raise ValueError("A test query leaked into training")
        # Exactly one training record per person. Keep class columns for shared people fixed.
        examples = [(waveforms[i], label) for label, i in enumerate(train)]
        model = fit_supervised(examples, len(train), device, epochs, seed)
        values = {"cnn": encode_signals(model, waveforms, device, 32), "pca": fit_projection(matrix, train)}
        results[regime] = {method: score_summary(*gallery_scores(records, vectors, list(gallery.values()), queries))
                           for method, vectors in values.items()}
    return {"training_people": len(original_train), "training_records_per_person": 1,
            "shared_training_people": len(shared), "epochs": epochs, "seed": seed, "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    print(json.dumps(audit(args.prepared, args.epochs, args.seed, select_device(args.device)),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
