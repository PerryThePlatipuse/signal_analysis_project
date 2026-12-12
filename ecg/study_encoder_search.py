"""Screen ECG window lengths and encoder variants on held-out participants."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from ecg.augment import perturb, query_rng
from ecg.evaluate import load_embeddings, normalize_embeddings
from ecg.neural import ENCODERS, encode_signals, fixed_window_bounds, pool_window_embeddings, select_device
from ecg.preprocess import SAMPLE_RATE, load_prepared, write_csv
from ecg.splits import indices
from ecg.study_learning import fit_supervised
from ecg.study_metrics import gallery_scores, score_summary, threshold_for
from ecg.study_session_quality import save_model


WINDOW_SECONDS = (1, 1.5, 2, 3, 4)
TARGET_FAR = 0.01
NOISE_SEED = 42
BATCH_SIZE = 32
TRAINING_VARIANTS = {
    "cnn": ("cnn", False),
    "cnn-crops": ("cnn", True),
    "resnet": ("resnet", False),
    "resnet-crops": ("resnet", True),
}


def window_vectors(encode, signals, seconds):
    windows, bounds = [], [0]
    for signal in signals:
        windows.extend(signal[start:stop] for start, stop in fixed_window_bounds(signal, seconds))
        bounds.append(len(windows))
    return pool_window_embeddings(encode(windows), bounds)


def score_inputs(records, roles, waveforms, noisy_queries, encode, seconds=None):
    def embeddings(signals):
        return encode(signals) if seconds is None else window_vectors(encode, signals, seconds)

    heldout = sorted(i for role, picks in roles.items() if role != "train" for i in picks)
    heldout_values = normalize_embeddings(embeddings([waveforms[i] for i in heldout]))
    values = np.zeros((len(records), heldout_values.shape[1]))
    values[heldout] = heldout_values
    pairs = {
        stage: gallery_scores(records, values, roles[f"{stage}_enroll"], roles[f"{stage}_query"])
        for stage in ("val", "test")
    }
    values[roles["test_query"]] = normalize_embeddings(embeddings(noisy_queries))
    pairs["noise"] = gallery_scores(records, values, roles["test_enroll"], roles["test_query"])
    return pairs


def evaluate_pairs(pairs):
    threshold = threshold_for(*pairs["val"], far_target=TARGET_FAR)
    return {"threshold_from_validation": threshold,
            **{stage: score_summary(*data, threshold) for stage, data in pairs.items()}}


def blend(whole, pooled, weight):
    result = {}
    for stage, (left, genuine) in whole.items():
        right, other = pooled[stage]
        if not np.array_equal(genuine, other):
            raise ValueError(f"{stage} gallery and query order differ")
        result[stage] = ((1 - weight) * left + weight * right, genuine)
    return result


def choose_on_validation(results):
    identity = min(results, key=lambda name: (-results[name]["val"]["top1"], results[name]["val"]["eer"]))
    verify = min(results, key=lambda name: (results[name]["val"]["frr"], results[name]["val"]["eer"]))
    return {"top1": identity, "frr": verify}


def load_inputs(prepared):
    records, waveforms = load_prepared(prepared)
    roles = {role: indices(prepared, "unseen", records, role)
             for role in ("train", "val_enroll", "val_query", "test_enroll", "test_query")}
    noise = [perturb(waveforms[i], "band-noise", 0.5, query_rng(records[i]["record_id"], NOISE_SEED))
             for i in roles["test_query"]]
    return records, waveforms, roles, noise


def write_window_manifest(path, records, waveforms, roles, widths, *, include_train=False):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("record_id", "split", "seconds", "start", "stop"))
        for role, indexes in roles.items():
            if role == "train" and not include_train:
                continue
            for index in indexes:
                record_id = records[index]["record_id"]
                for seconds in widths:
                    writer.writerows((record_id, role, seconds, start, stop)
                                     for start, stop in fixed_window_bounds(waveforms[index], seconds))


def evaluate_encoder(records, waveforms, roles, noise, encode, widths, weights):
    whole = score_inputs(records, roles, waveforms, noise, encode)
    rows = {"whole": evaluate_pairs(whole)}
    for seconds in widths:
        windows = score_inputs(records, roles, waveforms, noise, encode, seconds)
        rows[f"window_{seconds:g}s"] = evaluate_pairs(windows)
        for weight in weights:
            rows[f"blend_{seconds:g}s_{weight:g}"] = evaluate_pairs(blend(whole, windows, weight))
    return rows


def train_variant(records, waveforms, train, meta, variant, epochs, seed, device):
    backbone, use_crops = TRAINING_VARIANTS[variant]
    labels = {person: i for i, person in enumerate(meta["participants"])}
    examples = [(waveforms[i], labels[records[i]["participant"]]) for i in train]
    cross_session = meta.get("cross_session", False)
    sessions = [records[i]["session"] for i in train] if cross_session else None
    crop_samples = (round(1.5 * SAMPLE_RATE), 3 * SAMPLE_RATE) if use_crops else None
    crop_log = [] if use_crops else None
    torch.manual_seed(seed)
    initial = ENCODERS[backbone](len(labels), meta["embedding_size"])
    model = fit_supervised(examples, len(labels), device, epochs, seed, head="aam", augment=True,
                           initial=initial, sessions=sessions, batch_size=BATCH_SIZE,
                           crop_samples=crop_samples, crop_log=crop_log)
    metadata = dict(meta, backbone=backbone, seed=seed, epochs=epochs, batch_size=BATCH_SIZE,
                    device=str(device), fixed_window_pooling=False, crop_samples=crop_samples)
    return model, metadata, crop_log


def run(prepared, checkpoint, out, device, variant, epochs, seed):
    records, waveforms, roles, noise = load_inputs(prepared)
    _, meta = load_embeddings(checkpoint, "cnn", "unseen", records, roles["train"])
    crop_log = None
    if variant:
        print(f"Training {variant} on {device} ({len(roles['train'])} records)", flush=True)
        model, meta, crop_log = train_variant(records, waveforms, roles["train"], meta, variant, epochs, seed, device)
    else:
        model = ENCODERS[meta.get("backbone", "cnn")](len(meta["participants"]), meta["embedding_size"]).to(device)
        model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=device, weights_only=True))

    def encode(signals):
        return encode_signals(model, signals, device, meta["batch_size"])

    widths = (2, 3, 4) if variant else WINDOW_SECONDS
    weights = (0.5,) if variant else (0.25, 0.5, 0.75)
    results = evaluate_encoder(records, waveforms, roles, noise, encode, widths, weights)
    write_window_manifest(out.with_suffix(".windows.csv.gz"), records, waveforms, roles, widths)
    if variant:
        export = out.with_suffix("")
        save_model(export, model, records, encode(waveforms), meta)
        if crop_log:
            ids = [records[i]["record_id"] for i in roles["train"]]
            for row in crop_log:
                row["record_id"] = ids[row.pop("index")]
            write_csv(export / "train_crops.csv", crop_log)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train", choices=TRAINING_VARIANTS)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.out.exists() or (args.train and args.out.with_suffix("").exists()):
        parser.error("--out must be a new file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    device = select_device(args.device)
    results = run(args.prepared, args.checkpoint, args.out, device, args.train, args.epochs, args.seed)
    report = {
        "split_sha256": hashlib.sha256((args.prepared / "unseen.csv").read_bytes()).hexdigest(),
        "target_far": TARGET_FAR, "noise_seed": NOISE_SEED, "device": str(device),
        "training": dict(variant=args.train, epochs=args.epochs, seed=args.seed) if args.train else None,
        "selected_on_validation": choose_on_validation(results), "results": results,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
