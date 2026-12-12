"""Evaluate adaptive score normalization with a training-only reference cohort."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ecg.evaluate import load_embeddings, normalize_embeddings
from ecg.neural import ENCODERS, encode_signals, select_device
from ecg.study_encoder_search import (
    NOISE_SEED, TARGET_FAR, blend, choose_on_validation, evaluate_pairs, load_inputs, window_vectors,
    write_window_manifest,
)


COHORT_SIZES = (10, 30, 60)
WINDOW_WIDTHS = (2, 3, 4)


def training_cohort(records, train):
    first = {}
    for i in train:
        person, session = records[i]["participant"], records[i]["session"]
        first[person] = min(session, first.get(person, session))
    return [i for i in train if records[i]["session"] == first[records[i]["participant"]]]


def templates(records, values, indexes):
    grouped = defaultdict(list)
    for i in indexes:
        grouped[records[i]["participant"]].append(i)
    people = sorted(grouped)
    return people, normalize_embeddings(np.stack([values[grouped[p]].mean(axis=0) for p in people]))


def cohort_stats(similarities, k):
    k = min(k, similarities.shape[1])
    nearest = np.partition(similarities, similarities.shape[1] - k, axis=1)[:, -k:]
    return nearest.mean(axis=1), nearest.std(axis=1).clip(min=1e-4)


def normalized_pairs(records, roles, values, noisy_values):
    _, cohort = templates(records, values, training_cohort(records, roles["train"]))
    result = {name: {} for name in ("raw", *COHORT_SIZES)}
    for stage in ("val", "test", "noise"):
        role = "test" if stage == "noise" else stage
        people, enroll = templates(records, values, roles[f"{role}_enroll"])
        probes = roles[f"{role}_query"]
        signal = noisy_values if stage == "noise" else values[probes]
        labels = np.asarray([records[i]["participant"] for i in probes])
        genuine = labels[:, None] == np.asarray(people)[None, :]
        raw = np.einsum("ik,jk->ij", signal, enroll)
        result["raw"][stage] = raw, genuine
        left = np.einsum("ik,jk->ij", signal, cohort)
        right = np.einsum("ik,jk->ij", enroll, cohort)
        for size in COHORT_SIZES:
            probe_mean, probe_std = cohort_stats(left, size)
            enroll_mean, enroll_std = cohort_stats(right, size)
            t_norm = (raw - probe_mean[:, None]) / probe_std[:, None]
            z_norm = (raw - enroll_mean[None, :]) / enroll_std[None, :]
            result[size][stage] = (t_norm + z_norm) / 2, genuine
    return result


def evaluate(prepared, checkpoint, device, manifest_path):
    records, waveforms, roles, noise = load_inputs(prepared)
    _, meta = load_embeddings(checkpoint, "cnn", "unseen", records, roles["train"])
    model = ENCODERS[meta.get("backbone", "cnn")](len(meta["participants"]), meta["embedding_size"]).to(device)
    model.load_state_dict(torch.load(checkpoint / "model.pt", map_location=device, weights_only=True))

    def encode(signals):
        return encode_signals(model, signals, device, meta["batch_size"])

    whole = normalized_pairs(records, roles, normalize_embeddings(encode(waveforms)),
                             normalize_embeddings(encode(noise)))
    scores = {f"{kind}_whole": evaluate_pairs(pairs) for kind, pairs in whole.items()}
    for seconds in WINDOW_WIDTHS:
        clean = normalize_embeddings(window_vectors(encode, waveforms, seconds))
        degraded = normalize_embeddings(window_vectors(encode, noise, seconds))
        windows = normalized_pairs(records, roles, clean, degraded)
        for kind, pairs in windows.items():
            scores[f"{kind}_window_{seconds}s"] = evaluate_pairs(pairs)
            scores[f"{kind}_blend_{seconds}s"] = evaluate_pairs(blend(whole[kind], pairs, 0.5))
    chosen = choose_on_validation({name: row for name, row in scores.items() if not name.startswith("raw_")})
    write_window_manifest(manifest_path, records, waveforms, roles, WINDOW_WIDTHS, include_train=True)
    return {
        "split_sha256": hashlib.sha256((prepared / "unseen.csv").read_bytes()).hexdigest(),
        "target_far": TARGET_FAR, "noise_seed": NOISE_SEED, "device": str(device),
        "selected_on_validation": chosen, "results": scores,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new file")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = evaluate(args.prepared, args.checkpoint, select_device(args.device),
                      args.out.with_suffix(".windows.csv.gz"))
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
