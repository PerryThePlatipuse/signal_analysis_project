"""Compare AAM, noise, window pooling and cross-session training and enrollment."""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from ecg.augment import perturb, query_rng
from ecg.neural import encode_signals, pool_window_embeddings, select_device
from ecg.preprocess import load_prepared, write_csv
from ecg.splits import indices
from ecg.study_features import window_inputs
from ecg.study_learning import SESSION_LOSS_WEIGHT, SESSION_TEMPERATURE, fit_supervised
from ecg.study_metrics import gallery_scores, score_summary, threshold_for


TARGET_FAR = 0.01
NOISE_SEED = 42
BATCH_SIZE = 32


def matched_enrollment(records, enrollment, queries):
    """Compare two recordings from S1 with one each from S1 and S2, querying S3."""
    grouped = defaultdict(lambda: defaultdict(list))
    for i in enrollment + queries:
        record = records[i]
        grouped[record["participant"]][int(record["session"])].append(i)
    first_only, multiple, later = [], [], []
    for sessions in grouped.values():
        if len(sessions[1]) < 2 or not sessions[2] or not sessions[3]:
            continue
        s1, s2, s3 = [
            sorted(sessions[session], key=lambda i: records[i]["record_id"])
            for session in (1, 2, 3)
        ]
        first_only.extend(s1[:2])
        multiple.extend((s1[0], s2[0]))
        later.extend(s3)
    return {"first_session": first_only, "two_sessions": multiple}, later


def evaluate_conditions(records, clean, conditions, roles):
    val = gallery_scores(records, clean, roles["val_enroll"], roles["val_query"])
    threshold = threshold_for(*val, far_target=TARGET_FAR)
    tests = {}
    for name, embeddings in conditions.items():
        test = gallery_scores(records, embeddings, roles["test_enroll"], roles["test_query"])
        tests[name] = score_summary(*test, threshold)
    return {"threshold_from_validation": threshold,
            "validation": score_summary(*val, threshold), "test": tests}


def evaluate_enrollment(records, clean, plans):
    results = {}
    for stage, (arms, queries) in plans.items():
        people = len({records[i]["participant"] for i in queries})
        if people < 2:
            return {"status": f"insufficient matched {stage} participants", "people": people}
    for arm in plans["val"][0]:
        scores = {stage: gallery_scores(records, clean, arms[arm], queries)
                  for stage, (arms, queries) in plans.items()}
        threshold = threshold_for(*scores["val"], far_target=TARGET_FAR)
        results[arm] = {"threshold_from_validation": threshold,
                        **{stage: score_summary(*pair, threshold) for stage, pair in scores.items()}}
    return results


def save_model(out, model, records, values, metadata):
    out.mkdir()
    torch.save({name: value.cpu() for name, value in model.state_dict().items()}, out / "model.pt")
    np.savez_compressed(out / "embeddings.npz", record_ids=[row["record_id"] for row in records],
                        embeddings=values)
    (out / "training.json").write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")


def run(prepared, out, epochs, seed, device):
    records, waveforms = load_prepared(prepared)
    dataset = records[0]["dataset"]
    roles = {role: indices(prepared, "unseen", records, role)
             for role in ("train", "val_enroll", "val_query", "test_enroll", "test_query")}
    participants = sorted({records[i]["participant"] for i in roles["train"]})
    labels = {person: i for i, person in enumerate(participants)}
    train = [(waveforms[i], labels[records[i]["participant"]]) for i in roles["train"]]
    sessions = [records[i]["session"] for i in roles["train"]]
    query = roles["test_query"]
    query_records = [records[i] for i in query]
    noise = {name: [perturb(waveforms[i], kind, 0.5, query_rng(records[i]["record_id"], NOISE_SEED))
                    for i in query]
             for name, kind in (("drift-50", "drift"), ("noise-50", "band-noise"))}
    manifest = {record["record_id"]: "excluded" for record in records}
    manifest.update({records[i]["record_id"]: role for role, picks in roles.items() for i in picks})
    rows, windows, offsets = window_inputs(records, waveforms, manifest, "fixed")
    noise_windows = {}
    for name, signals in noise.items():
        _, items, limits = window_inputs(query_records, signals, manifest, "fixed")
        noise_windows[name] = items, limits
    plans = {
        stage: matched_enrollment(records, roles[f"{stage}_enroll"], roles[f"{stage}_query"])
        for stage in ("val", "test")
    } if dataset == "heartprint" else {}
    out.mkdir(parents=True)
    write_csv(out / "fixed_windows.csv", rows)
    result = {
        "dataset": dataset, "seed": seed, "epochs": epochs, "device": str(device),
        "split_sha256": hashlib.sha256((prepared / "unseen.csv").read_bytes()).hexdigest(),
        "training_people": len(participants), "training_records": len(train),
        "target_far": TARGET_FAR, "noise_seed": NOISE_SEED,
        "cross_session_loss_weight": SESSION_LOSS_WEIGHT, "cross_session_temperature": SESSION_TEMPERATURE,
        "results": {},
    }
    training_ids = [records[i]["record_id"] for i in roles["train"]]
    training_metadata = dict(protocol="unseen", device=str(device), seed=seed, epochs=epochs,
                             batch_size=BATCH_SIZE, participants=participants, head="aam",
                             training_records=len(training_ids), training_record_ids=training_ids)

    def evaluate(name, clean, noisy_queries):
        conditions = {"clean": clean}
        for condition, query_values in noisy_queries.items():
            values = clean.copy()
            values[query] = query_values
            conditions[condition] = values
        result["results"][name] = evaluate_conditions(records, clean, conditions, roles)
        if plans:
            result["results"][name]["matched_enrollment"] = evaluate_enrollment(records, clean, plans)
        print(f"Evaluated {dataset}/{name}", flush=True)

    for name, augment, contrastive in (("aam", False, False), ("aam_aug", True, False),
                                      ("aam_aug_cross_session", True, True)):
        print(f"Training {dataset}/{name} on {len(train)} records", flush=True)
        model = fit_supervised(train, len(participants), device, epochs, seed, head="aam", augment=augment,
                               batch_size=BATCH_SIZE, sessions=sessions if contrastive else None)

        def encode(signals):
            return encode_signals(model, signals, device, BATCH_SIZE)

        clean = encode(waveforms)
        metadata = dict(training_metadata, augment=augment, cross_session=contrastive,
                        embedding_size=model.projection.out_features, fixed_window_pooling=False)
        save_model(out / name, model, records, clean, metadata)
        evaluate(name, clean, {kind: encode(signals) for kind, signals in noise.items()})
        if augment:
            window_name = f"{name}_windows"
            pooled = pool_window_embeddings(encode(windows), offsets)
            save_model(out / window_name, model, records, pooled, dict(metadata, fixed_window_pooling=True))
            evaluate(window_name, pooled,
                     {kind: pool_window_embeddings(encode(items), limits)
                      for kind, (items, limits) in noise_windows.items()})

    (out / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if args.out.exists():
        parser.error("--out must be a new directory")
    run(args.prepared, args.out, args.epochs, args.seed, select_device(args.device))


if __name__ == "__main__":
    main()
