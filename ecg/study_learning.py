"""Controlled comparisons of angular loss, noise augmentation and SSL."""

import argparse
import copy
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ecg.augment import augment_training, perturb, query_rng
from ecg.neural import ECGEncoder, collate, encode_signals, select_device
from ecg.preprocess import SAMPLE_RATE, load_prepared
from ecg.splits import indices
from ecg.study_metrics import gallery_scores, protocol_scores, score_summary, threshold_for


EXTRA_NOISE = ("shift", "gain", "dropout")
SESSION_LOSS_WEIGHT = 0.25
SESSION_TEMPERATURE = 0.1


def extra_noise(signal, kind, rng):
    if kind == "gain":
        return (signal * rng.uniform(0.8, 1.2)).astype(np.float32)
    if kind == "dropout":
        value = signal.copy()
        width = round(SAMPLE_RATE * rng.uniform(0.1, 0.35))
        start = int(rng.integers(len(signal) - width + 1))
        value[start:start + width] = 0
        return value
    if kind == "shift":
        steps = int(rng.integers(1, round(0.08 * SAMPLE_RATE) + 1))
        zeros = np.zeros(steps, dtype=signal.dtype)
        return (np.r_[zeros, signal[:-steps]] if rng.random() < 0.5
                else np.r_[signal[steps:], zeros])
    raise ValueError(f"Unknown nuisance {kind}")


def angular_logits(vectors, weights, labels, margin):
    cosine = F.linear(F.normalize(vectors), F.normalize(weights))
    if margin == 0:
        return 30 * cosine
    target_column = labels[:, None]
    target = cosine.gather(1, target_column).clamp(-1 + 1e-6, 1 - 1e-6)
    with_margin = target * math.cos(margin) - torch.sqrt(1 - target.square()) * math.sin(margin)
    adjusted = torch.where(target > math.cos(math.pi - margin), with_margin,
                           target - math.sin(math.pi - margin) * margin)
    return 30 * cosine.scatter(1, target_column, adjusted)


def cross_session_candidates(examples, sessions):
    if len(examples) != len(sessions):
        raise ValueError("Every training example needs a session")
    grouped = defaultdict(lambda: defaultdict(list))
    for i, ((_, label), session) in enumerate(zip(examples, sessions)):
        grouped[label][session].append(i)
    if any(len(by_session) < 2 or not all(by_session) for by_session in grouped.values()):
        raise ValueError("Contrastive training needs two known sessions per training identity")
    return [
        [indices for other, indices in grouped[label].items() if other != session]
        for (_, label), session in zip(examples, sessions)
    ]


def cross_session_loss(left, right, labels):
    logits = F.normalize(left) @ F.normalize(right).T / SESSION_TEMPERATURE
    positions = torch.arange(len(labels), device=labels.device)
    same_id = labels[:, None] == labels[None, :]
    # Each diagonal entry pairs different sessions. Other same-ID pairs are excluded.
    ignore = same_id & (positions[:, None] != positions[None, :])
    logits = logits.masked_fill(ignore, -torch.inf)
    return (F.cross_entropy(logits, positions) + F.cross_entropy(logits.T, positions)) / 2


def fit_supervised(examples, classes, device, epochs, seed, *, head="linear", augment=False,
                   nuisance=None, initial=None, batch_size=32, sessions=None, crop_samples=None, crop_log=None):
    torch.manual_seed(seed)
    model = (ECGEncoder(classes) if initial is None else copy.deepcopy(initial)).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    noise_rng = np.random.default_rng(seed)
    extra_rng = np.random.default_rng(seed + 1)
    candidates = cross_session_candidates(examples, sessions) if sessions is not None else None
    pair_rng = np.random.default_rng(seed + 2)
    pair_noise_rng = np.random.default_rng(seed + 3)
    crop_rng = np.random.default_rng(seed + 4)
    pair_crop_rng = np.random.default_rng(seed + 5)

    def crop(signal, index, rng, role):
        if crop_samples is None:
            return signal
        width = min(len(signal), int(rng.integers(crop_samples[0], crop_samples[1] + 1)))
        start = int(rng.integers(len(signal) - width + 1))
        if crop_log is not None:
            crop_log.append(dict(epoch=epoch, index=index, role=role, start=start, stop=start + width))
        return signal[start:start + width]

    def batch_with_noise(batch_ids):
        waveforms = [(augment_training(x, noise_rng) if augment else x, y)
                     for x, y in (examples[i] for i in batch_ids)]
        if nuisance:
            waveforms = [(extra_noise(x, nuisance, extra_rng) if extra_rng.random() < 0.5 else x, y)
                         for x, y in waveforms]
        if crop_samples is not None:
            waveforms = [(crop(x, index, crop_rng, "anchor"), label)
                         for index, (x, label) in zip(batch_ids, waveforms)]
        if candidates is None:
            return collate(waveforms), None
        positives = []
        for index in batch_ids:
            other_session = candidates[index][pair_rng.integers(len(candidates[index]))]
            partner = other_session[pair_rng.integers(len(other_session))]
            signal, label = examples[partner]
            if augment:
                signal = augment_training(signal, pair_noise_rng)
            positives.append((crop(signal, partner, pair_crop_rng, "positive"), label))
        return collate(waveforms), collate(positives)[:2]

    loader = DataLoader(range(len(examples)), batch_size=batch_size, shuffle=True, collate_fn=batch_with_noise,
                        generator=torch.Generator().manual_seed(seed))
    for epoch in range(1, epochs + 1):
        for (signals, lengths, labels), positive in loader:
            signals, lengths, labels = signals.to(device), lengths.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            vectors = model.encode(signals, lengths)
            if head == "linear":
                logits = model.classifier(vectors)
            else:
                logits = angular_logits(vectors, model.classifier.weight, labels, 0.2 if head == "aam" else 0)
            loss = F.cross_entropy(logits, labels)
            if positive is not None:
                paired = model.encode(*(part.to(device) for part in positive))
                loss = loss + SESSION_LOSS_WEIGHT * cross_session_loss(vectors, paired, labels)
            loss.backward()
            optimizer.step()
        if epoch % 5 == 0 or epoch == epochs:
            print(f"Completed epoch {epoch}/{epochs}", flush=True)
    return model


def contrastive_loss(left, right, temperature=0.1):
    size = len(left)
    joined = F.normalize(torch.cat((left, right)))
    logits = joined @ joined.T / temperature
    positions = torch.arange(2 * size, device=left.device)
    return F.cross_entropy(logits.masked_fill(torch.eye(2 * size, device=left.device, dtype=torch.bool), -torch.inf),
                           (positions + size) % (2 * size))


def pretrain(waveforms, classes, device, epochs, seed):
    torch.manual_seed(seed)
    model = ECGEncoder(classes).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)

    def views(arrays):
        def view():
            return collate([(perturb(x, str(rng.choice(("drift", "band-noise"))),
                                     rng.uniform(0.1, 0.5), rng), 0) for x in arrays])[:2]

        return view(), view()

    loader = DataLoader(waveforms, batch_size=32, shuffle=True, collate_fn=views,
                        generator=torch.Generator().manual_seed(seed))
    for _ in range(epochs):
        for left, right in loader:
            if len(left[0]) < 2:
                continue
            optimizer.zero_grad(set_to_none=True)
            left, right = (model.encode(x.to(device), lengths.to(device)) for x, lengths in (left, right))
            contrastive_loss(left, right).backward()
            optimizer.step()
    return model


def report_variants(prepared, mode, epochs, seed, device):
    records, waveforms = load_prepared(prepared)
    train = indices(prepared, "unseen", records, "train")
    participants = sorted({records[i]["participant"] for i in train})
    labels = {person: i for i, person in enumerate(participants)}
    data = [(waveforms[i], labels[records[i]["participant"]]) for i in train]
    classes = len(participants)
    variants = {}

    def fit(name, training=data, count=epochs, **kwargs):
        print(f"Training {name}", flush=True)
        variants[name] = fit_supervised(training, classes, device, count, seed, **kwargs)

    if mode == "loss":
        for head in ("linear", "cosine", "aam"):
            fit(head, head=head)
    if mode == "ssl":
        fit("ce")
        print("Contrastive pretraining", flush=True)
        initial = pretrain([waveforms[i] for i in train], classes, device, epochs, seed)
        variants["ssl_frozen"] = initial
        short = max(1, epochs // 4)
        fit("ssl_tune", count=short, initial=initial)
        one_per_person = {}
        for signal, label in data:
            one_per_person.setdefault(label, (signal, label))
        few = list(one_per_person.values())
        fit("ce_one_label", training=few, count=short)
        fit("ssl_one_label", training=few, count=short, initial=initial)
    if mode == "augment":
        fit("original_augmentation", augment=True)
        for nuisance in EXTRA_NOISE:
            fit(f"plus_{nuisance}", augment=True, nuisance=nuisance)

    results = {}
    refs = indices(prepared, "unseen", records, "test_enroll")
    queries = indices(prepared, "unseen", records, "test_query")
    for name, model in variants.items():
        embeddings = encode_signals(model, waveforms, device, 32)
        cohorts = protocol_scores(prepared, records, embeddings)
        threshold = threshold_for(*cohorts["val"])
        row = {stage: score_summary(*scores, threshold) for stage, scores in cohorts.items()}
        if mode == "augment":
            for kind in EXTRA_NOISE:
                modified = [extra_noise(waveforms[i], kind, query_rng(records[i]["record_id"], 42)) for i in queries]
                noisy = embeddings.copy()
                noisy[queries] = encode_signals(model, modified, device, 32)
                row[kind] = score_summary(*gallery_scores(records, noisy, refs, queries), threshold)
        results[name] = row
    return {"seed": seed, "epochs": epochs, "training_records": len(data), "training_people": classes,
            "device": str(device), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("mode", choices=("loss", "ssl", "augment"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    result = report_variants(args.prepared, args.mode, args.epochs, args.seed, select_device(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
