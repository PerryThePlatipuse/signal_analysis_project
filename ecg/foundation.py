"""Frozen ECG encoders and supervised projections used in the foundation study."""

import hashlib
import json
import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch import nn

from ecg.augment import perturb, query_rng
from ecg.cnn_study import selected_metrics
from ecg.evaluate import normalize_embeddings
from ecg.neural import encode_signals, fixed_window_bounds, pool_window_embeddings
from ecg.preprocess import SAMPLE_RATE
from ecg.study_encoder_search import choose_on_validation, evaluate_pairs, load_inputs, write_window_manifest
from ecg.study_learning import fit_supervised
from ecg.study_score_norm import normalized_pairs


FOUNDER_SHA = "f863a38897fb49a27fec7e44008ea3c7bdbd29c77fa4a02ecbb8c56df4f37603"
SUPPORTED_DATASETS = {"ecgfounder": ("heartprint", "ptb-xl"), "hubert-ecg-small": ("heartprint",)}
WINDOW_SECONDS = {"ecgfounder": 10, "hubert-ecg-small": 5}


class AAMProjection(nn.Module):
    def __init__(self, feature_dim, classes):
        super().__init__()
        self.projection = nn.Linear(feature_dim, 64)
        self.classifier = nn.Linear(64, classes)

    def encode(self, vectors, lengths):
        return self.projection(vectors)


def load_ecgfounder(checkpoint):
    with checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != FOUNDER_SHA:
            raise ValueError(f"Unexpected ECGFounder checkpoint checksum: {checkpoint}")
    path = Path(__file__).resolve().parents[1] / "live demo/vendor/ecgfounder/net1d.py"
    spec = spec_from_file_location("ecgfounder_net1d", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    safe_types = [
        np.dtype, (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
        type(np.dtype("float64")), type(np.dtype("float32")), type(np.dtype("int64")),
    ]
    with torch.serialization.safe_globals(safe_types):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    model = module.Net1D(
        in_channels=1, base_filters=64, ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4], kernel_size=16, stride=2, groups_width=16,
        n_classes=state["dense.weight"].shape[0], use_bn=False, use_do=False, return_features=True,
    )
    model.load_state_dict(state)
    return model


def load_hubert(directory):
    from safetensors.torch import load_file
    # HuBERT consumes ECG tensors here. The optional audio extension is not needed.
    hide_audio = "torchaudio" not in sys.modules
    if hide_audio:
        sys.modules["torchaudio"] = None
    try:
        from transformers import HubertConfig, HubertModel
    finally:
        if hide_audio:
            del sys.modules["torchaudio"]

    config = HubertConfig.from_json_file(directory / "config.json")
    config._attn_implementation = "eager"
    config.apply_spec_augment = False
    model = HubertModel(config)
    state = load_file(str(directory / "model.safetensors"), device="cpu")
    model.load_state_dict({key: value for key, value in state.items()
                           if not key.startswith(("final_proj.", "label_embedding."))})
    return model


def adapt_windows(batch, name):
    if name == "ecgfounder":
        values = resample_poly(batch, 2, 1, axis=1)
        sos = butter(2, (1, 30), btype="bandpass", fs=500, output="sos")
        values = sosfiltfilt(sos, values, axis=1)
        values -= values.mean(axis=1, keepdims=True)
        values /= values.std(axis=1, keepdims=True).clip(min=1e-8)
    else:
        values = resample_poly(batch, 2, 5, axis=1)
        values -= values.min(axis=1, keepdims=True)
        values = 2 * values / values.max(axis=1, keepdims=True).clip(min=1e-8) - 1
    return np.ascontiguousarray(values, dtype=np.float32)


@torch.inference_mode()
def extract(waveforms, model, name, device, batch_size):
    seconds = WINDOW_SECONDS[name]
    windows, bounds = [], [0]
    for signal in waveforms:
        cuts = [signal[start:stop] for start, stop in fixed_window_bounds(signal, seconds)]
        width = round(seconds * SAMPLE_RATE)
        windows.extend(np.pad(x, (0, width - len(x)), mode="edge") if len(x) < width else x for x in cuts)
        bounds.append(len(windows))

    batches = {}
    for start in range(0, len(windows), batch_size):
        batch = np.stack(windows[start:start + batch_size])
        inputs = torch.from_numpy(adapt_windows(batch, name)).to(device)
        if name == "ecgfounder":
            _, features = model(inputs.unsqueeze(1))
            layers = {"last": features}
        else:
            output = model(inputs, output_hidden_states=True)
            layers = {"last": output.last_hidden_state.mean(dim=1),
                      "layer4": output.hidden_states[4].mean(dim=1)}
        for layer, vectors in layers.items():
            batch_vectors = torch.nn.functional.normalize(vectors.float(), dim=1).cpu().numpy()
            batches.setdefault(layer, []).append(batch_vectors)
    result = {layer: normalize_embeddings(pool_window_embeddings(np.concatenate(values), bounds))
              for layer, values in batches.items()}
    for layer, values in result.items():
        if not np.isfinite(values).all():
            raise ValueError(f"{name}/{layer}: non-finite embeddings")
    return result


def project(clean, noisy, augmented, records, train, device, epochs, seed):
    indexes = train if augmented is None else train + train
    training = clean[train] if augmented is None else np.concatenate((clean[train], augmented[train]))
    mean = training.mean(axis=0)
    training = normalize_embeddings(training - mean).astype(np.float32)
    people = sorted({records[i]["participant"] for i in train})
    labels = {person: i for i, person in enumerate(people)}
    examples = [(value, labels[records[i]["participant"]]) for value, i in zip(training, indexes)]
    sessions = [records[i]["session"] for i in indexes] if records[0]["dataset"] == "heartprint" else None
    torch.manual_seed(seed)
    initial = AAMProjection(clean.shape[1], len(people))
    model = fit_supervised(examples, len(people), device, epochs, seed, head="aam", initial=initial,
                           sessions=sessions, batch_size=64)
    return [normalize_embeddings(encode_signals(model, normalize_embeddings(values - mean).astype(np.float32),
                                                device, 64)) for values in (clean, noisy)]


def scoring_options(clean, noisy, records, roles):
    rows = {}
    for transform in ("unit", "train_centered"):
        if transform == "train_centered":
            mean = clean[roles["train"]].mean(axis=0)
            clean = normalize_embeddings(clean - mean)
            noisy = normalize_embeddings(noisy - mean)
        for cohort, pairs in normalized_pairs(records, roles, clean, noisy).items():
            suffix = "cosine" if cohort == "raw" else f"asnorm{cohort}"
            rows[f"{transform}_{suffix}"] = evaluate_pairs(pairs)
    return rows


def run_foundation(name, checkpoint, splits, output, device, *, epochs=40, batch_size=48, seed=42):
    """Fit one backbone's projections across the participant splits of one dataset."""
    checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
    first = next(iter(splits.values()))
    records, waveforms, _, _ = load_inputs(first)
    dataset = records[0]["dataset"]
    if dataset not in SUPPORTED_DATASETS[name]:
        raise ValueError(f"{name} was not used to benchmark {dataset}")

    loader = load_ecgfounder if name == "ecgfounder" else load_hubert
    model = loader(checkpoint).eval().to(device)
    print(f"{name} / {dataset}: encoding recordings", flush=True)
    clean = extract(waveforms, model, name, device, batch_size)
    views = []
    for record, signal in zip(records, waveforms):
        rng = query_rng(record["record_id"], seed + 100)
        views.append(perturb(signal, "band-noise", rng.uniform(0.2, 0.5), rng))
    augmented = extract(views, model, name, device, batch_size)

    rows = []
    for split_seed, prepared in splits.items():
        split_records, split_signals, roles, noise = load_inputs(prepared)
        if split_records != records or (prepared/"signals.npz").resolve() != (first/"signals.npz").resolve():
            raise ValueError("Foundation splits must contain the same prepared recordings")
        noisy = extract(noise, model, name, device, batch_size)
        location = output / f"split-{split_seed}"
        location.mkdir(parents=True, exist_ok=True)
        write_window_manifest(location / "windows.csv.gz", records, split_signals, roles,
                              (WINDOW_SECONDS[name],), include_train=True)

        comparisons = {"Frozen": {}, "AAM, clean": {}, "AAM, noise training": {}}
        for layer, vectors in clean.items():
            variants = {"Frozen": (vectors, noisy[layer])}
            for variant, training_noise in (("AAM, clean", None),
                                            ("AAM, noise training", augmented[layer])):
                print(f"{name} / split {split_seed} / {layer} / {variant}", flush=True)
                variants[variant] = project(vectors, noisy[layer], training_noise, records, roles["train"],
                                            device, epochs, seed)
            for variant, (left, right) in variants.items():
                scores = scoring_options(left, right, records, roles)
                comparisons[variant].update({f"{layer}_{key}": score for key, score in scores.items()})
        for variant, scores in comparisons.items():
            selected = choose_on_validation(scores)
            report = {"selected_on_validation": selected, "results": scores}
            (location / f"{variant}.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            rows.append(dict(dataset=dataset, split_seed=split_seed, model=name, method=variant,
                             **selected_metrics(scores, selected)))
    return rows
