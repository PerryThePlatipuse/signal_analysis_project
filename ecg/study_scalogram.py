"""Compare a Morlet scalogram CNN with a raw-waveform CNN on the same split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import fftconvolve
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ecg.neural import select_device
from ecg.preprocess import SAMPLE_RATE, load_prepared
from ecg.splits import indices
from ecg.study_metrics import all_pairs
from ecg.study_transfer import source_model


def scalogram(signal):
    rows = []
    for frequency in np.geomspace(2, 40, 16):
        scale = SAMPLE_RATE * 6 / (2 * np.pi * frequency)
        time = np.arange(-int(4 * scale), int(4 * scale) + 1) / scale
        wavelet = np.exp(6j * time - time ** 2 / 2) / np.sqrt(scale)
        response = fftconvolve(signal, wavelet, mode="same")
        rows.append(np.log1p(np.abs(response[::5]) ** 2))
    return np.asarray(rows, dtype=np.float32)


class ScalogramEncoder(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, (3, 15), stride=2, padding=(1, 7)), nn.ReLU(),
            nn.Conv2d(16, 32, (3, 11), stride=2, padding=(1, 5)), nn.ReLU(),
            nn.Conv2d(32, 64, (3, 9), stride=2, padding=(1, 4)), nn.ReLU(),
        )
        self.projection = nn.Linear(128, 64)
        self.classifier = nn.Linear(64, classes)

    def encode(self, data):
        values = self.layers(data)
        summary = torch.cat((values.mean(dim=(2, 3)), values.amax(dim=(2, 3))), dim=1)
        return self.projection(summary)


def compare(prepared, raw_run, epochs, seed, device):
    records, waveforms = load_prepared(prepared)
    if len({len(waveform) for waveform in waveforms}) != 1:
        raise ValueError("This scalogram comparison uses equal-duration Heartprint recordings")
    training = indices(prepared, "unseen", records, "train")
    labels = {p: i for i, p in enumerate(sorted({records[j]["participant"] for j in training}))}
    values = np.stack([scalogram(waveform) for waveform in waveforms])
    sample = values[training]
    means = sample.mean(axis=(0, 2), keepdims=True)
    scales = sample.std(axis=(0, 2), keepdims=True)
    x = torch.from_numpy((values - means) / np.maximum(scales, 1e-6)).unsqueeze(1)
    y = torch.tensor([labels[records[j]["participant"]] for j in training])
    torch.manual_seed(seed)
    model = ScalogramEncoder(len(labels)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batches = DataLoader(TensorDataset(x[training], y), batch_size=32, shuffle=True,
                         generator=torch.Generator().manual_seed(seed))
    for epoch in range(epochs):
        for inputs, targets in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = model.classifier(model.encode(inputs.to(device)))
            F.cross_entropy(logits, targets.to(device)).backward()
            optimizer.step()
        if (epoch + 1) % 5 == 0:
            print(f"Finished scalogram epoch {epoch + 1}", flush=True)
    model.eval()
    with torch.inference_mode():
        encoded = np.concatenate([F.normalize(model.encode(batch.to(device))).cpu().numpy()
                                  for batch in x.split(32)])
    raw, metadata = source_model(prepared, raw_run, "cnn", records)
    if metadata["epochs"] != epochs or metadata["seed"] != seed or metadata["augment"]:
        raise ValueError("Use the plain waveform CNN with a matching epoch count and seed")
    return {"epochs": epochs, "seed": seed, "training_records": len(training),
            "cwt_2d": all_pairs(prepared, records, encoded, 0.01),
            "waveform_1d": all_pairs(prepared, records, raw, 0.01)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("waveform_run", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    result = compare(args.prepared, args.waveform_run, args.epochs, args.seed, select_device(args.device))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
