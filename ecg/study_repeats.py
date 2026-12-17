"""Repeat the unseen benchmark across participant splits and training seeds."""

import json
from pathlib import Path


from ecg.classical import baseline
from ecg.evaluate import evaluate
from ecg.neural import train
from ecg.preprocess import read_csv
from ecg.splits import stage_split


CONDITIONS = {"clean": None, "drift-50": "drift", "noise-50": "band-noise"}


def paired_top1(reference: Path, augmented: Path) -> float:
    def outcomes(path):
        return {
            row["record_id"]: (row["participant"], row["participant"] == row["predicted"])
            for row in read_csv(path / "test_identification.csv")
        }

    left, right = outcomes(reference), outcomes(augmented)
    if {key: value[0] for key, value in left.items()} != {key: value[0] for key, value in right.items()}:
        raise ValueError("Augmentation comparison requires identical test queries")
    return sum(int(right[key][1]) - int(left[key][1]) for key in left) / len(left)


def repeat(prepared: Path, out: Path, split_seed: int, seeds: list[int], device: str, epochs: int):
    root = out / f"split-{split_seed}"
    split = stage_split(prepared, root / "prepared", split_seed)
    pca = root / "pca"
    baseline(split, "unseen", pca, 16)
    for condition, noise in CONDITIONS.items():
        evaluate(split, "unseen", "pca", pca / condition, pca, 10, 42, None,
                 noise, 0.5 if noise else None)
    for seed in seeds:
        dirs = {}
        for variant in ("cnn", "cnn-aug"):
            path = root / f"train-{seed}" / variant
            dirs[variant] = path
            train(split, "unseen", path, device, epochs, 32, seed, augment=variant == "cnn-aug")
            for condition, noise in CONDITIONS.items():
                evaluate(split, "unseen", "cnn", path / condition, path, 10, 42, None,
                         noise, 0.5 if noise else None)
        paired = {
            condition: paired_top1(dirs["cnn"] / condition, dirs["cnn-aug"] / condition)
            for condition in CONDITIONS
        }
        (root / f"train-{seed}" / "paired_top1.json").write_text(json.dumps(paired, indent=2) + "\n")
