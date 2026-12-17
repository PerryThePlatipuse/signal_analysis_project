"""Aggregate the verified final-study runs for the report and notebook."""

import json
from statistics import mean

from ecg.study_repeats import CONDITIONS


DATASETS = ("heartprint", "ptb-xl")
METRICS = ("top1", "eer", "far", "frr")
SEEDS = (42, 43, 44)


def load(path):
    return json.loads(path.read_text())


def spread(values):
    return {"mean": mean(values), "min": min(values), "max": max(values)}


def format_spread(item):
    return f"{item['mean']:.1%} [{item['min']:.1%}, {item['max']:.1%}]"


def summarize(root, split_seeds=SEEDS):
    repeats, differences, repeats_detail = [], [], []
    for dataset in DATASETS:
        repeat = root / "repeats" / dataset
        axes = {"split": [(seed, 42) for seed in split_seeds], "initialization": [(42, seed) for seed in split_seeds]}
        dataset_details = {}
        for axis, points in axes.items():
            methods = ("pca", "cnn", "cnn-aug") if axis == "split" else ("cnn", "cnn-aug")
            for condition in CONDITIONS:
                paired = []
                for split_seed, training_seed in points:
                    case = repeat / f"split-{split_seed}" / f"train-{training_seed}"
                    paired.append(load(case / "paired_top1.json")[condition])
                differences.append({"dataset": dataset, "axis": axis, "condition": condition, **spread(paired)})
                for method in methods:
                    cases = []
                    for split_seed, training_seed in points:
                        split = repeat / f"split-{split_seed}"
                        case = split / method if method == "pca" else split / f"train-{training_seed}" / method
                        doc = load(case / condition / "metrics.json")
                        if doc.get("query_noise") != CONDITIONS[condition]:
                            raise ValueError(f"{case} has mismatched perturbation")
                        payload = dict(dataset=dataset, split_seed=split_seed,
                                       train_seed=None if method == "pca" else training_seed,
                                       method=method, condition=condition, **doc["test"])
                        dataset_details[split_seed, payload["train_seed"], method, condition] = payload
                        cases.append(payload)
                    aggregates = {metric: spread([case[metric] for case in cases]) for metric in METRICS}
                    repeats.append({"dataset": dataset, "axis": axis, "method": method, "condition": condition,
                                    **{metric: format_spread(item) for metric, item in aggregates.items()},
                                    "numeric": aggregates})
        repeats_detail.extend(dataset_details.values())
    losses = [load(root / "learning" / f"loss-{seed}.json") for seed in split_seeds]
    angular_loss = []
    for head in ("linear", "cosine", "aam"):
        data = [item["results"][head]["test"] for item in losses]
        angular_loss.append({"head": head, **{metric: mean(d[metric] for d in data) for metric in METRICS}})
    operating_points = []
    for dataset in DATASETS:
        for method, row in load(root / f"{dataset}-audit.json").items():
            operating_points.append({"dataset": dataset, "method": method,
                                     "validation_far": row["all_pairs"]["val"]["far"],
                                     **row["all_pairs"]["test"]})
    return {"repeats": repeats, "paired_top1": differences, "repeat_details": repeats_detail,
            "angular_loss": angular_loss, "operating_points": operating_points}
