"""All-pair verification and error analysis on the reference run."""

import argparse
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_curve

from ecg.evaluate import load_embeddings, score_gallery
from ecg.preprocess import read_csv
from ecg.splits import indices


def gallery_scores(records, values, enroll, queries, method="cnn"):
    people, scores = score_gallery(values, method, records, enroll, queries)
    identities = np.asarray([records[i]["participant"] for i in queries])
    return scores, identities[:, None] == np.asarray(people)[None, :]


def score_summary(scores, genuine, threshold=None):
    far, tpr, _ = roc_curve(genuine.ravel(), scores.ravel(), drop_intermediate=False)
    difference = far - (1 - tpr)
    crossing = int(np.searchsorted(difference, 0))
    fraction = -difference[crossing - 1] / (difference[crossing] - difference[crossing - 1])
    threshold_metrics = rates(scores, genuine, threshold) if threshold is not None else {}
    return {
        "gallery_people": scores.shape[1], "queries": scores.shape[0],
        "top1": float(genuine[np.arange(len(scores)), scores.argmax(axis=1)].mean()),
        "eer": float(far[crossing - 1] + fraction * (far[crossing] - far[crossing - 1])),
        "impostor_pairs": int((~genuine).sum()), **threshold_metrics,
    }


def rates(scores, genuine, threshold):
    accept = scores >= threshold
    return {"far": float(accept[~genuine].mean()), "frr": float((~accept[genuine]).mean())}


def threshold_for(scores, genuine, far_target=None):
    far, tpr, thresholds = roc_curve(genuine.ravel(), scores.ravel(), drop_intermediate=False)
    if far_target is None:
        index = int(np.argmin(np.abs(far - (1 - tpr))))
    else:
        index = int(np.flatnonzero(far <= far_target)[-1])
    threshold = thresholds[index]
    return float(threshold if np.isfinite(threshold) else np.nextafter(scores.max(), np.inf))


def protocol_scores(path, records, values):
    return {
        stage: gallery_scores(records, values, indices(path, "unseen", records, f"{stage}_enroll"),
                              indices(path, "unseen", records, f"{stage}_query"))
        for stage in ("val", "test")
    }


def all_pairs(path, records, values, target_far):
    sets = protocol_scores(path, records, values)
    threshold = threshold_for(*sets["val"], far_target=target_far)
    return {"threshold_from_validation": threshold,
            **{stage: score_summary(*pair, threshold) for stage, pair in sets.items()}}


def session_errors(path, records, values, dataset):
    enroll = indices(path, "unseen", records, "test_enroll")
    queries = indices(path, "unseen", records, "test_query")
    scores, genuine = gallery_scores(records, values, enroll, queries)
    correct = genuine[np.arange(len(scores)), scores.argmax(axis=1)]
    first = {records[i]["participant"]: records[i]["session"] for i in enroll}
    groups = defaultdict(list)
    for i, index in enumerate(queries):
        record = records[index]
        if dataset == "ptb-xl":
            days = (date.fromisoformat(record["session"]) - date.fromisoformat(first[record["participant"]])).days
            name = "1-30 days" if days <= 30 else "31-365 days" if days <= 365 else ">365 days"
        else:
            name = f"S{int(record['session'])}"
        groups[name].append((record["participant"], bool(correct[i])))

    def summary(data):
        return {"people": len({person for person, _ in data}), "queries": len(data),
                "top1": sum(ok for _, ok in data) / len(data)}

    result = {"groups": {name: summary(data) for name, data in groups.items()}}
    if dataset == "heartprint" and {"S2", "S3"} <= groups.keys():
        common = set.intersection(*({person for person, _ in groups[name]} for name in ("S2", "S3")))
        if common:
            result["matched_people"] = {name: summary([item for item in groups[name] if item[0] in common])
                                        for name in ("S2", "S3")}
    return result


def later_calibration(path, records, values):
    partitions = {role: indices(path, "known", records, role) for role in ("train", "known_val", "known_query")}
    by_person = defaultdict(lambda: defaultdict(list))
    for i in partitions["known_query"]:
        by_person[records[i]["participant"]][records[i]["session"]].append(i)
    common = {records[i]["participant"] for i in partitions["known_val"]
              if len(by_person[records[i]["participant"]]) >= 2}
    if len(common) < 2:
        return {"people": len(common), "status": "insufficient participants with three sessions"}

    enroll = [i for i in partitions["train"] if records[i]["participant"] in common]
    early = [i for i in partitions["known_val"] if records[i]["participant"] in common]
    middle, later = [], []
    for person in sorted(common):
        second, *rest = sorted(by_person[person].values(), key=lambda ids: records[ids[0]]["session"])
        middle.extend(second)
        later.extend(i for group in rest for i in group)
    assert not (set(early) & set(middle) or set(middle) & set(later))
    test = gallery_scores(records, values, enroll, later)
    result = {"people": len(common)}
    for name, queries in (("first_session", early), ("later_session", middle)):
        validation = gallery_scores(records, values, enroll, queries)
        threshold = threshold_for(*validation)
        result[name] = {"threshold": threshold, "validation": score_summary(*validation, threshold),
                        "test": score_summary(*test, threshold)}
    return result


def audit(prepared: Path, benchmark: Path, target_far: float):
    records = read_csv(prepared / "records.csv")
    dataset = records[0]["dataset"]
    result = {}
    for method in ("pca", "cnn"):
        unseen, _ = load_embeddings(benchmark / "unseen" / method, method, "unseen", records,
                                    indices(prepared, "unseen", records, "train"))
        known, _ = load_embeddings(benchmark / "known" / method, method, "known", records,
                                   indices(prepared, "known", records, "train"))
        result[method] = {"target_far": target_far, "all_pairs": all_pairs(prepared, records, unseen, target_far),
                          "session_errors": session_errors(prepared, records, unseen, dataset),
                          "later_calibration": later_calibration(prepared, records, known)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prepared", type=Path)
    parser.add_argument("benchmark", type=Path, help="directory with known and unseen model runs")
    parser.add_argument("--target-far", type=float, default=0.01)
    args = parser.parse_args()
    if not 0 < args.target_far < 1:
        parser.error("--target-far must be between 0 and 1")
    print(json.dumps(audit(args.prepared, args.benchmark, args.target_far), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
