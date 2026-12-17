"""Buffer serial ECG samples, score a local recording, or replay a public benchmark."""

import json
import os
import select
import time

import numpy as np

from ecg.classical import unit_rows
from ecg.preprocess import SAMPLE_RATE, load_prepared, prepare_signal, r_peaks
from ecg.splits import indices
from ecg.study_metrics import protocol_scores, score_summary, threshold_for
from ecg.study_transfer import reencode, source_model


def serial_samples(port, baud, count, timeout):
    if os.name != "posix":
        raise OSError("Direct serial capture supports macOS and Linux. Score a text recording on Windows.")
    import termios
    import tty

    speed = getattr(termios, f"B{baud}", None)
    if speed is None:
        raise ValueError(f"Unsupported baud rate on this host: {baud}")
    fd = os.open(port, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        original = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            settings = termios.tcgetattr(fd)
            settings[4] = settings[5] = speed
            termios.tcsetattr(fd, termios.TCSANOW, settings)
            termios.tcflush(fd, termios.TCIFLUSH)
            return read_samples(fd, count, timeout)
        finally:
            termios.tcsetattr(fd, termios.TCSANOW, original)
    finally:
        os.close(fd)


def read_samples(fd, count, timeout):
    values, buffer = [], bytearray()
    deadline = time.monotonic() + timeout
    while len(values) < count:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([fd], [], [], remaining)[0]:
            raise TimeoutError(f"Received {len(values)}/{count} ECG samples before timeout")
        chunk = os.read(fd, 4096)
        if not chunk:
            raise OSError("Serial connection closed")
        buffer.extend(chunk)
        while b"\n" in buffer and len(values) < count:
            line, _, tail = buffer.partition(b"\n")
            buffer = bytearray(tail)
            try:
                value = float(line.strip())
            except ValueError as exc:
                raise ValueError("Serial stream must contain one numeric ECG sample per line") from exc
            if not np.isfinite(value):
                raise ValueError("Serial sample must be finite")
            values.append(value)
        if len(values) < count and len(buffer) > 256:
            raise ValueError("Serial stream is missing a line terminator")
    return np.asarray(values)


def quality_checked(signal, rate):
    prepared = prepare_signal(signal, rate)
    peaks = r_peaks(prepared)
    if len(peaks) < 3 or np.mean((np.diff(peaks) >= 70) & (np.diff(peaks) <= 500)) < 0.6:
        raise ValueError("Too few consistent ECG beats. Check contact and repeat the recording.")
    return prepared


def read_gallery(root, rate):
    people, paths, signals = [], [], []
    for folder in sorted(path for path in root.iterdir() if path.is_dir()):
        recordings = sorted(folder.glob("*.txt"))
        for path in recordings:
            paths.append(path)
            people.append(folder.name)
            signals.append(quality_checked(np.loadtxt(path, ndmin=1), rate))
    if len(set(people)) < 2:
        raise ValueError("Provide text recordings in folders for at least two enrolled people")
    return np.asarray(people), paths, signals


def encoder_arguments(run):
    if (run / "training.json").is_file():
        return "cnn", json.loads((run / "training.json").read_text())
    return "pca", {}


def templates(root, rate, run):
    identities, paths, signals = read_gallery(root, rate)
    values = encode_run(run, signals)
    people = sorted(set(identities))
    vectors = unit_rows(np.stack([values[identities == person].mean(axis=0) for person in people]))
    return people, paths, vectors


def encode_run(run, signals):
    method, metadata = encoder_arguments(run)
    return reencode(run, method, signals, metadata)


def distinct_recordings(gallery, queries):
    enrolled = {path.read_bytes() for path in gallery}
    if any(path.read_bytes() in enrolled for path in queries):
        raise ValueError("An enrollment recording was reused as a query")


def calibration(gallery, query_dir, rate, run, target_far):
    people, paths, enrollment = templates(gallery, rate, run)
    ids, queries, signals = read_gallery(query_dir, rate)
    if not set(ids) <= set(people):
        raise ValueError("Calibration query folders must match enrolled aliases")
    distinct_recordings(paths, queries)
    scores = encode_run(run, signals) @ enrollment.T
    genuine = ids[:, None] == np.array(people)[None, :]
    threshold = threshold_for(scores, genuine, far_target=target_far)
    return {"threshold": threshold, "target_far": target_far, **score_summary(scores, genuine, threshold)}


def plot_trial(raw, signal, rate, result, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 1, figsize=(9, 4), sharex=True, layout="constrained")
    axes[0].plot(np.arange(len(raw)) / rate, raw, linewidth=0.8, color="#53657c")
    axes[0].set_ylabel("Raw units")
    axes[1].plot(np.arange(len(signal)) / SAMPLE_RATE, signal, linewidth=0.8, color="#147d7a")
    axes[1].set(xlabel="Time (s)", ylabel="Filtered (RMS units)")
    fig.suptitle(f"{result['decision'].capitalize()}   Score {result['score']:.3f}   Threshold {result['threshold']:.3f}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def score_trial(gallery, query, claim, rate, run, threshold, plot=None):
    people, paths, enrollment = templates(gallery, rate, run)
    if claim not in people:
        raise ValueError("The claimed alias is not enrolled")
    distinct_recordings(paths, [query])
    try:
        raw = np.loadtxt(query, ndmin=1)
        signal = quality_checked(raw, rate)
    except ValueError as exc:
        return {"decision": "repeat_recording", "message": str(exc)}
    scores = (encode_run(run, [signal]) @ enrollment.T)[0]
    score = float(scores[people.index(claim)])
    result = {"top_candidate": people[int(scores.argmax())], "claimed": claim, "score": score,
              "threshold": threshold, "decision": "accept" if score >= threshold else "reject"}
    if plot:
        plot_trial(raw, signal, rate, result, plot)
    return result


def replay(prepared, run, target_far):
    records, waveforms = load_prepared(prepared)
    method, _ = encoder_arguments(run)
    vectors, _ = source_model(prepared, run, method, records)
    cohorts = protocol_scores(prepared, records, vectors)
    threshold = threshold_for(*cohorts["val"], far_target=target_far)
    scores, genuine = cohorts["test"]
    good = np.argwhere(genuine & (scores >= threshold))
    bad = np.argwhere(~genuine & (scores < threshold))
    if not len(good) or not len(bad):
        raise ValueError("This benchmark has no example of both demo outcomes at the selected threshold")
    query, claim = good[0]
    impostor = np.flatnonzero(~genuine[query] & (scores[query] < threshold))
    if len(impostor):
        other_query, false_claim = query, impostor[0]
    else:
        other_query, false_claim = bad[0]
    test = indices(prepared, "unseen", records, "test_query")
    candidates = sorted({records[i]["participant"] for i in indices(prepared, "unseen", records, "test_enroll")})

    def example(q, c, description):
        return {
            "example": description,
            "registered_alias": f"Person {candidates.index(records[test[q]]['participant']) + 1:02}",
            "claimed_alias": f"Person {c + 1:02}",
            "top_candidate": f"Person {scores[q].argmax() + 1:02}",
            "score": float(scores[q, c]),
            "decision": "accept" if scores[q, c] >= threshold else "reject",
        }

    try:
        quality_checked(np.zeros_like(waveforms[test[query]]), SAMPLE_RATE)
    except ValueError as exc:
        quality = {"example": "flat simulated capture", "decision": "repeat_recording", "message": str(exc)}
    else:
        raise RuntimeError("The quality check accepted a flat waveform")
    return {"threshold": threshold, "test_summary": score_summary(scores, genuine, threshold), "examples": [
        example(query, claim, "genuine example"), example(other_query, false_claim, "impostor example"), quality,
    ]}
