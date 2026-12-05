import json
import os

import numpy as np
import pytest
from scipy.signal import resample_poly

from ecg.classical import dtw_distance
from ecg.notebook_cache import snapshot, valid_cache
from ecg.study_metrics import rates, threshold_for


def test_dtw_matches_scalar_recurrence_for_unequal_lengths():
    rng = np.random.default_rng(42)
    left = rng.normal(size=193)
    right = rng.normal(size=171)
    a, b = resample_poly(left, 1, 5), resample_poly(right, 1, 5)
    band = max(abs(len(a) - len(b)), round(0.10 * max(len(a), len(b))))
    accumulated = np.full((len(a) + 1, len(b) + 1), np.inf)
    accumulated[0, 0] = 0
    for r, value in enumerate(a, 1):
        for c in range(max(1, r - band), min(len(b), r + band) + 1):
            accumulated[r, c] = (value - b[c - 1]) ** 2 + min(
                accumulated[r - 1, c], accumulated[r, c - 1], accumulated[r - 1, c - 1]
            )
    expected = np.sqrt(accumulated[-1, -1] / (len(a) + len(b)))
    assert dtw_distance(left, right) == pytest.approx(expected)


def test_far_threshold_does_not_accept_a_tied_impostor_block_above_target():
    scores = np.array([[0.90, 0.81, 0.72], [0.81, 0.83, 0.72]])
    genuine = np.array([[True, False, False], [False, True, False]])
    threshold = threshold_for(scores, genuine, far_target=0.25)
    assert threshold == 0.83
    assert rates(scores, genuine, threshold) == {"far": 0.0, "frr": 0.0}


def test_cached_run_invalidates_when_a_manifest_changes(tmp_path):
    (tmp_path / "pyproject.toml").write_text("[project]\n")
    split = tmp_path / "unseen.csv"
    split.write_text("before")
    manifest = tmp_path / "run.json"
    config = {"seed": 42}
    manifest.write_text(json.dumps(snapshot(tmp_path, config, [], [split])))
    assert valid_cache(manifest, tmp_path, config, [], [split])
    split.write_text("after")
    assert not valid_cache(manifest, tmp_path, config, [], [split])


@pytest.mark.skipif(os.name != "posix", reason="The serial line reader supports POSIX")
def test_serial_line_reader_keeps_order_and_stops_at_requested_count():
    pytest.importorskip("torch")
    from ecg.demo import read_samples

    read, write = os.pipe()
    try:
        os.write(write, b"1\r\n-2.5\n3\n" + b"4\n" * 200)
        np.testing.assert_array_equal(read_samples(read, 3, 0.2), [1, -2.5, 3])
        with pytest.raises(TimeoutError, match="0/1"):
            read_samples(read, 1, 0.01)
    finally:
        os.close(read)
        os.close(write)
