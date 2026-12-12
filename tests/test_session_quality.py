import numpy as np
import pytest

torch = pytest.importorskip("torch")

from ecg.neural import ECGEncoder, ECGResNet, encode_checkpoint, encode_signals
from ecg.study_features import window_bounds
from ecg.study_learning import cross_session_candidates, cross_session_loss
from ecg.study_session_quality import matched_enrollment


def test_contrastive_pairs_use_other_sessions_of_same_person():
    examples = [(None, label) for label in (0, 0, 0, 1, 1)]
    sessions = ["1", "1", "2", "1", "3"]
    assert cross_session_candidates(examples, sessions) == [[[2]], [[2]], [[0, 1]], [[4]], [[3]]]
    with pytest.raises(ValueError, match="two known sessions"):
        cross_session_candidates(examples, ["1"] * len(examples))


def test_contrastive_loss_does_not_count_duplicate_id_as_negative():
    labels = torch.tensor([0, 0, 1])
    values = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]], requires_grad=True)
    loss = cross_session_loss(values, values.detach(), labels)
    assert 0.0 <= loss.item() < 0.001
    loss.backward()
    assert torch.isfinite(values.grad).all()


def test_matched_enrollment_uses_equal_budgets_and_same_late_queries():
    records = [
        {"participant": person, "session": session, "record_id": str(i)}
        for i, (person, session) in enumerate(
            [("a", "01"), ("a", "01"), ("a", "02"), ("a", "03"),
             ("b", "01"), ("b", "02"), ("b", "03")]
        )
    ]
    arms, queries = matched_enrollment(records, [4, 1, 0], [3, 5, 6, 2])
    assert arms == {"first_session": [0, 1], "two_sessions": [0, 2]}
    assert queries == [3]
    assert all(set(queries).isdisjoint(enroll) for enroll in arms.values())


def test_fixed_windows_use_full_short_record():
    assert window_bounds(np.zeros(300), "fixed") == [(0, 300)]


def test_window_checkpoint_matches_mean_of_normalized_windows(tmp_path):
    torch.manual_seed(42)
    model = ECGEncoder(2)
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    signal = np.sin(np.linspace(0, 100, 750)).astype(np.float32)
    windows = [signal[:500], signal[250:]]
    vectors = encode_signals(model, windows, torch.device("cpu"), 32)
    expected = vectors.mean(axis=0)
    expected /= np.linalg.norm(expected)
    metadata = dict(participants=["a", "b"], embedding_size=64, batch_size=32, fixed_window_pooling=True)
    actual = encode_checkpoint(checkpoint, [signal], metadata)
    np.testing.assert_allclose(actual, expected[None, :], atol=1e-6)


def test_resnet_checkpoint_keeps_embeddings_when_other_records_need_padding(tmp_path):
    torch.manual_seed(42)
    model = ECGResNet(2)
    checkpoint = tmp_path / "model.pt"
    torch.save(model.state_dict(), checkpoint)
    short = np.sin(np.linspace(0, 40, 301)).astype(np.float32)
    long = np.cos(np.linspace(0, 90, 999)).astype(np.float32)
    meta = dict(participants=["a", "b"], embedding_size=64, batch_size=32, backbone="resnet")
    single = encode_checkpoint(checkpoint, [short], meta)
    batch = encode_checkpoint(checkpoint, [short, long], meta)
    np.testing.assert_allclose(single[0], batch[0], atol=1e-6)
