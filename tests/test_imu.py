import numpy as np
import pandas as pd
import pytest

pytest.importorskip("sklearn")
from cuhkx.imu import _signal_features, extract_imu_features, make_estimator, option_probabilities


def test_spectrum_and_missing_devices(tmp_path):
    signal = np.sin(2 * np.pi * np.arange(100) / 10)
    features = _signal_features(signal)
    assert len(features) == 24
    assert features[15] == pytest.approx(1)
    assert features[19] == pytest.approx(1)
    _, empty = extract_imu_features(("a", tmp_path))
    assert empty.shape == (1105,)
    assert not empty.any()
    (tmp_path / "IMU").mkdir()
    data = pd.DataFrame({f"v{i}": signal for i in range(16)})
    data.insert(0, "device", "WTC")
    data.insert(0, "time", np.arange(len(data)))
    data.to_csv(tmp_path / "IMU" / "synthetic.csv", index=False)
    _, packed = extract_imu_features(("a", tmp_path))
    assert packed.shape == empty.shape
    assert np.isfinite(packed).all()
    assert packed[-5:].tolist() == [1, 0, 0, 0, 0]


@pytest.mark.parametrize("kind", ["rf", "extra"])
def test_semantic_class_to_option_mapping(kind):
    model = make_estimator(kind, 42).set_params(n_estimators=5, n_jobs=1)
    model.fit([[0.0]] * 20 + [[1.0]] * 20, ["calm"] * 20 + ["happy"] * 20)
    rows = pd.DataFrame([["Happy", "other", " CALM ", "unknown"]], columns=list("ABCD"))
    probs = option_probabilities(model, np.zeros((1, 1)), rows)
    assert probs.argmax() == 2
    assert probs.sum() == pytest.approx(1)
