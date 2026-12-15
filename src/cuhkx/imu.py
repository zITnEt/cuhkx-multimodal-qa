"""Extract spectral features from five wearables and map tree predictions to answers."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier

LABELS = "ABCD"
DEVICES = ("WTC", "WTLA", "WTRA", "WTLL", "WTRL")
DEVICE_RE = re.compile(r"^(WTC|WTLA|WTRA|WTLL|WTRL)", re.I)


def normalized(value: object) -> str:
    return re.sub(r"\s+", " ", str(value).strip().casefold())


def _signal_features(values: np.ndarray, sample_hz: float = 10.0) -> list[float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 4:
        return [0.0] * 24
    centered = values - np.median(values)
    scale = np.median(np.abs(centered)) + 1e-8
    standardized = centered / scale
    diff = np.diff(standardized)
    spectrum = np.abs(np.fft.rfft(standardized)) ** 2
    frequencies = np.fft.rfftfreq(standardized.size, d=1.0 / sample_hz)
    spectrum = spectrum[1:]
    frequencies = frequencies[1:]
    total = float(spectrum.sum()) + 1e-12
    spectral_probability = spectrum / total
    bands = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.5), (3.5, 5.1))
    band_power = [
        float(spectrum[(frequencies >= lo) & (frequencies < hi)].sum() / total) for lo, hi in bands
    ]
    autocorrelation = []
    for fraction in (0.02, 0.05, 0.1, 0.2):
        lag = max(1, min(standardized.size - 1, round(standardized.size * fraction)))
        a, b = standardized[:-lag], standardized[lag:]
        autocorrelation.append(
            float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-8 and b.std() > 1e-8 else 0.0
        )
    return [
        float(np.mean(values)),
        float(np.std(values)),
        float(np.min(values)),
        float(np.max(values)),
        *np.quantile(values, (0.1, 0.25, 0.5, 0.75, 0.9)).astype(float).tolist(),
        float(np.mean(np.abs(centered))),
        float(np.sqrt(np.mean(centered**2))),
        float(stats.skew(standardized, bias=False, nan_policy="omit")),
        float(stats.kurtosis(standardized, bias=False, nan_policy="omit")),
        float(np.mean(np.abs(diff))) if diff.size else 0.0,
        float(np.std(diff)) if diff.size else 0.0,
        float(frequencies[np.argmax(spectrum)]) if spectrum.size else 0.0,
        float(
            -np.sum(spectral_probability * np.log(spectral_probability + 1e-12))
            / math.log(max(2, spectrum.size))
        ),
        *band_power,
        *autocorrelation[:2],
    ]


def extract_imu_features(task: tuple[str, Path]) -> tuple[str, np.ndarray]:
    """Return the recording key and 1,105 features from the unit's IMU directory.

    Files are concatenated in name order. Samples must already be in time order
    at 10 Hz. The final five values indicate which devices had any rows.
    """
    key, unit = task
    frames = []
    for csv_path in sorted((unit / "IMU").glob("*.csv")):
        try:
            frame = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
        except (OSError, UnicodeError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
            raise ValueError(f"Cannot read IMU recording {csv_path}") from error
        if frame.shape[1] < 18:
            continue
        frame = frame.iloc[:, :18].copy()
        frame.columns = ["time", "device", *[f"v{i}" for i in range(16)]]
        frames.append(frame)
    if not frames:
        return key, np.zeros(len(DEVICES) * (9 * 24 + 4) + 5, dtype=np.float32)
    rows = pd.concat(frames, ignore_index=True)
    rows["device_id"] = rows.device.astype(str).str.extract(DEVICE_RE, expand=False).str.upper()
    numeric = [f"v{i}" for i in range(16)]
    rows[numeric] = rows[numeric].apply(pd.to_numeric, errors="coerce")
    output: list[float] = []
    present = []
    for device in DEVICES:
        part = rows.loc[rows.device_id == device, numeric]
        present.append(float(not part.empty))
        if part.empty:
            output.extend([0.0] * (9 * 24 + 4))
            continue
        signals = [part[f"v{i}"].to_numpy(float) for i in range(6)]
        signals += [np.linalg.norm(part[["v0", "v1", "v2"]].to_numpy(float), axis=1)]
        signals += [np.linalg.norm(part[["v3", "v4", "v5"]].to_numpy(float), axis=1)]
        signals += [np.linalg.norm(part[["v9", "v10", "v11"]].to_numpy(float), axis=1)]
        for signal in signals:
            output.extend(_signal_features(signal))
        # Device-level correlation summaries are cheap and orientation-agnostic.
        dense = part[["v0", "v1", "v2", "v3", "v4", "v5"]].dropna().to_numpy(float)
        if len(dense) >= 4:
            corr = np.nan_to_num(np.corrcoef(dense, rowvar=False), nan=0.0)
            upper = corr[np.triu_indices(6, 1)]
            output.extend(
                [float(upper.mean()), float(upper.std()), float(upper.min()), float(upper.max())]
            )
        else:
            output.extend([0.0] * 4)
    output.extend(present)
    return key, np.nan_to_num(np.asarray(output, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def make_estimator(kind: str, seed: int):
    if kind not in {"rf", "extra"}:
        raise ValueError("Expected 'rf' or 'extra'")
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=900,
            max_features=0.35,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=seed,
        )
    return ExtraTreesClassifier(
        n_estimators=900,
        max_features=0.5,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=seed,
    )


def option_probabilities(model, features: np.ndarray, rows: pd.DataFrame) -> np.ndarray:
    """Align semantic class probabilities with each question's A–D text columns.

    Rows and features must use the same recording order. Unseen labels receive
    a small positive floor before normalization across the four candidates.
    """
    semantic = model.predict_proba(features)
    class_lookup = {normalized(value): i for i, value in enumerate(model.classes_)}
    output = np.full((len(rows), 4), 1e-6, dtype=float)
    for row_index, (_, row) in enumerate(rows.iterrows()):
        for option_index, letter in enumerate(LABELS):
            class_index = class_lookup.get(normalized(row[letter]))
            if class_index is not None:
                output[row_index, option_index] = semantic[row_index, class_index]
    output /= output.sum(1, keepdims=True)
    return output
