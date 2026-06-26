from __future__ import annotations

from pathlib import Path

import librosa
import numpy as np
import parselmouth


TARGET_SR = 24000
TARGET_RMS = 0.10


def safe_mean_std(values) -> tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0, 0.0
    return float(np.mean(values)), float(np.std(values))


def rms_normalize(y: np.ndarray, target_rms: float = TARGET_RMS) -> np.ndarray:
    """Normalize global RMS while preventing clipping."""
    current_rms = np.sqrt(np.mean(y**2) + 1e-12)
    y = y * (target_rms / current_rms)
    peak = np.max(np.abs(y)) + 1e-12
    if peak > 0.99:
        y = y * (0.99 / peak)
    return y


def percentile_range(values, low=10, high=90) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    return float(np.percentile(values, high) - np.percentile(values, low))


def extract_107_features(path: str | Path, sr: int = TARGET_SR) -> np.ndarray:
    """Extract the 107 predefined acoustic descriptors used by the classical models."""
    path = Path(path)
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size < sr // 10:
        y = np.pad(y, (0, sr // 10 - y.size), mode="constant")
    y = rms_normalize(y)
    duration = max(len(y) / sr, 1e-6)

    # Praat descriptors: pitch and voice quality.
    snd = parselmouth.Sound(str(path))
    pitch = snd.to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=400)
    f0 = pitch.selected_array["frequency"]
    f0 = f0[np.isfinite(f0)]
    f0 = f0[f0 > 0]
    f0_mean, f0_std = safe_mean_std(f0)
    f0_range = percentile_range(f0)

    point = parselmouth.praat.call(snd, "To PointProcess (periodic, cc)", 75, 400)
    jitter_local = float(parselmouth.praat.call(point, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3))
    shimmer_local = float(parselmouth.praat.call([snd, point], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    try:
        hnr = parselmouth.praat.call(snd, "To Harmonicity (cc)", 0.01, 75, 0.1, 1.0)
        hnr_mean = float(parselmouth.praat.call(hnr, "Get mean", 0, 0))
        hnr_std = float(parselmouth.praat.call(hnr, "Get standard deviation", 0, 0))
    except Exception:
        hnr_mean, hnr_std = 0.0, 0.0
    try:
        ltas_slope = float(parselmouth.praat.call(snd.to_ltas(), "Get slope", 0, 0, 0, 0))
    except Exception:
        ltas_slope = 0.0

    # Pause and tempo descriptors.
    intervals = librosa.effects.split(y, top_db=30)
    speech_duration = float(np.sum([(end - start) for start, end in intervals]) / sr) if len(intervals) else 0.0
    pause_ratio = float(max(0.0, duration - speech_duration) / duration)
    pauses = []
    for idx in range(max(0, len(intervals) - 1)):
        pauses.append(max(0.0, intervals[idx + 1][0] / sr - intervals[idx][1] / sr))
    pauses = np.asarray(pauses, dtype=np.float64)
    pause_mean = float(np.mean(pauses)) if pauses.size else 0.0
    pause_max = float(np.max(pauses)) if pauses.size else 0.0
    n_pauses = float(pauses.size)

    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    onsets = librosa.onset.onset_detect(onset_envelope=onset_env, sr=sr, units="time")
    onset_rate = float(len(onsets) / duration)
    inter_mean, inter_std = safe_mean_std(np.diff(onsets)) if len(onsets) >= 2 else (0.0, 0.0)

    # Energy, voicing, and spectral descriptors.
    rms_mean, rms_std = safe_mean_std(librosa.feature.rms(y=y)[0])
    zcr_mean, zcr_std = safe_mean_std(librosa.feature.zero_crossing_rate(y)[0])
    centroid_mean, centroid_std = safe_mean_std(librosa.feature.spectral_centroid(y=y, sr=sr)[0])
    bandwidth_mean, bandwidth_std = safe_mean_std(librosa.feature.spectral_bandwidth(y=y, sr=sr)[0])
    rolloff_mean, rolloff_std = safe_mean_std(librosa.feature.spectral_rolloff(y=y, sr=sr, roll_percent=0.85)[0])
    flatness_mean, flatness_std = safe_mean_std(librosa.feature.spectral_flatness(y=y)[0])

    # Cepstral descriptors: MFCC and delta MFCC.
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    dmfcc = librosa.feature.delta(mfcc, order=1)

    features = [
        f0_mean, f0_std, f0_range, jitter_local, shimmer_local, hnr_mean, hnr_std, ltas_slope,
        pause_ratio, pause_mean, pause_max, n_pauses, onset_rate, inter_mean, inter_std,
        rms_mean, rms_std, zcr_mean, zcr_std, centroid_mean, centroid_std,
        bandwidth_mean, bandwidth_std, rolloff_mean, rolloff_std, flatness_mean, flatness_std,
    ]
    for matrix in (mfcc, dmfcc):
        features.extend(np.mean(matrix, axis=1).tolist())
        features.extend(np.std(matrix, axis=1).tolist())

    features = np.nan_to_num(np.asarray(features, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if features.shape[0] != 107:
        raise RuntimeError(f"Expected 107 features, got {features.shape[0]}")
    return features

