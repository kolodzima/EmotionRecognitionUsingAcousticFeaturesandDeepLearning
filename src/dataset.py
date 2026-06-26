from __future__ import annotations

import re
from pathlib import Path

import pandas as pd


CLASS_TO_ID = {"sad": 0, "neutral": 1, "happiness": 2}
ID_TO_CLASS = {v: k for k, v in CLASS_TO_ID.items()}
EMOTION_MAP = {
    "sad": "sad",
    "sadness": "sad",
    "neutral": "neutral",
    "happy": "happiness",
    "happiness": "happiness",
}

FILENAME_RE = re.compile(
    r"^(?P<speaker>[A-Za-z]{2}\d)_(?P<emotion>[A-Za-z]+)_(?P<sample_id>\d+)\.wav$",
    re.IGNORECASE,
)


def parse_wav_name(path: Path) -> dict | None:
    """Parse one nEMO-style filename and return metadata used by all pipelines."""
    match = FILENAME_RE.match(path.name)
    if not match:
        return None
    raw_emotion = match.group("emotion").lower()
    if raw_emotion not in EMOTION_MAP:
        return None
    emotion = EMOTION_MAP[raw_emotion]
    return {
        "path": str(path.resolve()),
        "file": path.name,
        "speaker": match.group("speaker").upper(),
        "emotion": emotion,
        "label": CLASS_TO_ID[emotion],
        "sample_id": int(match.group("sample_id")),
    }


def build_manifest(audio_dir: str | Path) -> pd.DataFrame:
    """Find WAV files and build a clean manifest for leave-one-speaker-out evaluation."""
    audio_dir = Path(audio_dir)
    rows = []
    for path in sorted(audio_dir.rglob("*.wav")):
        row = parse_wav_name(path)
        if row is not None:
            rows.append(row)
    if not rows:
        raise RuntimeError(f"No valid nEMO-style WAV files found in: {audio_dir}")
    return (
        pd.DataFrame(rows)
        .sort_values(["speaker", "emotion", "sample_id", "file"])
        .reset_index(drop=True)
    )

