# Emotion Recognition Using Acoustic Features and Deep Learning: A Speaker-Independent Study

This repository provides reproducible source code for the speaker-independent speech emotion recognition experiments described in the article. It includes three experimental paths:

- classical acoustic descriptors: 107 predefined acoustic features with logistic regression or linear SVM,
- `facebook/wav2vec2-base` fine-tuning,
- `microsoft/wavlm-base` fine-tuning.

The code evaluates models in a leave-one-speaker-out (LOSO) protocol and reports accuracy, balanced accuracy, macro-F1, per-class precision/recall/F1, confusion matrices, and per-file predictions.

## Data Availability

The nEMO audio recordings are **not included** in this repository. Users must obtain the dataset separately and place local WAV files in:

```text
data/nemo_wav/
```

Alternatively, pass a different location with `--audio-dir`.

The expected file naming pattern is:

```text
SPEAKER_emotion_ID.wav
```

Examples:

```text
EB0_sadness_1.wav
EB0_neutral_1.wav
EB0_happiness_1.wav
```

Accepted emotion labels are:

```text
sad, sadness, neutral, happy, happiness
```

## Repository Layout

```text
github_release_emotion_recognition/
|-- README.md
|-- requirements.txt
|-- src/
|   |-- dataset.py
|   |-- metrics.py
|   |-- classic_features.py
|   |-- run_classic_loso.py
|   `-- run_ssl_loso.py
|-- data/
|   `-- nemo_wav/        # user-provided WAV files; not committed
`-- results/             # generated outputs; not committed
```

## Installation

The code was tested with Python 3.10.19.

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

The package versions in `requirements.txt` match the environment used for testing. For GPU training, install a PyTorch build compatible with your CUDA version if the default wheel is not appropriate.

## Quick Start

Run the classical feature-based model with logistic regression:

```bash
python -m src.run_classic_loso --audio-dir data/nemo_wav --output-dir results/classic_logistic --classifier logistic
```

Run the classical feature-based model with linear SVM:

```bash
python -m src.run_classic_loso --audio-dir data/nemo_wav --output-dir results/classic_svm --classifier svm
```

Run wav2vec 2.0 fine-tuning:

```bash
python -m src.run_ssl_loso --audio-dir data/nemo_wav --output-dir results/wav2vec2 --model-name facebook/wav2vec2-base
```

Run WavLM fine-tuning:

```bash
python -m src.run_ssl_loso --audio-dir data/nemo_wav --output-dir results/wavlm --model-name microsoft/wavlm-base
```

## Methods Implemented

### Classical Acoustic Features

`src/classic_features.py` automatically extracts 107 predefined acoustic descriptors from each WAV file. The feature set includes pitch and voice-quality measures, pause and tempo descriptors, energy and voicing descriptors, spectral descriptors, MFCCs, and delta MFCCs. The resulting feature matrix is evaluated with logistic regression or linear SVM in the LOSO protocol.

### Self-Supervised Speech Models

`src/run_ssl_loso.py` fine-tunes pretrained SSL speech models for 3-class emotion recognition. The script supports both wav2vec 2.0 and WavLM through the Hugging Face model name passed with `--model-name`. The backbone is partially fine-tuned by unfreezing the last encoder layers and training a small 3-class classification head.

## Outputs

Each experiment writes the following files to the selected output directory:

- `manifest.csv` - discovered files, speakers, labels, and paths,
- `fold_metrics.csv` - fold-wise accuracy, balanced accuracy, and macro-F1,
- `classification_report.csv` - per-class precision, recall, and F1,
- `confusion_matrix.csv` - summed confusion matrix across LOSO folds,
- `predictions.csv` - per-file predictions,
- `summary.json` - global summary metrics.

## What Not To Commit

Do not commit local data, generated outputs, virtual environments, compiled Python files, or model checkpoints. The following are intentionally excluded in `.gitignore`:

```text
data/
results/
.venv/
env/
__pycache__/
*.pyc
*.wav
*.pt
*.ckpt
```

## Reproducibility Note

This repository is intended to provide the source code needed to reproduce the computational protocol and metric computation after the user supplies the nEMO audio recordings locally. Because the dataset is not redistributed here, exact reproduction requires access to the same audio files and the same filename convention.
