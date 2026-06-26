from __future__ import annotations

import argparse
import copy
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoFeatureExtractor, AutoModel

from .dataset import ID_TO_CLASS, build_manifest
from .metrics import compute_metrics, save_evaluation_outputs


def parse_args():
    parser = argparse.ArgumentParser(description="LOSO fine-tuning for wav2vec 2.0 or WavLM.")
    parser.add_argument("--audio-dir", default="data/nemo_wav")
    parser.add_argument("--output-dir", default="results/ssl")
    parser.add_argument("--model-name", default="facebook/wav2vec2-base")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-epochs", type=int, default=12)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--unfreeze-last-k", type=int, default=3)
    parser.add_argument("--max-audio-seconds", type=float, default=6.0)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    return parser.parse_args()


def seed_everything(seed: int = 1234):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class AudioDataset(Dataset):
    """Load audio lazily so the same dataset object works for all SSL models."""

    def __init__(self, df: pd.DataFrame, target_sr: int = 16000, max_seconds: float = 6.0):
        self.df = df.reset_index(drop=True)
        self.target_sr = target_sr
        self.max_len = int(target_sr * max_seconds)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav, sr = torchaudio.load(row["path"])
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        wav = wav.squeeze(0)
        if sr != self.target_sr:
            wav = torchaudio.functional.resample(wav, sr, self.target_sr)
        if wav.numel() > self.max_len:
            wav = wav[: self.max_len]
        return wav, int(row["label"])


def make_collate(feature_extractor):
    """Pad variable-length waveforms and create transformer inputs."""

    def collate(batch):
        wavs, labels = zip(*batch)
        inputs = feature_extractor([w.numpy() for w in wavs], sampling_rate=16000, return_tensors="pt", padding=True)
        if "attention_mask" not in inputs:
            inputs["attention_mask"] = torch.ones_like(inputs["input_values"], dtype=torch.long)
        return inputs, torch.tensor(labels, dtype=torch.long)

    return collate


def masked_mean_pool(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool transformer frames while approximately respecting the original padding mask."""
    t_feat = hidden.shape[1]
    t_input = attention_mask.shape[1]
    lengths = attention_mask.sum(dim=1).float()
    lengths_feat = torch.clamp((lengths * (t_feat / float(t_input))).round().long(), min=1, max=t_feat)
    idx = torch.arange(t_feat, device=hidden.device).unsqueeze(0)
    mask = (idx < lengths_feat.unsqueeze(1)).float().unsqueeze(-1)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)


class SSLClassifier(nn.Module):
    """Pretrained SSL backbone plus a small 3-class classification head."""

    def __init__(self, model_name: str):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden = self.backbone.config.hidden_size
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(hidden, 256), nn.ReLU(), nn.Dropout(0.2), nn.Linear(256, 3))

    def forward(self, input_values, attention_mask=None):
        output = self.backbone(input_values=input_values, attention_mask=attention_mask).last_hidden_state
        pooled = output.mean(dim=1) if attention_mask is None else masked_mean_pool(output, attention_mask)
        return self.classifier(pooled)


def unfreeze_last_layers(model: SSLClassifier, k: int):
    """Freeze the backbone except for the last k encoder layers and the classifier head."""
    for param in model.backbone.parameters():
        param.requires_grad = False
    if hasattr(model.backbone, "encoder") and hasattr(model.backbone.encoder, "layers"):
        layers = model.backbone.encoder.layers
        for idx in range(max(0, len(layers) - k), len(layers)):
            for param in layers[idx].parameters():
                param.requires_grad = True
    for param in model.classifier.parameters():
        param.requires_grad = True


def split_train_val(df: pd.DataFrame, val_ratio: float, seed: int):
    """Create a stratified validation split inside the training speakers."""
    rng = random.Random(seed)
    train_idx, val_idx = [], []
    for _, part in df.groupby("emotion"):
        idxs = part.index.tolist()
        rng.shuffle(idxs)
        n_val = max(1, int(round(len(idxs) * val_ratio))) if len(idxs) >= 3 else min(1, len(idxs))
        val_idx.extend(idxs[:n_val])
        train_idx.extend(idxs[n_val:])
    return df.loc[train_idx].sample(frac=1, random_state=seed), df.loc[val_idx].sample(frac=1, random_state=seed)


def predict(model, loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for inputs, _ in loader:
            logits = model(inputs["input_values"].to(device), inputs["attention_mask"].to(device))
            preds.extend(torch.argmax(logits, dim=1).cpu().numpy().tolist())
    return np.asarray(preds, dtype=int)


def main():
    args = parse_args()
    seed_everything()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    manifest = build_manifest(args.audio_dir)
    feature_extractor = AutoFeatureExtractor.from_pretrained(args.model_name)
    collate = make_collate(feature_extractor)

    fold_metrics = []
    prediction_parts = []
    for fold_idx, speaker in enumerate(sorted(manifest["speaker"].unique()), start=1):
        test_df = manifest[manifest["speaker"] == speaker].reset_index(drop=True)
        train_all = manifest[manifest["speaker"] != speaker].reset_index(drop=True)
        train_df, val_df = split_train_val(train_all, args.val_ratio, seed=1234 + fold_idx)

        train_loader = DataLoader(AudioDataset(train_df, max_seconds=args.max_audio_seconds), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        val_loader = DataLoader(AudioDataset(val_df, max_seconds=args.max_audio_seconds), batch_size=args.batch_size, shuffle=False, collate_fn=collate)
        test_loader = DataLoader(AudioDataset(test_df, max_seconds=args.max_audio_seconds), batch_size=args.batch_size, shuffle=False, collate_fn=collate)

        model = SSLClassifier(args.model_name).to(device)
        unfreeze_last_layers(model, args.unfreeze_last_k)
        head_params = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith("classifier")]
        base_params = [p for name, p in model.named_parameters() if p.requires_grad and name.startswith("backbone")]
        optimizer = torch.optim.AdamW(
            [{"params": head_params, "lr": 1e-4}, {"params": base_params, "lr": 1e-5}],
            weight_decay=1e-4,
        )
        loss_fn = nn.CrossEntropyLoss()

        best_state, best_val, no_improve = None, -1.0, 0
        for _ in tqdm(range(args.max_epochs), desc=f"fold {speaker}"):
            model.train()
            for inputs, labels in train_loader:
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs["input_values"].to(device), inputs["attention_mask"].to(device))
                loss = loss_fn(logits, labels.to(device))
                loss.backward()
                optimizer.step()

            val_pred = predict(model, val_loader, device)
            val_score = compute_metrics(val_df["label"].to_numpy(dtype=int), val_pred)["balanced_accuracy"]
            if val_score > best_val:
                best_val = val_score
                best_state = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        test_pred = predict(model, test_loader, device)
        metrics = compute_metrics(test_df["label"].to_numpy(dtype=int), test_pred)
        metrics.update({"speaker_out": speaker, "n_train": int(len(train_df)), "n_test": int(len(test_df))})
        fold_metrics.append(metrics)

        pred_df = test_df[["path", "file", "speaker", "emotion", "label"]].copy()
        pred_df["pred_label"] = test_pred
        pred_df["pred_emotion"] = [ID_TO_CLASS[int(p)] for p in test_pred]
        prediction_parts.append(pred_df)

    save_evaluation_outputs(out_dir, manifest, pd.concat(prediction_parts, ignore_index=True), pd.DataFrame(fold_metrics))
    print(f"Saved SSL results to: {out_dir}")


if __name__ == "__main__":
    main()
