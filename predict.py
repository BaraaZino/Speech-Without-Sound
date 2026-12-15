"""Run the saved GRID Transformer with greedy CTC decoding."""
import argparse
from pathlib import Path

import cv2
import torch
from torch import nn
from torch.nn import functional as F


class EncoderBlock(nn.Module):
    def __init__(self, d_model, heads, dropout):
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.feed_forward_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * d_model, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, padding):
        normalized = self.attention_norm(features)
        attended, _ = self.attention(
            normalized, normalized, normalized, key_padding_mask=padding, need_weights=False
        )
        features = features + self.dropout(attended)
        update = self.feed_forward(self.feed_forward_norm(features))
        return features + self.dropout(update)


class VideoTransformer(nn.Module):
    def __init__(self, blocks, d_model, heads, num_classes):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2),
            nn.BatchNorm2d(16),
            nn.GELU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((2, 3)),
        )
        self.temporal = nn.Sequential(
            nn.Conv1d(64 * 2 * 3, 128, 5, padding=2),
            nn.GELU(),
        )
        self.input_projection = nn.Linear(128, d_model)
        self.position = nn.Parameter(torch.empty(128, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.dropout = nn.Dropout(0.2)
        self.blocks = nn.ModuleList(
            EncoderBlock(d_model, heads, 0.2) for _ in range(blocks)
        )
        self.classifier = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, num_classes))

    def forward(self, videos, video_lengths):
        batch_size, steps = videos.shape[:2]
        padding = torch.arange(steps, device=videos.device)[None, :] >= video_lengths[:, None]
        frames = videos.flatten(0, 1).contiguous(memory_format=torch.channels_last)
        features = self.spatial(frames).reshape(batch_size, steps, -1)
        features = features.masked_fill(padding.unsqueeze(-1), 0)
        features = self.temporal(features.transpose(1, 2)).transpose(1, 2)
        features = self.input_projection(features)
        features = features + self.position[:steps].to(features.dtype)
        features = self.dropout(features)
        for block in self.blocks:
            features = block(features, padding)
        return self.classifier(features)


def read_video(video_file):
    if not Path(video_file).is_file():
        raise FileNotFoundError(f"Video file not found: {video_file}")
    video = cv2.VideoCapture(str(video_file))
    frames = []
    success, frame = video.read()

    while success and len(frames) < 76:
        height, width = frame.shape[:2]
        top, bottom = int(height * 0.64), int(height * 0.88)
        left, right = int(width * 0.30), int(width * 0.59)
        mouth = frame[top:bottom, left:right]
        mouth = cv2.cvtColor(mouth, cv2.COLOR_BGR2GRAY)
        frames.append(cv2.resize(mouth, (96, 64)))
        success, frame = video.read()

    video.release()
    if len(frames) not in (74, 75):
        raise ValueError("Expected a readable GRID clip with 74 or 75 frames")
    return torch.stack([torch.from_numpy(frame) for frame in frames])


@torch.inference_mode()
def predict(path):
    weights = Path(__file__).parent / "checkpoints" / "best_transformer.pt"
    saved = torch.load(weights, map_location="cpu", weights_only=True)
    alphabet = {index: char for char, index in saved["char_to_id"].items()}
    model = VideoTransformer(**saved["setting"], num_classes=len(alphabet) + 1)
    model.load_state_dict(saved["model_state"])
    model.eval()
    frames = read_video(path).float() / 255
    frames = (frames - saved["mean"]) / saved["std"]
    logits = model(frames[None, :, None], torch.tensor([len(frames)]))
    tokens = logits[0].argmax(dim=-1).unique_consecutive().tolist()
    return "".join(alphabet[token] for token in tokens if token)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip", type=Path)
    print(predict(parser.parse_args().clip))
