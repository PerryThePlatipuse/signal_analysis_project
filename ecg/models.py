"""Neural encoders for single-lead ECG recordings."""

import torch
from torch import nn


class ECGEncoder(nn.Module):
    def __init__(self, classes: int, embedding_size: int = 64):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Conv1d(1, 16, kernel_size=15, stride=2, padding=7),
            nn.Conv1d(16, 32, kernel_size=11, stride=2, padding=5),
            nn.Conv1d(32, 64, kernel_size=9, stride=2, padding=4),
        ])
        self.projection = nn.Linear(128, embedding_size)
        self.classifier = nn.Linear(embedding_size, classes)

    def encode(self, signal, lengths):
        x = signal[:, None, :]
        for layer in self.layers:
            x = layer(x).relu()
            lengths = (lengths + 1) // 2
            keep = torch.arange(x.shape[-1], device=x.device)[None, :] < lengths[:, None]
            x = x * keep[:, None, :]
        average = x.sum(dim=-1) / lengths[:, None]
        maximum = x.amax(dim=-1)
        return self.projection(torch.cat([average, maximum], dim=1))

    def forward(self, signal, lengths):
        return self.classifier(self.encode(signal, lengths))


class ECGResidualBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.local = nn.Conv1d(channels, channels // 2, 5, padding=2)
        self.context = nn.Conv1d(channels, channels // 2, 5, padding=2 * dilation, dilation=dilation)
        self.mix = nn.Conv1d(channels, channels, 1)
        self.norm = nn.LayerNorm(channels)

    def forward(self, inputs, keep):
        features = torch.cat((self.local(inputs), self.context(inputs)), dim=1).relu()
        residual = self.norm(self.mix(features).transpose(1, 2)).transpose(1, 2)
        return (inputs + residual).relu() * keep


class ECGResNet(nn.Module):
    def __init__(self, classes, embedding_size=64):
        super().__init__()
        channels = 24
        self.stem = nn.Conv1d(1, channels, 15, stride=4, padding=7)
        self.blocks = nn.ModuleList(ECGResidualBlock(channels, dilation) for dilation in (2, 4, 8))
        self.projection = nn.Linear(2 * channels, embedding_size)
        self.classifier = nn.Linear(embedding_size, classes)

    def encode(self, signal, lengths):
        values = self.stem(signal[:, None, :]).relu()
        lengths = (lengths + 3) // 4
        keep = (torch.arange(values.shape[-1], device=values.device)[None, :] < lengths[:, None])[:, None, :]
        values = values * keep
        for block in self.blocks:
            values = block(values, keep)
        average = values.sum(dim=-1) / lengths[:, None]
        return self.projection(torch.cat((average, values.amax(dim=-1)), dim=1))


ENCODERS = {"cnn": ECGEncoder, "resnet": ECGResNet}
