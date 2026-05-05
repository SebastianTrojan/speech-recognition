from __future__ import annotations

import math

import torch
import torch.nn.functional as torch_f
from torch import nn

from config import LABELS, N_MELS

MODEL_NAMES = ("cnn", "cnn-rnn", "conformer")


class ResidualBlock(nn.Module):
    """A small residual block for spectrogram feature maps."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.skip = nn.Identity()
        self.activation = nn.ReLU(inplace=True)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.activation(self.body(inputs) + self.skip(inputs))


class SmallResNet(nn.Module):
    """Compact ResNet-style CNN baseline for log-Mel spectrograms."""

    def __init__(
        self,
        num_classes: int = len(LABELS),
        base_channels: int = 32,
        residual_blocks: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        if base_channels < 1:
            raise ValueError("base_channels must be at least 1")
        if residual_blocks < 1:
            raise ValueError("residual_blocks must be at least 1")

        mid_channels = base_channels * 2
        high_channels = base_channels * 4
        layers: list[nn.Module] = [
            nn.Conv2d(1, base_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
        ]
        current_channels = base_channels

        if residual_blocks >= 1:
            layers.append(ResidualBlock(current_channels, base_channels))
            current_channels = base_channels
        if residual_blocks >= 2:
            layers.append(ResidualBlock(current_channels, mid_channels, stride=2))
            current_channels = mid_channels
        if residual_blocks >= 3:
            layers.append(ResidualBlock(current_channels, high_channels, stride=2))
            current_channels = high_channels
        for _ in range(max(0, residual_blocks - 3)):
            layers.append(ResidualBlock(current_channels, current_channels))

        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(current_channels, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(inputs))


class CnnRnnHybrid(nn.Module):
    """CNN front-end followed by a bidirectional GRU over time frames."""

    def __init__(
        self,
        num_classes: int = len(LABELS),
        cnn_channels: int = 64,
        gru_hidden: int = 128,
        gru_layers: int = 2,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, cnn_channels, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(cnn_channels),
            nn.ReLU(inplace=True),
        )
        reduced_mels = math.ceil(math.ceil(N_MELS / 2) / 2)
        self.gru = nn.GRU(
            input_size=cnn_channels * reduced_mels,
            hidden_size=gru_hidden,
            num_layers=gru_layers,
            dropout=dropout if gru_layers > 1 else 0.0,
            bidirectional=True,
            batch_first=True,
        )
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(gru_hidden * 2, num_classes),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.frontend(inputs)
        features = features.permute(0, 3, 1, 2).flatten(2)
        _, hidden = self.gru(features)
        backward = hidden[-1]
        forward = hidden[-2]
        embedding = torch.cat([forward, backward], dim=1)
        return self.head(embedding)


class ConformerBlock(nn.Module):
    """Compact Conformer-style block: attention for context, convolution for local speech cues."""

    def __init__(
        self,
        embed_dim: int = 128,
        heads: int = 4,
        expansion: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError("embed_dim must be divisible by heads")
        if conv_kernel % 2 == 0:
            raise ValueError("conv_kernel must be odd so convolution preserves sequence length")

        self.attn_norm = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, heads, dropout=dropout, batch_first=True)
        self.attn_dropout = nn.Dropout(dropout)

        self.conv_norm = nn.LayerNorm(embed_dim)
        self.conv_pointwise_in = nn.Linear(embed_dim, embed_dim * 2)
        self.conv_depthwise = nn.Conv1d(
            embed_dim,
            embed_dim,
            kernel_size=conv_kernel,
            padding=conv_kernel // 2,
            groups=embed_dim,
        )
        self.conv_batch_norm = nn.BatchNorm1d(embed_dim)
        self.conv_pointwise_out = nn.Linear(embed_dim, embed_dim)
        self.conv_dropout = nn.Dropout(dropout)

        self.ffn_norm = nn.LayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * expansion),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim * expansion, embed_dim),
            nn.Dropout(dropout),
        )
        self.final_norm = nn.LayerNorm(embed_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        normalized = self.attn_norm(inputs)
        attended, _ = self.attn(normalized, normalized, normalized, need_weights=False)
        outputs = inputs + self.attn_dropout(attended)

        conv = self.conv_norm(outputs)
        conv = torch_f.glu(self.conv_pointwise_in(conv), dim=-1)
        conv = self.conv_depthwise(conv.transpose(1, 2))
        conv = torch_f.silu(self.conv_batch_norm(conv)).transpose(1, 2)
        outputs = outputs + self.conv_dropout(self.conv_pointwise_out(conv))

        outputs = outputs + self.ffn(self.ffn_norm(outputs))
        return self.final_norm(outputs)


class KeywordConformer(nn.Module):
    """Convolution-augmented attention model tuned for short speech commands."""

    def __init__(
        self,
        num_classes: int = len(LABELS),
        frontend_channels: int = 48,
        embed_dim: int = 128,
        depth: int = 4,
        heads: int = 4,
        conv_kernel: int = 15,
        dropout: float = 0.1,
        expected_frames: int = 98,
    ) -> None:
        super().__init__()
        if embed_dim % heads != 0:
            raise ValueError("embed_dim must be divisible by heads")
        if depth < 1:
            raise ValueError("depth must be at least 1")

        self.frontend = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, frontend_channels, kernel_size=3, stride=(2, 1), padding=1, bias=False),
            nn.BatchNorm2d(frontend_channels),
            nn.SiLU(),
        )
        reduced_mels = math.ceil(math.ceil(N_MELS / 2) / 2)
        self.input_projection = nn.Linear(frontend_channels * reduced_mels, embed_dim)
        self.position = nn.Parameter(torch.zeros(1, expected_frames, embed_dim))
        self.blocks = nn.ModuleList(
            [
                ConformerBlock(embed_dim=embed_dim, heads=heads, conv_kernel=conv_kernel, dropout=dropout)
                for _ in range(depth)
            ]
        )
        self.pool_score = nn.Linear(embed_dim, 1)
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )
        nn.init.trunc_normal_(self.position, std=0.02)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.frontend(inputs)
        tokens = features.permute(0, 3, 1, 2).flatten(2)
        tokens = self.input_projection(tokens)
        tokens = tokens + self.position[:, : tokens.size(1)]

        for block in self.blocks:
            tokens = block(tokens)

        weights = torch.softmax(self.pool_score(tokens), dim=1)
        embedding = (tokens * weights).sum(dim=1)
        return self.head(embedding)


def build_model(
    name: str,
    num_classes: int = len(LABELS),
    dropout: float | None = None,
    cnn_base_channels: int = 32,
    cnn_blocks: int = 4,
    cnn_rnn_channels: int = 64,
    gru_hidden: int = 128,
    gru_layers: int = 2,
    conformer_frontend_channels: int = 48,
    conformer_embed_dim: int = 128,
    conformer_depth: int = 4,
    conformer_heads: int = 4,
    conformer_conv_kernel: int = 15,
) -> nn.Module:
    if name == "cnn":
        return SmallResNet(
            num_classes=num_classes,
            base_channels=cnn_base_channels,
            residual_blocks=cnn_blocks,
            dropout=0.2 if dropout is None else dropout,
        )
    if name == "cnn-rnn":
        return CnnRnnHybrid(
            num_classes=num_classes,
            cnn_channels=cnn_rnn_channels,
            gru_hidden=gru_hidden,
            gru_layers=gru_layers,
            dropout=0.2 if dropout is None else dropout,
        )
    if name == "conformer":
        return KeywordConformer(
            num_classes=num_classes,
            frontend_channels=conformer_frontend_channels,
            embed_dim=conformer_embed_dim,
            depth=conformer_depth,
            heads=conformer_heads,
            conv_kernel=conformer_conv_kernel,
            dropout=0.1 if dropout is None else dropout,
        )
    raise ValueError(f"Unknown model '{name}'")
