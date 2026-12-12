import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

try:
    from config import DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM
except ImportError:
    from ..config import DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM


class DepthwiseSeparableConv1d(nn.Module):
    """
    1D Depthwise Separable Convolution block (DWSCNN).
    Applies spatial/temporal filtering per channel independently, followed by pointwise projection.
    Drastically reduces parameters and computational complexity, preventing overfitting on small signature datasets.
    """
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, padding: int):
        super().__init__()
        self.depthwise = nn.Conv1d(
            in_channels, in_channels, kernel_size=kernel_size, padding=padding, groups=in_channels
        )
        self.pointwise = nn.Conv1d(in_channels, out_channels, kernel_size=1)
        self.bn = nn.BatchNorm1d(out_channels)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        return self.act(x)


class SignatureEncoder(nn.Module):
    """
    Lightweight Depthwise Separable 1D CNN (DWSCNN) for Online Signature Verification.
    Based on the IEEE Access 2024 architecture principles (J. Zheng et al.).

    Key advantages:
    1. Parameter efficiency: ~86K parameters (vs. 300K+ in heavy BiGRU), eliminating overfitting on small user splits.
    2. Multi-scale temporal representation: Hierarchical feature extraction over dynamic kinematic channels.
    3. Strong regularization: Dropout (0.3) + GELU activations + BatchNorm + L2 hypersphere normalization.
    """

    def __init__(
        self,
        feature_dim: int = 10,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_channels: int = 64,
        normalize_embeddings: bool = True,
        dropout: float = 0.3,
    ):
        super(SignatureEncoder, self).__init__()
        self.feature_dim = feature_dim
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.hidden_channels = hidden_channels
        self.normalize_embeddings = normalize_embeddings

        # Stage 1: Standard Temporal Conv (captures raw coordinate & kinematic deltas)
        self.conv1 = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=32,
            kernel_size=5,
            padding=2
        )
        self.bn1 = nn.BatchNorm1d(32)
        self.act1 = nn.GELU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)  # T -> T//2 (50)

        # Stage 2: Depthwise Separable Conv Block (local stroke curve dynamics)
        self.dws2 = DepthwiseSeparableConv1d(
            in_channels=32,
            out_channels=64,
            kernel_size=5,
            padding=2
        )
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)  # 50 -> 25
        self.drop2 = nn.Dropout(dropout)

        # Stage 3: Depthwise Separable Conv Block (holistic stroke transitions)
        self.dws3 = DepthwiseSeparableConv1d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )
        self.pool3 = nn.AdaptiveAvgPool1d(4)  # Fixed multi-scale temporal pooling: 4 segments

        # Multi-scale feature dimension: 128 channels * 4 segments = 512
        pooled_dim = 128 * 4

        # Fully Connected Metric Projection Head
        self.fc1 = nn.Linear(pooled_dim, 128)
        self.bn_fc = nn.BatchNorm1d(128)
        self.act_fc = nn.GELU()
        self.drop_fc = nn.Dropout(dropout)
        self.fc2 = nn.Linear(128, embedding_dim)

        # Legacy attribute preserved for compatibility
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass converting input sequence tensor into L2-normalized metric embedding.
        Input: (B, T, F) or (B, F, T) or (T, F)
        Output: (B, embedding_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, T, F)

        # Convert (B, T, F) to (B, F, T) for PyTorch Conv1d convention
        if x.dim() == 3 and x.shape[1] == self.sequence_length and x.shape[2] == self.feature_dim:
            x = x.transpose(1, 2)
        elif x.dim() == 3 and x.shape[1] != self.feature_dim and x.shape[2] == self.feature_dim:
            x = x.transpose(1, 2)

        # Stage 1: Initial conv
        out = self.act1(self.bn1(self.conv1(x)))
        out = self.pool1(out)

        # Stage 2: Depthwise separable
        out = self.dws2(out)
        out = self.pool2(out)
        out = self.drop2(out)

        # Stage 3: Depthwise separable + temporal pooling
        out = self.dws3(out)
        out = self.pool3(out)  # (B, 128, 4)

        # Flatten multi-scale temporal tokens
        flat = out.flatten(1)  # (B, 512)

        # Projection head
        feat = self.act_fc(self.fc1(flat))
        if feat.size(0) > 1 or not self.training:
            feat = self.bn_fc(feat)
        feat = self.drop_fc(feat)
        embeddings = self.fc2(feat)

        if self.normalize_embeddings:
            embeddings = F.normalize(embeddings, p=2, dim=-1)

        return embeddings


class SiameseNetwork(nn.Module):
    """
    Siamese Metric Learning Architecture.
    Contains a SINGLE shared encoder instance passed to both branches,
    guaranteeing identical weights for both signature 1 and signature 2.
    """

    def __init__(self, encoder: Optional[SignatureEncoder] = None, **kwargs):
        super(SiameseNetwork, self).__init__()
        if encoder is not None:
            self.encoder = encoder
        else:
            self.encoder = SignatureEncoder(**kwargs)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for a pair of dynamic signature sequences.
        Both branches pass through the SAME shared encoder.
        """
        emb1 = self.encoder(x1)
        emb2 = self.encoder(x2)
        return emb1, emb2

    def extract_embedding(self, x: torch.Tensor) -> torch.Tensor:
        """
        Inference utility: Extracts embedding for a single signature sequence.
        """
        return self.encoder(x)
