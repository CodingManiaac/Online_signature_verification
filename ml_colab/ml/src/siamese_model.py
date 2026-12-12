import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional

try:
    from config import DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM
except ImportError:
    from ..config import DEFAULT_SEQUENCE_LENGTH, EMBEDDING_DIM


class SignatureEncoder(nn.Module):
    """
    High-Performance Hybrid 1D Temporal Convolutional + Bidirectional GRU
    + Temporal Attention Metric Encoder for dynamic online signature sequences.

    Architecture pipeline:
    1. Multi-scale 1D Temporal Conv layers: extract fine-grained local kinematic & stroke patterns.
    2. Bidirectional GRU (BiGRU): models chronological sequence progression & long-range temporal context.
    3. Self-Attention + Max Temporal Pooling: dynamically weights critical signature inflection points.
    4. Projection Head & L2 Normalization: projects to unit hypersphere for contrastive metric learning.
    """

    def __init__(
        self,
        feature_dim: int = 10,
        sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_channels: int = 64,
        normalize_embeddings: bool = True,
        dropout: float = 0.2,
    ):
        super(SignatureEncoder, self).__init__()
        self.feature_dim = feature_dim
        self.sequence_length = sequence_length
        self.embedding_dim = embedding_dim
        self.hidden_channels = hidden_channels
        self.normalize_embeddings = normalize_embeddings

        # 1D Temporal Convolutional Backbone (extracts local stroke patterns)
        # Conv block 1: (B, F, T) -> (B, hidden_channels, T//2)
        self.conv1 = nn.Conv1d(
            in_channels=feature_dim,
            out_channels=hidden_channels,
            kernel_size=5,
            padding=2
        )
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Conv block 2: (B, hidden_channels, T//2) -> (B, hidden_channels, T//4)
        self.conv2 = nn.Conv1d(
            in_channels=hidden_channels,
            out_channels=hidden_channels,
            kernel_size=5,
            padding=2
        )
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool1d(kernel_size=2, stride=2)

        # Bidirectional GRU for sequence dynamics & stroke ordering
        # Input: (B, T//4, hidden_channels) -> Output: (B, T//4, hidden_channels * 2)
        self.gru = nn.GRU(
            input_size=hidden_channels,
            hidden_size=hidden_channels,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if dropout > 0 else 0.0
        )

        # Temporal Attention Mechanism
        self.attention = nn.Sequential(
            nn.Linear(hidden_channels * 2, hidden_channels),
            nn.Tanh(),
            nn.Linear(hidden_channels, 1)
        )

        # Combined representation dimension:
        # attended (hidden_channels * 2) + max_pooled (hidden_channels * 2) = hidden_channels * 4
        combined_dim = hidden_channels * 4

        # Fully Connected Linear Projection to Metric Embedding Space
        self.fc1 = nn.Linear(combined_dim, hidden_channels * 2)
        self.bn_fc = nn.BatchNorm1d(hidden_channels * 2)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_channels * 2, embedding_dim)

        # Legacy attribute preserved for backward compatibility
        self.global_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass converting input sequence tensor into metric embedding.
        Input: (B, T, F) or (B, F, T) or (T, F)
        Output: (B, embedding_dim)
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, T, F)

        # Ensure (B, F, T) for Conv1d
        if x.dim() == 3 and x.shape[1] == self.sequence_length and x.shape[2] == self.feature_dim:
            x = x.transpose(1, 2)
        elif x.dim() == 3 and x.shape[1] != self.feature_dim and x.shape[2] == self.feature_dim:
            x = x.transpose(1, 2)

        # Conv Block 1
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.pool1(out)

        # Conv Block 2
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.pool2(out)

        # Pass to BiGRU: transpose (B, C, T') -> (B, T', C)
        gru_in = out.transpose(1, 2)
        gru_out, _ = self.gru(gru_in)  # (B, T', hidden_channels * 2)

        # Temporal Attention Pooling
        attn_logits = self.attention(gru_out)  # (B, T', 1)
        attn_weights = F.softmax(attn_logits, dim=1)  # (B, T', 1)
        attended = torch.sum(attn_weights * gru_out, dim=1)  # (B, hidden_channels * 2)

        # Temporal Max Pooling (captures maximum velocity/acceleration salience)
        max_pooled, _ = torch.max(gru_out, dim=1)  # (B, hidden_channels * 2)

        # Multi-perspective context: attended sequence + peak salient dynamics
        combined = torch.cat([attended, max_pooled], dim=-1)  # (B, hidden_channels * 4)

        # Projection Head
        feat = F.relu(self.fc1(combined))
        if feat.size(0) > 1 or not self.training:
            feat = self.bn_fc(feat)
        feat = self.dropout(feat)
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
