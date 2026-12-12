import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from config import DEFAULT_MARGIN
except ImportError:
    from ..config import DEFAULT_MARGIN


class ContrastiveLoss(nn.Module):
    """
    Contrastive Loss for Siamese Deep Metric Learning.
    
    Formula:
    L(d, y) = 0.5 * [ pos_weight * y * d^2 + (1 - y) * max(0, margin - d)^2 ]
    
    where:
    - d = ||emb1 - emb2||_2 (Euclidean distance on unit hypersphere)
    - y = 1 for match (genuine / same signer)
    - y = 0 for non-match (forgery / different signer)
    - margin = minimum distance required between non-matching embeddings
    - pos_weight = weighting multiplier to counter class imbalance between genuine and forgery pairs
    """

    def __init__(self, margin: float = DEFAULT_MARGIN, eps: float = 1e-8, pos_weight: float = 1.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin
        self.eps = eps
        self.pos_weight = pos_weight

    def forward(self, emb1: torch.Tensor, emb2: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Calculates contrastive loss over a batch of embedding pairs.
        
        Parameters:
        - emb1: torch.Tensor of shape (B, D)
        - emb2: torch.Tensor of shape (B, D)
        - target: torch.Tensor of shape (B,) or (B, 1) with values 1.0 (match) or 0.0 (non-match)
        """
        if target.dim() > 1:
            target = target.squeeze()

        # Compute Euclidean distance between paired embeddings
        distances = F.pairwise_distance(emb1, emb2, p=2, eps=self.eps)

        # Loss components
        loss_match = target * torch.pow(distances, 2) * self.pos_weight
        loss_non_match = (1.0 - target) * torch.pow(torch.clamp(self.margin - distances, min=0.0), 2)

        loss = 0.5 * torch.mean(loss_match + loss_non_match)
        return loss


class TripletLoss(nn.Module):
    """
    Triplet Margin Loss for Metric Learning.

    Formula:
    L(a, p, n) = max(0, d(a, p) - d(a, n) + margin)

    where:
    - a: Anchor genuine embedding (B, D)
    - p: Positive genuine embedding (B, D)
    - n: Negative forgery embedding (B, D)
    """

    def __init__(self, margin: float = 0.5, eps: float = 1e-8):
        super(TripletLoss, self).__init__()
        self.margin = margin
        self.eps = eps

    def forward(self, anchor: torch.Tensor, positive: torch.Tensor, negative: torch.Tensor) -> torch.Tensor:
        d_pos = F.pairwise_distance(anchor, positive, p=2, eps=self.eps)
        d_neg = F.pairwise_distance(anchor, negative, p=2, eps=self.eps)

        loss = torch.clamp(d_pos - d_neg + self.margin, min=0.0)
        return torch.mean(loss)
