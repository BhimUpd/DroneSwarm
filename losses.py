"""
losses.py: Chamfer distance (training loss, Eq. 1) and a formation-fidelity metric.

All functions take point clouds shaped (B, N, 3) or (N, 3).
"""
import torch


def _pairwise_sq_dist(a, b):
    """a: (B, N, 3), b: (B, M, 3) -> (B, N, M) squared distances."""
    # exact mode: the default matmul trick leaves ~1e-8 error, so chamfer(x, x) != 0
    return torch.cdist(a, b, compute_mode="donot_use_mm_for_euclid_dist") ** 2


def chamfer(pred, gt, reduce=True):
    """
    Symmetric Chamfer distance (squared).

    For every predicted point, take the squared distance to its nearest
    ground-truth point, and vice versa, then average both directions.
    Point order does not matter.

    Returns a scalar (mean over batch) or a (B,) tensor if reduce=False.
    """
    if pred.dim() == 2:
        pred, gt = pred.unsqueeze(0), gt.unsqueeze(0)
    d = _pairwise_sq_dist(pred, gt)                    # (B, N, M)
    per_sample = d.min(2).values.mean(1) + d.min(1).values.mean(1)
    return per_sample.mean() if reduce else per_sample


@torch.no_grad()
def formation_fidelity(pred, gt, threshold=0.05):
    """
    Simple formation-fidelity score in [0, 1], per sample.

    Fraction of ground-truth points that have a predicted point within
    `threshold` (in normalized units), averaged with the same fraction in the
    other direction. 1.0 means a perfect match. This is our own definition;
    if the paper's FF is defined differently, update it here and note it.
    """
    if pred.dim() == 2:
        pred, gt = pred.unsqueeze(0), gt.unsqueeze(0)
    d = torch.cdist(pred, gt)                          # (B, N, M)
    recall = (d.min(1).values < threshold).float().mean(1)
    precision = (d.min(2).values < threshold).float().mean(1)
    return 0.5 * (recall + precision)
