"""
Tests for MultiSimilarityLoss and RankedListLoss (dev/model/losses.py), review round 1 loss comparison.
Each vectorized loss is compared with a direct per-anchor loop transcription of the paper's equations.
Usage: python -m dev.review_experiments.loss_comparison.test_losses
"""
import math
import torch
import torch.nn.functional as F

from dev.model.losses import LOSSES, MPRCLoss, MultiSimilarityLoss, RankedListLoss


def batch(seed=0, n_groups=6, group=3, n_single=10, d=32):
    g = torch.Generator().manual_seed(seed)
    labels = torch.cat([torch.arange(n_groups).repeat_interleave(group), 100 + torch.arange(n_single)])
    feats = torch.randn(len(labels), d, generator=g, dtype=torch.float64)
    return feats, labels


def ms_reference(feats, labels, alpha=2.0, beta=50.0, base=1.0, eps=0.1):
    f = F.normalize(feats, dim=-1)
    S = f @ f.T
    B, total = len(labels), 0.0
    for i in range(B):
        P = [j for j in range(B) if j != i and labels[j] == labels[i]]
        N = [j for j in range(B) if labels[j] != labels[i]]
        min_pos = min(S[i, j].item() for j in P) if P else math.inf
        max_neg = max(S[i, j].item() for j in N) if N else -math.inf
        Pk = [j for j in P if S[i, j] < max_neg + eps]
        Nk = [j for j in N if S[i, j] > min_pos - eps]
        total += math.log1p(sum(math.exp(-alpha * (S[i, j].item() - base)) for j in Pk)) / alpha
        total += math.log1p(sum(math.exp(beta * (S[i, j].item() - base)) for j in Nk)) / beta
    return total / B


def rll_reference(feats, labels, alpha=1.2, m=0.4, t_n=10.0, lam=0.5):
    f = F.normalize(feats, dim=-1)
    D = torch.cdist(f, f)
    B, total = len(labels), 0.0
    for i in range(B):
        P = [j for j in range(B) if j != i and labels[j] == labels[i] and D[i, j] > alpha - m]
        N = [j for j in range(B) if labels[j] != labels[i] and D[i, j] < alpha]
        LP = sum(D[i, j].item() - (alpha - m) for j in P) / len(P) if P else 0.0
        w = [math.exp(t_n * (alpha - D[i, j].item())) for j in N]
        LN = sum(wj * (alpha - D[i, j].item()) for wj, j in zip(w, N)) / sum(w) if N else 0.0
        total += (1 - lam) * LP + lam * LN
    return total / B


def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    assert cond, name


def main():
    check("default loss_type is MPRCL", LOSSES["mprcl"] is MPRCLoss)
    for seed in range(5):
        feats, labels = batch(seed)
        ms = MultiSimilarityLoss()(feats, None, labels).item()
        check(f"MS matches loop reference (seed {seed}): {ms:.6f}", abs(ms - ms_reference(feats, labels)) < 1e-5)
        rll = RankedListLoss()(feats, None, labels).item()
        check(f"RLL matches loop reference (seed {seed}): {rll:.6f}", abs(rll - rll_reference(feats, labels)) < 1e-5)

    for cls in (MultiSimilarityLoss, RankedListLoss):
        feats, labels = batch(1)
        x = feats.clone().float().requires_grad_(True)
        loss = cls()(x, None, labels)
        loss.backward()
        check(f"{cls.__name__}: finite loss and finite, non-zero gradient",
              torch.isfinite(loss).item() and torch.isfinite(x.grad).all().item() and x.grad.abs().sum().item() > 0)

        # well-separated embedding (positives identical, groups orthogonal) has a lower loss than a random one
        d = 64
        good = torch.zeros(len(labels), d)
        for k, lab in enumerate(labels.tolist()):
            good[k, (lab % 100 if lab < 100 else 6 + (lab - 100)) % d] = 1.0
        check(f"{cls.__name__}: separated embedding < random embedding",
              cls()(good, None, labels).item() < cls()(torch.randn(len(labels), d), None, labels).item())

        no_pos = torch.arange(12)
        check(f"{cls.__name__}: batch without positives gives a finite loss",
              torch.isfinite(cls()(torch.randn(12, 32), None, no_pos)).item())

        half = torch.randn(len(labels), 32).half()
        check(f"{cls.__name__}: float16 input gives a finite loss", torch.isfinite(cls()(half, None, labels)).item())

    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
