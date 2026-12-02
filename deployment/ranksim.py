"""

RankSim: Ranking Similarity Regularization for Deep Imbalanced Regression
(Gong et al., ICML 2022).

The regularizer encourages the ordering of feature similarities, within a batch, to
match the ordering of label similarities: for an anchor sample, the sample whose label
is closest should also have the most similar feature vector, the second closest the
second most similar, and so on. Ranking is made differentiable with the black-box
combinatorial-solver trick of Rolinek et al. (2020).

Here it is applied to the patch's center-pixel penultimate feature vector (B, C), with
the GEDI AGB value as the label.

"""

import torch
import torch.nn.functional as F


def rank_normalised(seq):
    """ Rank the entries of each row of `seq` (descending), returning ranks in [1, n]. """
    return (torch.argsort(torch.argsort(seq, dim=1, descending=True), dim=1) + 1).to(dtype=seq.dtype)


class TrueRanker(torch.autograd.Function):
    """ Differentiable ranking via black-box combinatorial differentiation. """

    @staticmethod
    def forward(ctx, sequence, lambda_val):
        rank = rank_normalised(sequence)
        ctx.lambda_val = lambda_val
        ctx.save_for_backward(sequence, rank)
        return rank

    @staticmethod
    def backward(ctx, grad_output):
        sequence, rank = ctx.saved_tensors
        sequence_prime = sequence + ctx.lambda_val * grad_output
        rank_prime = rank_normalised(sequence_prime)
        gradient = -(rank - rank_prime) / (ctx.lambda_val + 1e-8)
        return gradient, None


def batchwise_ranking_regularizer(features, targets, lambda_val=2.0):
    """
    Compute the RankSim regularization loss over a batch.

    Args:
    - features (torch.Tensor): (B, C) penultimate feature vectors (with gradient).
    - targets (torch.Tensor): (B,) continuous labels.
    - lambda_val (float): interpolation strength for the black-box ranking gradient.

    Returns:
    - torch.Tensor: scalar regularization loss.
    """
    # Cosine similarity space
    features = F.normalize(features, dim=1)

    # Reduce ties (and the influence of over-represented labels) by keeping one random
    # sample per unique target value.
    unique_targets = torch.unique(targets)
    if unique_targets.numel() < targets.numel():
        idxs = []
        for u in unique_targets:
            pool = (targets == u).nonzero(as_tuple=False).squeeze(1)
            idxs.append(pool[torch.randint(len(pool), (1,), device=pool.device)])
        sel = torch.cat(idxs)
        features, targets = features[sel], targets[sel]

    n = features.size(0)
    if n < 3:
        # Not enough distinct samples to define a ranking
        return features.sum() * 0.0

    loss = 0.0
    for i in range(n):
        # Rank other samples by label closeness to anchor i (closest -> rank 1)
        label_ranks = rank_normalised(-torch.abs(targets[i] - targets).unsqueeze(0))   # (1, n)
        # Feature similarities to anchor i
        sims = torch.matmul(features[i].unsqueeze(0), features.t())                     # (1, n)
        feat_ranks = TrueRanker.apply(sims, lambda_val)
        loss = loss + F.mse_loss(feat_ranks, label_ranks)

    return loss / n
