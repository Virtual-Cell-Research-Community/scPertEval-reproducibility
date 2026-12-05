"""Scouter's equal-condition masked loss for single-target CRISPRi batches."""

import torch


class ConditionLoss:
    def __init__(self, model, masks):
        # The adapter's input contract uses <target>+ctrl, so the first
        # embedding index uniquely identifies the condition.
        self.mask = torch.zeros(len(model.embd_idx_dict), model.n_genes, dtype=torch.bool)
        for condition, genes in masks.items():
            target, control = condition.split("+")
            if control != "ctrl" or not len(genes):
                raise ValueError(f"Invalid condition or empty loss mask: {condition}")
            self.mask[model.embd_idx_dict[target], genes] = True
        self.mask = self.mask.to(model.device)
        self.n_genes = self.mask.sum(dim=1)

    def __call__(self, pred, observed, control, embeddings, gamma, direction_weight):
        target = embeddings[:, 0]
        counts = torch.zeros(len(self.mask), dtype=pred.dtype, device=pred.device)
        counts.scatter_add_(0, target, torch.ones_like(target, dtype=pred.dtype))
        error = (observed - pred).abs().pow(2 + gamma)
        direction = (observed - control).sign() - (pred - control).sign()
        element_loss = error + direction_weight * direction.square()
        # First average over genes, then cells of each condition, then conditions.
        cell_mean = (element_loss * self.mask[target]).sum(dim=1) / self.n_genes[target]
        return (cell_mean / counts[target]).sum() / counts.count_nonzero()
