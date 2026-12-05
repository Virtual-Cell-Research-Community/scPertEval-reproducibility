"""Scouter's optimized loss must retain equal weight per condition and its gradients."""

from types import SimpleNamespace

import numpy as np
import pytest


def test_scouter_loss_matches_pinned_upstream_for_unbalanced_batches():
    torch = pytest.importorskip("torch")
    reference = pytest.importorskip("scouter._utils").gears_loss
    from models.scouter.loss import ConditionLoss

    generator = torch.Generator().manual_seed(42)
    masks = {"A+ctrl": np.array([3, 5, 12]), "B+ctrl": np.array([0, 5]), "C+ctrl": np.arange(16)}
    model = SimpleNamespace(n_genes=16, embd_idx_dict={"A": 0, "B": 1, "C": 2, "ctrl": 3}, device="cpu")
    batched_loss = ConditionLoss(model, masks)
    for targets in ([0], [1, 2], [0, 2, 1, 1, 2, 1, 0, 1, 0]):
        names = [list(masks)[target] for target in targets]
        embeddings = torch.tensor([[target, 3] for target in targets])
        shape = (len(targets), 16)
        prediction = torch.randn(shape, generator=generator, requires_grad=True)
        truth = torch.randn(shape, generator=generator)
        control = torch.randn(shape, generator=generator)
        upstream = reference(prediction, truth, control, names, masks, 2, 0.5)
        optimized = batched_loss(prediction, truth, control, embeddings, 2, 0.5)
        torch.testing.assert_close(upstream, optimized)
        torch.testing.assert_close(torch.autograd.grad(upstream, prediction), torch.autograd.grad(optimized, prediction))
