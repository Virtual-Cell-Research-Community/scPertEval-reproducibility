"""Per-cell training sequence subsampling for scGPT perturbation fine-tuning."""

from __future__ import annotations

import torch


def select_training_gene_ids(
    pert_flags: torch.Tensor,
    max_seq_len: int,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample up to ``max_seq_len`` unique gene indices per cell while retaining ``pert_flags > 0``.

    When ``n_genes > max_seq_len``, naive ``torch.randperm(n_genes)[:max_seq_len]`` drops a
    single-gene perturbation's ``pert_flags == 1`` token with probability ``1 - max_seq_len /
    n_genes`` (82.06% on the 8,563-gene K562 panel at ``max_seq_len = 1536``), presenting an
    all-zero ``pert_flags`` vector indistinguishable from an unperturbed control cell while
    supervising on perturbed expression. Assigning every ``pert_flags > 0`` gene priority above
    i.i.d. ``Uniform(0, 1)`` keys for unperturbed genes retains 100% of perturbed target tokens
    and samples the remaining ``max_seq_len - n_pert`` genes uniformly without replacement per
    cell, followed by a uniform within-sequence permutation.
    """
    if pert_flags.ndim != 2:
        raise ValueError(f"pert_flags must have shape (batch_size, n_genes), got {tuple(pert_flags.shape)}")
    if max_seq_len <= 0:
        raise ValueError(f"max_seq_len must be positive, got {max_seq_len}")

    batch_size, n_genes = pert_flags.shape
    device = pert_flags.device
    if n_genes <= max_seq_len:
        return torch.arange(n_genes, device=device, dtype=torch.long).unsqueeze(0).expand(batch_size, -1).clone()

    pert_mask = pert_flags > 0
    max_perts = int(pert_mask.sum(dim=1).max().item()) if batch_size > 0 else 0
    if max_perts > max_seq_len:
        raise ValueError(f"cell has {max_perts} perturbed genes, exceeding max_seq_len={max_seq_len}")

    scores = torch.rand((batch_size, n_genes), device=device, generator=generator, dtype=torch.float32)
    scores = scores + pert_mask.to(dtype=torch.float32) * 2.0
    selected = scores.topk(max_seq_len, dim=1, largest=True, sorted=False).indices
    order = torch.rand((batch_size, max_seq_len), device=device, generator=generator, dtype=torch.float32).argsort(
        dim=1
    )
    return selected.gather(1, order)


def slice_training_sequences(
    ori_gene_values: torch.Tensor,
    pert_flags: torch.Tensor,
    target_values: torch.Tensor,
    max_seq_len: int,
    *,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select per-cell gene indices and gather aligned values, pert flags, and targets."""
    bs, n_genes = pert_flags.shape
    input_gene_ids = select_training_gene_ids(pert_flags, max_seq_len, generator=generator)
    input_values = ori_gene_values.view(bs, n_genes).gather(1, input_gene_ids)
    input_pert_flags = pert_flags.gather(1, input_gene_ids)
    sliced_targets = target_values.view(bs, n_genes).gather(1, input_gene_ids)
    return input_gene_ids, input_values, input_pert_flags, sliced_targets
