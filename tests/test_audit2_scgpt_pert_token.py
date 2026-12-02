"""Regression tests for scGPT training gene subsampling with pert_flags retention (A6.2)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from models.scgpt.sequence_sampling import select_training_gene_ids, slice_training_sequences


def test_k562_scale_sequence_sampling_retains_every_perturbed_token() -> None:
    batch_size = 64
    n_genes = 8563
    max_seq_len = 1536
    gen = torch.Generator().manual_seed(2026)

    pert_flags = torch.zeros((batch_size, n_genes), dtype=torch.long)
    # 56 single-gene perturbations spread across the full 8,563-gene panel, 4 two-gene combos, 4 controls.
    single_targets = torch.linspace(0, n_genes - 1, steps=56, dtype=torch.long)
    for row, gene_idx in enumerate(single_targets.tolist()):
        pert_flags[row, gene_idx] = 1
    for offset in range(4):
        row = 56 + offset
        pert_flags[row, 100 + offset] = 1
        pert_flags[row, 7000 + offset] = 1
    # Rows 60..63 remain all-zero controls.

    ori_values = torch.arange(batch_size * n_genes, dtype=torch.float32).view(batch_size, n_genes)
    target_values = -ori_values

    input_gene_ids, input_values, input_pert_flags, sliced_targets = slice_training_sequences(
        ori_values,
        pert_flags,
        target_values,
        max_seq_len,
        generator=gen,
    )

    assert input_gene_ids.shape == (batch_size, max_seq_len)
    assert input_values.shape == (batch_size, max_seq_len)
    assert input_pert_flags.shape == (batch_size, max_seq_len)
    assert sliced_targets.shape == (batch_size, max_seq_len)

    # Every row samples strictly unique gene indices in 0..n_genes-1 without replacement.
    for row in range(batch_size):
        unique_ids = torch.unique(input_gene_ids[row])
        assert len(unique_ids) == max_seq_len
        assert int(unique_ids.min()) >= 0
        assert int(unique_ids.max()) < n_genes

    # 100% of perturbed tokens (`pert_flags == 1`) are retained in every cell.
    expected_pert_counts = (pert_flags > 0).sum(dim=1)
    actual_pert_counts = (input_pert_flags == 1).sum(dim=1)
    assert torch.equal(actual_pert_counts, expected_pert_counts)

    for row, gene_idx in enumerate(single_targets.tolist()):
        assert gene_idx in set(input_gene_ids[row].tolist())

    # Gathered expression values and targets stay aligned with the selected gene IDs; vocab mapping preserves shape.
    assert torch.equal(input_values, ori_values.gather(1, input_gene_ids))
    assert torch.equal(sliced_targets, target_values.gather(1, input_gene_ids))
    vocab_ids = np.arange(10_000, 10_000 + n_genes, dtype=np.int64)
    mapped = torch.as_tensor(vocab_ids[input_gene_ids.reshape(-1).numpy()], dtype=torch.long).view_as(input_gene_ids)
    assert mapped.shape == (batch_size, max_seq_len)
    assert torch.equal(mapped, input_gene_ids + 10_000)


def test_pert_token_position_is_uniformly_permuted_and_background_is_unbiased() -> None:
    # Verify perturbed gene is not pinned to slot 0 and unperturbed background genes are sampled uniformly.
    n_draws = 600
    n_genes = 20
    max_seq_len = 5
    target_gene = 17
    gen = torch.Generator().manual_seed(42)

    pert_flags = torch.zeros((n_draws, n_genes), dtype=torch.long)
    pert_flags[:, target_gene] = 1

    sampled = select_training_gene_ids(pert_flags, max_seq_len, generator=gen)
    assert sampled.shape == (n_draws, max_seq_len)

    # Target gene appears in every draw, distributed across all sequence positions rather than fixed at index 0.
    target_positions = (sampled == target_gene).nonzero(as_tuple=False)
    assert len(target_positions) == n_draws
    distinct_slots = set(target_positions[:, 1].tolist())
    assert distinct_slots == set(range(max_seq_len))

    # Each of the 19 unperturbed genes should appear with probability (5 - 1) / 19 = 4 / 19 ~= 0.2105.
    counts = torch.bincount(sampled.reshape(-1), minlength=n_genes).to(torch.float64)
    assert int(counts[target_gene].item()) == n_draws
    unperturbed_rates = counts[[g for g in range(n_genes) if g != target_gene]] / n_draws
    expected_rate = (max_seq_len - 1) / (n_genes - 1)
    assert torch.all((unperturbed_rates > expected_rate - 0.08) & (unperturbed_rates < expected_rate + 0.08))


def test_select_training_gene_ids_passthrough_and_validation_guards() -> None:
    pert_flags = torch.tensor([[0, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.long)
    full = select_training_gene_ids(pert_flags, max_seq_len=8)
    assert full.shape == (2, 4)
    assert torch.equal(full[0], torch.tensor([0, 1, 2, 3]))
    assert torch.equal(full[1], torch.tensor([0, 1, 2, 3]))

    with pytest.raises(ValueError, match="exceeding max_seq_len"):
        select_training_gene_ids(torch.tensor([[1, 1, 1, 0]], dtype=torch.long), max_seq_len=2)

    with pytest.raises(ValueError, match="must be positive"):
        select_training_gene_ids(pert_flags, max_seq_len=0)

    with pytest.raises(ValueError, match="shape"):
        select_training_gene_ids(torch.zeros(4, dtype=torch.long), max_seq_len=2)
