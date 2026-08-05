"""Parity checks for the Trainium static-shape weighted-loss adaptation."""

import os
import sys

import pytest
import torch
import torch.nn.functional as F


sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from gpn_star_neuron.modeling import compute_loss


def upstream_hard_loss(logits, labels, weights, vocab_size):
    labels = labels.reshape(-1)
    include = labels != -100
    token_loss = F.cross_entropy(
        logits.reshape(-1, vocab_size)[include],
        labels[include],
        reduction="none",
    )
    weights = weights.reshape(-1)[include]
    return (token_loss * weights).sum() / weights.sum()


def upstream_soft_loss(logits, probabilities, weights, vocab_size):
    probabilities = probabilities.reshape(-1, vocab_size)
    include = (probabilities != 0).any(dim=-1)
    token_loss = F.cross_entropy(
        logits.reshape(-1, vocab_size)[include],
        probabilities[include],
        reduction="none",
    )
    weights = weights.reshape(-1)[include]
    return (token_loss * weights / weights.sum()).sum()


@pytest.mark.parametrize("seed", range(5))
def test_weighted_hard_loss_and_gradient_match_upstream(seed):
    torch.manual_seed(seed)
    logits = torch.randn(2, 7, 3, 6, requires_grad=True)
    labels = torch.randint(0, 6, (2, 7, 3))
    labels.masked_fill_(torch.rand(labels.shape) > 0.35, -100)
    weights = torch.rand(labels.shape)

    expected = upstream_hard_loss(logits, labels, weights, 6)
    actual = compute_loss(logits, labels, None, weights, 6)
    (expected_gradient,) = torch.autograd.grad(expected, logits, retain_graph=True)
    (actual_gradient,) = torch.autograd.grad(actual, logits)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("seed", range(5))
def test_weighted_soft_loss_and_gradient_match_upstream(seed):
    torch.manual_seed(seed)
    logits = torch.randn(2, 7, 3, 6, requires_grad=True)
    probabilities = torch.softmax(torch.randn_like(logits), dim=-1)
    include = torch.rand(probabilities.shape[:-1]) < 0.35
    probabilities = probabilities * include[..., None]
    weights = torch.rand(probabilities.shape[:-1])

    expected = upstream_soft_loss(logits, probabilities, weights, 6)
    actual = compute_loss(logits, None, probabilities, weights, 6)
    (expected_gradient,) = torch.autograd.grad(expected, logits, retain_graph=True)
    (actual_gradient,) = torch.autograd.grad(actual, logits)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-6, atol=1e-7)


def test_grouped_weighted_accumulation_matches_mean_of_logical_replica_ratios():
    """D_group/K plus DDP averaging reproduces the published DDP objective."""
    torch.manual_seed(2026)
    vocab_size = 6
    world_size = 4
    accumulation_steps = 2
    groups = ((0, 2), (1, 3))
    group_size = 2
    logits = torch.randn(world_size, accumulation_steps, 4, 1, vocab_size, requires_grad=True)
    labels = torch.randint(0, vocab_size, logits.shape[:-1])
    include = torch.zeros_like(labels, dtype=torch.bool)
    include[0, 1, :1] = True  # The first B=1 microbatch is completely empty.
    include[1, 0, :3] = True
    include[1, 1, :4] = True
    include[2, 0, :2] = True
    include[2, 1, :3] = True
    include[3, 0, :4] = True
    include[3, 1, :4] = True
    labels = labels.masked_fill(~include, -100)
    rank_scales = torch.tensor([0.1, 10.0, 0.2, 20.0])[:, None, None, None]
    weights = (0.2 + torch.rand_like(labels, dtype=torch.float32)) * rank_scales

    logical_losses = []
    for group in groups:
        group_logits = torch.cat([logits[rank] for rank in group], dim=0)
        group_labels = torch.cat([labels[rank] for rank in group], dim=0)
        group_weights = torch.cat([weights[rank] for rank in group], dim=0)
        logical_losses.append(
            compute_loss(group_logits, group_labels, None, group_weights, vocab_size)
        )
    expected = torch.stack(logical_losses).mean()
    (expected_gradient,) = torch.autograd.grad(expected, logits, retain_graph=True)

    # The logical replicas intentionally have very unequal denominators, so a
    # single global ratio is observably a different objective.
    global_ratio = compute_loss(logits, labels, None, weights, vocab_size)
    assert abs(float((expected - global_ratio).detach())) > 1e-3

    microbatch_logits = [
        [
            logits[rank, step].detach().clone().unsqueeze(0).requires_grad_()
            for step in range(accumulation_steps)
        ]
        for rank in range(world_size)
    ]
    rank_objectives = []
    for group in groups:
        group_denominator = weights[list(group)].masked_fill(~include[list(group)], 0).sum()
        for rank in group:
            rank_loss = torch.zeros((), dtype=torch.float32)
            for step in range(accumulation_steps):
                rank_loss = rank_loss + compute_loss(
                    microbatch_logits[rank][step],
                    labels[rank, step].unsqueeze(0),
                    None,
                    weights[rank, step].unsqueeze(0),
                    vocab_size,
                    loss_denominator=group_denominator / group_size,
                )
            rank_objectives.append(rank_loss)
    actual = torch.stack(rank_objectives).mean()
    actual.backward()
    actual_gradient = torch.stack(
        [torch.cat([value.grad for value in rank]) for rank in microbatch_logits]
    )

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(actual_gradient, expected_gradient, rtol=1e-6, atol=1e-7)


def test_loss_denominator_override_is_identity_for_one_microbatch():
    torch.manual_seed(17)
    logits = torch.randn(1, 5, 2, 6)
    labels = torch.tensor([[[1, -100], [2, 3], [-100, -100], [4, 1], [0, -100]]])
    weights = 0.1 + torch.rand(labels.shape)
    denominator = weights.masked_fill(labels == -100, 0).sum()
    expected = compute_loss(logits, labels, None, weights, 6)
    actual = compute_loss(logits, labels, None, weights, 6, loss_denominator=denominator)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("empty_labels", [True, False])
@pytest.mark.parametrize("external_denominator", [False, True])
def test_empty_or_zero_weight_hard_batch_is_safe_zero(empty_labels, external_denominator):
    logits = torch.randn(1, 3, 2, 6, requires_grad=True)
    if empty_labels:
        labels = torch.full((1, 3, 2), -100)
        weights = torch.ones_like(labels, dtype=torch.float32)
    else:
        labels = torch.randint(0, 6, (1, 3, 2))
        weights = torch.zeros_like(labels, dtype=torch.float32)
    denominator = torch.tensor(7.0) if external_denominator else None

    loss = compute_loss(logits, labels, None, weights, 6, loss_denominator=denominator)
    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_all_empty_soft_targets_preserve_upstream_zero():
    logits = torch.randn(2, 3, 6)
    probabilities = torch.zeros_like(logits)
    weights = torch.ones(2, 3)

    assert compute_loss(logits, None, probabilities, weights, 6).item() == 0.0
