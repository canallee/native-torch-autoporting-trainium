"""Numerical gates for model graph optimizations."""

from contextlib import nullcontext

from pathlib import Path

import numpy as np
import pytest
import torch

from gpn_star_neuron.modeling import (
    FIRETimeBias,
    GPNStarConfig,
    GPNStarColCrossAttention,
    GPNStarEncoder,
    GPNStarForMaskedLM,
    GPNStarLayer,
    GPNStarModel,
    GPNStarPackedEmbedding,
    GPNStarPackedEncoderFIRE,
    GPNStarPackedFIRETimeBias,
    GPNStarPackedLayerBias,
    GPNStarPackedLayerNoDecay,
    GPNStarPackedLayerNorm,
    GPNStarRowSelfAttention,
    GPNStarSourceModule,
)


CLADE_DICT = {
    0: {0, 4},
    1: {1},
    2: {2, 5, 7},
    3: {3, 6},
}

VGP_CLADE_SIZE_HISTOGRAM = {
    1: 46,
    2: 8,
    3: 5,
    4: 6,
    6: 4,
    7: 1,
    8: 1,
    9: 1,
    10: 2,
    12: 1,
    13: 1,
    35: 1,
    67: 1,
    125: 1,
    156: 1,
}


def _write_phylogeny(path: Path) -> Path:
    """Write interleaved clades with singleton, repeated, and unique sizes."""
    path.mkdir()
    pairwise = np.ones((8, 8), dtype=np.float64)
    np.fill_diagonal(pairwise, 0.0)
    for species in CLADE_DICT.values():
        for first in species:
            for second in species:
                if first != second:
                    pairwise[first, second] = 0.1
    np.save(path / "pairwise.npy", pairwise)
    np.save(
        path / "in_clade.npy",
        np.asarray([0.02, 0.0, 0.06, 0.04, 0.03, 0.07, 0.05, 0.08]),
    )
    return path


def _config(
    phylogeny_path: Path,
    *,
    phylogeny_implementation: str,
    source_pooling_implementation: str,
    column_kv_implementation: str = "separate",
    row_qk_implementation: str = "separate",
    attention_pool_embedding_implementation: str = "separate",
    layer_norm_implementation: str = "separate",
    fire_parameter_implementation: str = "separate",
    layer_bias_implementation: str = "separate",
    layer_no_decay_implementation: str = "separate",
    encoder_bank_implementation: str = "separate",
    num_hidden_layers: int = 1,
) -> GPNStarConfig:
    return GPNStarConfig(
        vocab_size=6,
        phylo_dist_path=str(phylogeny_path),
        clade_thres=0.2,
        time_enc="fire_1",
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=4,
        max_position_embeddings=32,
        hidden_dropout_prob=0.0,
        attention_probs_dropout_prob=0.0,
        phylogeny_implementation=phylogeny_implementation,
        source_pooling_implementation=source_pooling_implementation,
        column_kv_implementation=column_kv_implementation,
        row_qk_implementation=row_qk_implementation,
        attention_pool_embedding_implementation=attention_pool_embedding_implementation,
        layer_norm_implementation=layer_norm_implementation,
        fire_parameter_implementation=fire_parameter_implementation,
        layer_bias_implementation=layer_bias_implementation,
        layer_no_decay_implementation=layer_no_decay_implementation,
        encoder_bank_implementation=encoder_bank_implementation,
        use_cache=False,
    )


def _assert_parameter_gradients_close(reference, candidate, *, atol, rtol):
    reference_parameters = dict(reference.named_parameters())
    candidate_parameters = dict(candidate.named_parameters())
    assert candidate_parameters.keys() == reference_parameters.keys()
    for name, reference_parameter in reference_parameters.items():
        candidate_parameter = candidate_parameters[name]
        if reference_parameter.grad is None:
            assert candidate_parameter.grad is None, name
        else:
            assert candidate_parameter.grad is not None, name
            torch.testing.assert_close(
                candidate_parameter.grad,
                reference_parameter.grad,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _expand_structural_projection_tensors(named_tensors):
    expanded = {}
    for name, tensor in named_tensors:
        marker_and_names = (
            ("query_key_value.", ("query.", "key.", "value.")),
            ("query_key.", ("query.", "key.")),
            ("key_value.", ("key.", "value.")),
        )
        for marker, projection_names in marker_and_names:
            if marker not in name:
                continue
            prefix, suffix = name.split(marker, maxsplit=1)
            chunks = (
                (None,) * len(projection_names)
                if tensor is None
                else tensor.chunk(len(projection_names), dim=0)
            )
            for projection_name, chunk in zip(projection_names, chunks, strict=True):
                expanded[f"{prefix}{projection_name}{suffix}"] = chunk
            break
        else:
            expanded[name] = tensor
    return expanded


def _assert_expanded_named_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    candidate_tensors = _expand_structural_projection_tensors(candidate)
    assert candidate_tensors.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = candidate_tensors[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_packed_pool_embedding_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    expanded = {}
    marker = "attention_value_features.weight"
    for name, tensor in candidate:
        if not name.endswith(marker):
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        attention_name = f"{prefix}attention_weights.weight"
        value_name = f"{prefix}value.weight"
        attention_width = reference_tensors[attention_name].shape[-1]
        if tensor is None:
            attention_tensor = value_tensor = None
        else:
            attention_tensor, value_tensor = tensor.split(
                (attention_width, tensor.shape[-1] - attention_width), dim=-1
            )
        expanded[attention_name] = attention_tensor
        expanded[value_name] = value_tensor
    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_packed_layer_norm_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    expanded = {}
    marker = ".weight_bias"
    for name, tensor in candidate:
        if not name.endswith(marker):
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        weight, bias = (None, None) if tensor is None else tensor.unbind(0)
        expanded[f"{prefix}.weight"] = weight
        expanded[f"{prefix}.bias"] = bias
    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_packed_fire_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    expanded = {}
    marker = "fire_parameters"
    for name, tensor in candidate:
        if not name.endswith(marker):
            assert name not in expanded
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        c_name = f"{prefix}c"
        input_name = f"{prefix}mlp.0.weight"
        output_name = f"{prefix}mlp.2.weight"
        hidden_size = reference_tensors[input_name].numel()
        assert reference_tensors[output_name].numel() == hidden_size
        if tensor is None:
            c = input_weight = output_weight = None
        else:
            assert tensor.numel() == 1 + 2 * hidden_size
            c, input_weight, output_weight = tensor.split((1, hidden_size, hidden_size))
            c = c.squeeze(0)
            input_weight = input_weight.reshape_as(reference_tensors[input_name])
            output_weight = output_weight.reshape_as(reference_tensors[output_name])
        for legacy_name, legacy_tensor in (
            (c_name, c),
            (input_name, input_weight),
            (output_name, output_weight),
        ):
            assert legacy_name not in expanded
            expanded[legacy_name] = legacy_tensor
    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_encoder_fire_tensors_close(reference, candidate):
    """Expand the encoder FIRE root back to v29's per-layer root names."""
    reference_tensors = dict(reference)
    expanded = {}
    marker = "fire_bank.bank"
    layer_suffix = "attention.col_attention.embed_positions.fire_parameters"
    for name, tensor in candidate:
        if not name.endswith(marker):
            assert name not in expanded
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        legacy_names = []
        layer_index = 0
        while (
            legacy_name := f"{prefix}layer.{layer_index}.{layer_suffix}"
        ) in reference_tensors:
            legacy_names.append(legacy_name)
            layer_index += 1
        assert legacy_names, name
        rows = (None,) * len(legacy_names) if tensor is None else tensor.unbind(0)
        assert len(rows) == len(legacy_names)
        for legacy_name, row in zip(legacy_names, rows, strict=True):
            assert legacy_name not in expanded
            expanded[legacy_name] = row

    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            assert candidate_tensor.shape == reference_tensor.shape
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=0,
                rtol=0,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_packed_layer_bias_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    expanded = {}
    marker = "layer_bias.bias"
    legacy_suffixes = (
        "attention.row_attention.self.query_key.bias",
        "attention.row_attention.self.value.bias",
        "attention.row_attention.out.dense.bias",
        "attention.col_attention.self.query.bias",
        "attention.col_attention.self.key_value.bias",
        "attention.col_attention.out.dense.bias",
        "intermediate.dense.bias",
        "output.dense.bias",
    )
    for name, tensor in candidate:
        if not name.endswith(marker):
            assert name not in expanded
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        legacy_names = tuple(f"{prefix}{suffix}" for suffix in legacy_suffixes)
        split_sizes = tuple(reference_tensors[legacy_name].numel() for legacy_name in legacy_names)
        if tensor is None:
            bias_views = (None,) * len(legacy_names)
        else:
            assert tensor.numel() == sum(split_sizes)
            bias_views = tensor.split(split_sizes)
        for legacy_name, bias_view in zip(legacy_names, bias_views, strict=True):
            assert legacy_name not in expanded
            expanded[legacy_name] = bias_view
    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _assert_packed_layer_no_decay_tensors_close(
    reference,
    candidate,
    *,
    atol=0.0,
    rtol=0.0,
):
    reference_tensors = dict(reference)
    expanded = {}
    marker = "layer_no_decay.bank"
    for name, tensor in candidate:
        if not name.endswith(marker):
            assert name not in expanded
            expanded[name] = tensor
            continue
        prefix = name[: -len(marker)]
        legacy_names = (
            f"{prefix}layer_bias.bias",
            f"{prefix}attention.row_attention.out.LayerNorm.weight_bias",
            f"{prefix}attention.col_attention.out.LayerNorm.weight_bias",
            f"{prefix}output.LayerNorm.weight_bias",
        )
        split_sizes = tuple(reference_tensors[legacy_name].numel() for legacy_name in legacy_names)
        if tensor is None:
            legacy_tensors = (None,) * len(legacy_names)
        else:
            assert tensor.numel() == sum(split_sizes)
            bias, row_norm, col_norm, output_norm = tensor.split(split_sizes)
            legacy_tensors = (
                bias,
                row_norm.reshape_as(reference_tensors[legacy_names[1]]),
                col_norm.reshape_as(reference_tensors[legacy_names[2]]),
                output_norm.reshape_as(reference_tensors[legacy_names[3]]),
            )
        for legacy_name, legacy_tensor in zip(
            legacy_names,
            legacy_tensors,
            strict=True,
        ):
            assert legacy_name not in expanded
            expanded[legacy_name] = legacy_tensor
    assert expanded.keys() == reference_tensors.keys()
    for name, reference_tensor in reference_tensors.items():
        candidate_tensor = expanded[name]
        if reference_tensor is None:
            assert candidate_tensor is None, name
        else:
            assert candidate_tensor is not None, name
            torch.testing.assert_close(
                candidate_tensor,
                reference_tensor,
                atol=atol,
                rtol=rtol,
                msg=lambda message: f"{name}: {message}",
            )


def _clades_from_size_histogram(size_histogram):
    clades = {}
    species_offset = 0
    for clade_size, count in size_histogram.items():
        for _ in range(count):
            clade_id = len(clades)
            clades[clade_id] = set(range(species_offset, species_offset + clade_size))
            species_offset += clade_size
    return clades


def _legacy_grouped_forward(module, source_ids, in_clade_phylo_dist):
    """Reference the pre-batched-projection grouped source path."""
    in_clade_time_bias = module.embed_positions(
        in_clade_phylo_dist[None, None, :] * module.time_scale
    )
    source_ids = source_ids.to(torch.int)
    flat_source_ids = source_ids.index_select(-1, module.pooled_species_indices)
    flat_attention_weights = module.attn_pool.attention_weights(flat_source_ids)
    flat_values = module.attn_pool.value(flat_source_ids)
    flat_time_bias = in_clade_time_bias.index_select(-1, module.pooled_species_indices)

    pooled_features = []
    for offset, num_clades, clade_size in module._pool_group_specs:
        end = offset + num_clades * clade_size
        weights = flat_attention_weights[:, :, offset:end, :].reshape(
            *flat_attention_weights.shape[:2],
            num_clades,
            clade_size,
            module.attn_pool.num_attention_heads,
        )
        values = flat_values[:, :, offset:end, :].reshape(
            *flat_values.shape[:2],
            num_clades,
            clade_size,
            module.attn_pool.all_head_size,
        )
        time_bias = (
            flat_time_bias[..., offset:end]
            .reshape(1, 1, 1, 1, num_clades, clade_size)
            .permute(0, 1, 4, 2, 3, 5)
        )
        pooled_features.append(module.attn_pool.grouped_features(weights, values, time_bias))

    pooled = module.attn_pool.ffn(torch.cat(pooled_features, dim=2))
    looped = torch.stack(
        [
            module.attn_pool(
                source_ids[..., list(species)],
                in_clade_time_bias[..., list(species)],
            )
            for species in module._loop_clade_species
        ],
        dim=2,
    )
    singletons = module.embed(source_ids.index_select(-1, module.singleton_species_indices))
    features = torch.cat((pooled, looped, singletons), dim=2)
    return features.index_select(2, module.clade_output_order)


def test_structural_layer_bias_preserves_constructor_rng_values_and_requires_fused_modes(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
    }
    reference_config = _config(
        phylogeny_path,
        layer_bias_implementation="separate",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        layer_bias_implementation="structural_fused",
        **shared,
    )

    torch.manual_seed(433)
    reference = GPNStarLayer(reference_config)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(433)
    candidate = GPNStarLayer(candidate_config)
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_layer_bias_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert isinstance(candidate.layer_bias, GPNStarPackedLayerBias)
    assert candidate.layer_bias.split_sizes == (16, 8, 16, 8, 16, 16, 32, 16)
    assert candidate.layer_bias.bias.numel() == 128
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 7
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    candidate.to(dtype=torch.float64)
    assert candidate.layer_bias.bias.dtype == torch.float64
    assert all(view.dtype == torch.float64 for view in candidate.layer_bias.views())

    for row_mode, column_mode in (
        ("separate", "structural_fused"),
        ("structural_fused", "separate"),
        ("structural_all", "structural_all"),
        ("structural_fused", "cross_layer_fused"),
    ):
        invalid_config = _config(
            phylogeny_path,
            phylogeny_implementation="cached",
            source_pooling_implementation="grouped",
            row_qk_implementation=row_mode,
            column_kv_implementation=column_mode,
            layer_bias_implementation="structural_fused",
        )
        with pytest.raises(ValueError, match="requires structural_fused"):
            GPNStarLayer(invalid_config)


def test_structural_layer_bias_preserves_full_lm_dropout_backward_adamw_and_state(
    tmp_path,
    monkeypatch,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "attention_pool_embedding_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "fire_parameter_implementation": "structural_fused",
        "num_hidden_layers": 2,
    }
    reference_config = _config(
        phylogeny_path,
        layer_bias_implementation="separate",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        layer_bias_implementation="structural_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.embedding_size = config.hidden_size
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2
        config.chunk_size_feed_forward = 2

    torch.manual_seed(439)
    reference = GPNStarForMaskedLM(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(439)
    candidate = GPNStarForMaskedLM(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_layer_bias_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    packed_banks = tuple(
        module for module in candidate.modules() if isinstance(module, GPNStarPackedLayerBias)
    )
    assert len(packed_banks) == candidate_config.num_hidden_layers
    view_call_counts = [0] * len(packed_banks)
    for bank_index, bank in enumerate(packed_banks):
        original_views = bank.views

        def counted_views(original_views=original_views, bank_index=bank_index):
            view_call_counts[bank_index] += 1
            return original_views()

        monkeypatch.setattr(bank, "views", counted_views)
    assert len(tuple(candidate.parameters())) == (
        len(tuple(reference.parameters())) - 7 * candidate_config.num_hidden_layers
    )
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(443)
    expected = reference(**inputs).logits
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(443)
    actual = candidate(**inputs).logits
    candidate_forward_rng = torch.random.get_rng_state()
    assert view_call_counts == [1] * candidate_config.num_hidden_layers
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_packed_layer_bias_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )
    for bank in packed_banks:
        assert bank.bias.grad is not None
        assert bank.bias.grad.numel() == sum(bank.split_sizes)
        assert torch.isfinite(bank.bias.grad).all()

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_layer_bias_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_layer_bias_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    restored = GPNStarForMaskedLM(candidate_config)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    assert sum(name.endswith(".layer_bias.bias") for name in candidate.state_dict()) == (
        candidate_config.num_hidden_layers
    )
    incompatible = GPNStarForMaskedLM(reference_config)
    with pytest.raises(RuntimeError, match="layer_bias"):
        incompatible.load_state_dict(candidate.state_dict(), strict=True)


def test_structural_layer_bias_production_inventory_is_5120_values_and_saves_56_tensors():
    shared = {
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "max_position_embeddings": 128,
        "row_qk_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
    }
    torch.manual_seed(449)
    reference = GPNStarLayer(
        GPNStarConfig(layer_bias_implementation="separate", **shared)
    )
    torch.manual_seed(449)
    candidate = GPNStarLayer(
        GPNStarConfig(layer_bias_implementation="structural_fused", **shared)
    )
    assert candidate.layer_bias.split_sizes == (512, 256, 512, 256, 512, 512, 2048, 512)
    assert candidate.layer_bias.bias.numel() == 5120
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 7
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )
    expected_saved_tensors = 7 * shared["num_hidden_layers"]
    assert expected_saved_tensors == 56
    assert 172 - expected_saved_tensors == 116


def test_structural_layer_no_decay_preserves_constructor_rng_values_and_validates_inputs(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
    }
    reference_config = _config(phylogeny_path, **shared)
    candidate_config = _config(
        phylogeny_path,
        layer_no_decay_implementation="structural_fused",
        **shared,
    )

    torch.manual_seed(457)
    reference = GPNStarLayer(reference_config)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(457)
    candidate = GPNStarLayer(candidate_config)
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_layer_no_decay_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert isinstance(candidate.layer_no_decay, GPNStarPackedLayerNoDecay)
    assert candidate.layer_no_decay.split_sizes == (
        16,
        8,
        16,
        8,
        16,
        16,
        32,
        16,
        16,
        16,
        16,
        16,
        16,
        16,
    )
    assert candidate.layer_no_decay.bank.numel() == 224
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 3
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    candidate.to(dtype=torch.float64)
    assert candidate.layer_no_decay.bank.dtype == torch.float64
    assert all(view.dtype == torch.float64 for view in candidate.layer_no_decay.views())

    for layer_bias_mode, layer_norm_mode in (
        ("separate", "structural_fused"),
        ("structural_fused", "separate"),
    ):
        invalid_config = _config(
            phylogeny_path,
            phylogeny_implementation="cached",
            source_pooling_implementation="grouped",
            column_kv_implementation="structural_fused",
            row_qk_implementation="structural_fused",
            layer_bias_implementation=layer_bias_mode,
            layer_norm_implementation=layer_norm_mode,
            layer_no_decay_implementation="structural_fused",
        )
        with pytest.raises(ValueError, match="requires structural_fused"):
            GPNStarLayer(invalid_config)


def test_structural_layer_no_decay_preserves_full_lm_adamw_and_state_roundtrip(
    tmp_path,
    monkeypatch,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "attention_pool_embedding_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "fire_parameter_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
        "num_hidden_layers": 2,
    }
    reference_config = _config(phylogeny_path, **shared)
    candidate_config = _config(
        phylogeny_path,
        layer_no_decay_implementation="structural_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.embedding_size = config.hidden_size
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2
        config.chunk_size_feed_forward = 2

    torch.manual_seed(461)
    reference = GPNStarForMaskedLM(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(461)
    candidate = GPNStarForMaskedLM(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_layer_no_decay_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    packed_banks = tuple(
        module
        for module in candidate.modules()
        if isinstance(module, GPNStarPackedLayerNoDecay)
    )
    assert len(packed_banks) == candidate_config.num_hidden_layers
    view_call_counts = [0] * len(packed_banks)
    for bank_index, bank in enumerate(packed_banks):
        original_views = bank.views

        def counted_views(original_views=original_views, bank_index=bank_index):
            view_call_counts[bank_index] += 1
            return original_views()

        monkeypatch.setattr(bank, "views", counted_views)
    assert len(tuple(candidate.parameters())) == (
        len(tuple(reference.parameters())) - 3 * candidate_config.num_hidden_layers
    )
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(463)
    expected = reference(**inputs).logits
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(463)
    actual = candidate(**inputs).logits
    candidate_forward_rng = torch.random.get_rng_state()
    assert view_call_counts == [1] * candidate_config.num_hidden_layers
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_packed_layer_no_decay_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )
    for bank in packed_banks:
        assert bank.bank.grad is not None
        assert bank.bank.grad.numel() == 224
        assert torch.isfinite(bank.bank.grad).all()

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_layer_no_decay_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_layer_no_decay_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    candidate_state = candidate.state_dict()
    restored = GPNStarForMaskedLM(candidate_config)
    restored.load_state_dict(candidate_state, strict=True)
    restored_state = restored.state_dict()
    assert candidate_state.keys() == restored_state.keys()
    for name, tensor in candidate_state.items():
        torch.testing.assert_close(restored_state[name], tensor, rtol=0, atol=0)
    assert sum(name.endswith(".layer_no_decay.bank") for name in candidate_state) == (
        candidate_config.num_hidden_layers
    )
    incompatible = GPNStarForMaskedLM(reference_config)
    with pytest.raises(RuntimeError, match="layer_no_decay"):
        incompatible.load_state_dict(candidate_state, strict=True)


def test_structural_layer_no_decay_production_inventory_is_8192_values_and_92_tensors():
    shared = {
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "max_position_embeddings": 128,
        "row_qk_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
    }
    torch.manual_seed(467)
    reference = GPNStarLayer(GPNStarConfig(**shared))
    torch.manual_seed(467)
    candidate = GPNStarLayer(
        GPNStarConfig(layer_no_decay_implementation="structural_fused", **shared)
    )
    assert candidate.layer_no_decay.split_sizes == (
        512,
        256,
        512,
        256,
        512,
        512,
        2048,
        512,
        512,
        512,
        512,
        512,
        512,
        512,
    )
    assert candidate.layer_no_decay.bank.numel() == 8192
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 3
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )
    expected_saved_tensors = 3 * shared["num_hidden_layers"]
    assert expected_saved_tensors == 24
    assert 116 - expected_saved_tensors == 92


def test_packed_fire_preserves_rng_forward_gradients_adamw_and_linear_shapes(monkeypatch):
    torch.manual_seed(419)
    reference = FIRETimeBias(max_dist=2.0, fire_hidden_size=4)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(419)
    candidate = GPNStarPackedFIRETimeBias(max_dist=2.0, fire_hidden_size=4)
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert tuple(dict(candidate.named_parameters())) == ("fire_parameters",)
    assert tuple(candidate.state_dict()) == ("fire_parameters",)
    assert len(tuple(reference.parameters())) == 3
    assert len(tuple(candidate.parameters())) == 1
    assert sum(parameter.numel() for parameter in reference.parameters()) == 9
    assert sum(parameter.numel() for parameter in candidate.parameters()) == 9

    reference_input = torch.linspace(0.0, 1.5, 2 * 3 * 5).reshape(2, 3, 5)
    reference_input.requires_grad_()
    candidate_input = reference_input.detach().clone().requires_grad_()
    expected = reference(reference_input)

    linear_weight_shapes = []
    original_linear = torch.nn.functional.linear

    def record_linear(inputs, weight, bias=None):
        linear_weight_shapes.append(tuple(weight.shape))
        return original_linear(inputs, weight, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", record_linear)
    actual = candidate(candidate_input)
    assert linear_weight_shapes == [(4, 1), (1, 4)]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    output_gradient = torch.linspace(-0.8, 0.7, expected.numel()).reshape_as(expected)
    expected.backward(output_gradient)
    actual.backward(output_gradient)
    torch.testing.assert_close(candidate_input.grad, reference_input.grad, rtol=0, atol=0)
    _assert_packed_fire_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
    )

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_fire_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
        )
    candidate_step = candidate_optimizer.state[candidate.fire_parameters]["step"]
    assert all(
        reference_optimizer.state[parameter]["step"] == candidate_step
        for parameter in reference.parameters()
    )

    restored = GPNStarPackedFIRETimeBias(max_dist=2.0, fire_hidden_size=4)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    with pytest.raises(RuntimeError, match="fire_parameters"):
        restored.load_state_dict(reference.state_dict(), strict=True)


def test_structural_fire_preserves_full_lm_init_dropout_backward_and_adamw(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "num_hidden_layers": 2,
    }
    reference_config = _config(
        phylogeny_path,
        fire_parameter_implementation="separate",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        fire_parameter_implementation="structural_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.embedding_size = config.hidden_size
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2

    torch.manual_seed(421)
    reference = GPNStarForMaskedLM(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(421)
    candidate = GPNStarForMaskedLM(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    expected_packed_fire = candidate_config.num_hidden_layers + 1
    packed_fire = tuple(
        module for module in candidate.modules() if isinstance(module, GPNStarPackedFIRETimeBias)
    )
    assert len(packed_fire) == expected_packed_fire
    assert len(tuple(candidate.parameters())) == (
        len(tuple(reference.parameters())) - 2 * expected_packed_fire
    )
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(431)
    expected = reference(**inputs).logits
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(431)
    actual = candidate(**inputs).logits
    candidate_forward_rng = torch.random.get_rng_state()
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_packed_fire_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_fire_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    restored = GPNStarForMaskedLM(candidate_config)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    assert sum(name.endswith(".fire_parameters") for name in candidate.state_dict()) == (
        expected_packed_fire
    )
    incompatible = GPNStarForMaskedLM(reference_config)
    with pytest.raises(RuntimeError, match="fire_parameters"):
        incompatible.load_state_dict(candidate.state_dict(), strict=True)


def test_structural_fire_production_inventory_is_local_and_value_preserving(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "layer_norm_implementation": "structural_fused",
        "num_hidden_layers": 8,
    }
    reference = GPNStarModel(
        _config(phylogeny_path, fire_parameter_implementation="separate", **shared)
    )
    candidate = GPNStarModel(
        _config(phylogeny_path, fire_parameter_implementation="structural_fused", **shared)
    )
    reference_fire = tuple(
        module for module in reference.modules() if isinstance(module, FIRETimeBias)
    )
    candidate_fire = tuple(
        module for module in candidate.modules() if isinstance(module, GPNStarPackedFIRETimeBias)
    )
    assert len(reference_fire) == len(candidate_fire) == 9
    assert sum(len(tuple(module.parameters())) for module in reference_fire) == 27
    assert sum(len(tuple(module.parameters())) for module in candidate_fire) == 9
    assert sum(parameter.numel() for module in reference_fire for parameter in module.parameters()) == 585
    assert sum(parameter.numel() for module in candidate_fire for parameter in module.parameters()) == 585
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 18


def test_encoder_fire_bank_preserves_exact_full_lm_training_and_state(
    tmp_path,
    monkeypatch,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "attention_pool_embedding_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "fire_parameter_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
        "layer_no_decay_implementation": "structural_fused",
        "num_hidden_layers": 2,
    }
    reference_config = _config(phylogeny_path, **shared)
    candidate_config = _config(
        phylogeny_path,
        encoder_bank_implementation="fire_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.embedding_size = config.hidden_size
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2
        config.chunk_size_feed_forward = 2

    torch.manual_seed(469)
    reference = GPNStarForMaskedLM(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(469)
    candidate = GPNStarForMaskedLM(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_encoder_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    encoder = candidate.model.encoder
    assert isinstance(encoder.fire_bank, GPNStarPackedEncoderFIRE)
    assert encoder.fire_bank.bank.shape == (2, 65)
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 1
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )
    assert all(layer.layer_no_decay is not None for layer in encoder.layer)
    assert all(
        layer.attention.col_attention.embed_positions.fire_parameters is None
        and (
            layer.attention.col_attention.embed_positions._external_initialization_target
            is None
        )
        for layer in encoder.layer
    )

    view_calls = 0
    original_layer_views = encoder.fire_bank.layer_views

    def counted_layer_views():
        nonlocal view_calls
        view_calls += 1
        return original_layer_views()

    monkeypatch.setattr(encoder.fire_bank, "layer_views", counted_layer_views)
    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(471)
    expected = reference(**inputs).logits
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(471)
    actual = candidate(**inputs).logits
    candidate_forward_rng = torch.random.get_rng_state()
    assert view_calls == 1
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_encoder_fire_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
    )
    assert encoder.fire_bank.bank.grad is not None
    assert torch.isfinite(encoder.fire_bank.bank.grad).all()

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_encoder_fire_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_encoder_fire_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
        )

    candidate_state = candidate.state_dict()
    restored = GPNStarForMaskedLM(candidate_config)
    restored.load_state_dict(candidate_state, strict=True)
    assert candidate_state.keys() == restored.state_dict().keys()
    for name, tensor in candidate_state.items():
        torch.testing.assert_close(restored.state_dict()[name], tensor, atol=0, rtol=0)
    assert sum(name.endswith("encoder.fire_bank.bank") for name in candidate_state) == 1
    assert not any("layer_no_decay_bank" in name for name in candidate_state)
    incompatible = GPNStarForMaskedLM(reference_config)
    with pytest.raises(RuntimeError, match="fire_bank"):
        incompatible.load_state_dict(candidate_state, strict=True)

    invalid_config = _config(
        phylogeny_path,
        phylogeny_implementation="cached",
        source_pooling_implementation="grouped",
        fire_parameter_implementation="separate",
        encoder_bank_implementation="fire_fused",
        num_hidden_layers=2,
    )
    with pytest.raises(ValueError, match="requires structural_fused FIRE"):
        GPNStarEncoder(invalid_config)


def test_encoder_fire_bank_production_inventory_is_92_to_85_roots(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "vocab_size": 6,
        "phylo_dist_path": str(phylogeny_path),
        "clade_thres": 0.2,
        "time_enc": "fire_1",
        "hidden_size": 512,
        "intermediate_size": 2048,
        "num_hidden_layers": 8,
        "num_attention_heads": 8,
        "max_position_embeddings": 32,
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "attention_pool_embedding_implementation": "structural_fused",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "fire_parameter_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
        "layer_no_decay_implementation": "structural_fused",
    }
    reference = GPNStarForMaskedLM(GPNStarConfig(**shared))
    candidate = GPNStarForMaskedLM(
        GPNStarConfig(encoder_bank_implementation="fire_fused", **shared)
    )
    reference.cls.predictions.decoder.bias = reference.cls.predictions.bias
    candidate.cls.predictions.decoder.bias = candidate.cls.predictions.bias

    assert candidate.model.encoder.fire_bank.bank.shape == (8, 65)
    assert len(tuple(reference.parameters())) == 92
    assert len(tuple(candidate.parameters())) == 85
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )


def test_packed_layer_norm_preserves_rng_forward_gradients_and_adamw():
    torch.manual_seed(397)
    reference = torch.nn.LayerNorm((2, 4), eps=1e-12)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(397)
    candidate = GPNStarPackedLayerNorm((2, 4), eps=1e-12)
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    torch.testing.assert_close(candidate.weight, reference.weight, rtol=0, atol=0)
    torch.testing.assert_close(candidate.bias, reference.bias, rtol=0, atol=0)
    assert tuple(dict(candidate.named_parameters())) == ("weight_bias",)
    assert tuple(candidate.state_dict()) == ("weight_bias",)

    reference_input = torch.linspace(-1.2, 1.4, 3 * 2 * 4).reshape(3, 2, 4)
    reference_input.requires_grad_()
    candidate_input = reference_input.detach().clone().requires_grad_()
    expected = reference(reference_input)
    actual = candidate(candidate_input)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    output_gradient = torch.linspace(-0.7, 0.9, expected.numel()).reshape_as(expected)
    expected.backward(output_gradient)
    actual.backward(output_gradient)
    torch.testing.assert_close(candidate_input.grad, reference_input.grad, rtol=0, atol=0)
    torch.testing.assert_close(candidate.weight_bias.grad[0], reference.weight.grad, rtol=0, atol=0)
    torch.testing.assert_close(candidate.weight_bias.grad[1], reference.bias.grad, rtol=0, atol=0)

    reference_optimizer = torch.optim.AdamW(
        (reference.weight, reference.bias),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        (candidate.weight_bias,),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    torch.testing.assert_close(candidate.weight, reference.weight, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(candidate.bias, reference.bias, rtol=2e-6, atol=2e-6)

    candidate_state = candidate_optimizer.state[candidate.weight_bias]
    for index, reference_parameter in enumerate((reference.weight, reference.bias)):
        reference_state = reference_optimizer.state[reference_parameter]
        for state_name in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                candidate_state[state_name][index],
                reference_state[state_name],
                rtol=0,
                atol=0,
            )
        assert candidate_state["step"] == reference_state["step"]


def test_structural_layer_norm_preserves_full_lm_init_dropout_backward_and_adamw(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
        "num_hidden_layers": 2,
    }
    reference_config = _config(
        phylogeny_path,
        layer_norm_implementation="separate",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        layer_norm_implementation="structural_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.embedding_size = config.hidden_size
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2

    torch.manual_seed(401)
    reference = GPNStarForMaskedLM(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(401)
    candidate = GPNStarForMaskedLM(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_layer_norm_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    expected_packed_norms = 3 * candidate_config.num_hidden_layers + 1
    packed_norms = tuple(
        module for module in candidate.modules() if isinstance(module, GPNStarPackedLayerNorm)
    )
    assert len(packed_norms) == expected_packed_norms
    assert len(tuple(candidate.parameters())) == (
        len(tuple(reference.parameters())) - expected_packed_norms
    )
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(409)
    expected = reference(**inputs).logits
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(409)
    actual = candidate(**inputs).logits
    candidate_forward_rng = torch.random.get_rng_state()
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_packed_layer_norm_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.0,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_layer_norm_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_layer_norm_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    restored = GPNStarForMaskedLM(candidate_config)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    assert sum(name.endswith(".weight_bias") for name in candidate.state_dict()) == (
        expected_packed_norms
    )


def test_packed_embedding_preserves_rng_features_gradients_and_adamw():
    torch.manual_seed(373)
    reference_attention = torch.nn.Embedding(6, 2)
    reference_value = torch.nn.Embedding(6, 8)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(373)
    candidate = GPNStarPackedEmbedding(6, (2, 8))
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    torch.testing.assert_close(candidate.weight[:, :2], reference_attention.weight, rtol=0, atol=0)
    torch.testing.assert_close(candidate.weight[:, 2:], reference_value.weight, rtol=0, atol=0)

    input_ids = torch.tensor([[0, 3, 5], [2, 3, 1]])
    expected = (reference_attention(input_ids), reference_value(input_ids))
    actual = candidate(input_ids)
    for actual_feature, expected_feature in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_feature, expected_feature, rtol=0, atol=0)

    attention_gradient = torch.linspace(-0.5, 0.8, expected[0].numel()).reshape_as(expected[0])
    value_gradient = torch.linspace(0.7, -0.4, expected[1].numel()).reshape_as(expected[1])
    (expected[0] * attention_gradient).sum().add((expected[1] * value_gradient).sum()).backward()
    (actual[0] * attention_gradient).sum().add((actual[1] * value_gradient).sum()).backward()
    torch.testing.assert_close(
        candidate.weight.grad[:, :2], reference_attention.weight.grad, rtol=0, atol=0
    )
    torch.testing.assert_close(
        candidate.weight.grad[:, 2:], reference_value.weight.grad, rtol=0, atol=0
    )

    reference_optimizer = torch.optim.AdamW(
        (reference_attention.weight, reference_value.weight),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        (candidate.weight,),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    torch.testing.assert_close(
        candidate.weight[:, :2], reference_attention.weight, rtol=2e-6, atol=2e-6
    )
    torch.testing.assert_close(
        candidate.weight[:, 2:], reference_value.weight, rtol=2e-6, atol=2e-6
    )
    candidate_state = candidate_optimizer.state[candidate.weight]
    for state_name in ("exp_avg", "exp_avg_sq"):
        torch.testing.assert_close(
            candidate_state[state_name][:, :2],
            reference_optimizer.state[reference_attention.weight][state_name],
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            candidate_state[state_name][:, 2:],
            reference_optimizer.state[reference_value.weight][state_name],
            rtol=0,
            atol=0,
        )
    assert candidate_state["step"] == reference_optimizer.state[reference_attention.weight]["step"]
    assert candidate_state["step"] == reference_optimizer.state[reference_value.weight]["step"]


def test_structural_pool_embedding_preserves_full_model_post_init_dropout_and_adamw(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "column_kv_implementation": "structural_fused",
        "row_qk_implementation": "structural_fused",
    }
    reference_config = _config(
        phylogeny_path,
        attention_pool_embedding_implementation="separate",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        attention_pool_embedding_implementation="structural_fused",
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.attention_probs_dropout_prob = 0.2

    torch.manual_seed(379)
    reference = GPNStarModel(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(379)
    candidate = GPNStarModel(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_pool_embedding_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 1
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(383)
    expected = reference(**inputs).last_hidden_state
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(383)
    actual = candidate(**inputs).last_hidden_state
    candidate_forward_rng = torch.random.get_rng_state()
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_packed_pool_embedding_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_packed_pool_embedding_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_packed_pool_embedding_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    restored = GPNStarModel(candidate_config)
    restored.load_state_dict(candidate.state_dict(), strict=True)
    assert "source_embedding.attn_pool.attention_value_features.weight" in candidate.state_dict()


def test_vgp_structural_pool_embedding_halves_feature_lookup_calls(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped",
        attention_pool_embedding_implementation="separate",
    )
    candidate_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped",
        attention_pool_embedding_implementation="structural_fused",
    )
    for config in (reference_config, candidate_config):
        config.max_evol_dist = 1.0
    clade_dict = _clades_from_size_histogram(VGP_CLADE_SIZE_HISTOGRAM)

    torch.manual_seed(389)
    reference = GPNStarSourceModule(reference_config).eval()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(389)
    candidate = GPNStarSourceModule(candidate_config).eval()
    candidate_rng_state = torch.random.get_rng_state()
    reference.configure_clades(clade_dict)
    candidate.configure_clades(clade_dict)
    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_packed_pool_embedding_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )

    lookup_calls = {"attention": 0, "value": 0, "packed": 0}

    def count(name):
        def hook(_module, _inputs, _output):
            lookup_calls[name] += 1

        return hook

    handles = (
        reference.attn_pool.attention_weights.register_forward_hook(count("attention")),
        reference.attn_pool.value.register_forward_hook(count("value")),
        candidate.attn_pool.attention_value_features.register_forward_hook(count("packed")),
    )
    source_ids = (torch.arange(577).reshape(1, 1, 577) % 6).to(torch.uint8)
    distances = torch.linspace(0.001, 0.577, 577)
    try:
        expected = reference(source_ids, clade_dict, distances)
        actual = candidate(source_ids, clade_dict, distances)
    finally:
        for handle in handles:
            handle.remove()

    assert lookup_calls == {"attention": 10, "value": 10, "packed": 10}
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_grouped_source_pooling_matches_loop_outputs_inputs_and_parameter_gradients(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    loop_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
    )
    grouped_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped",
    )
    loop_config.max_evol_dist = 1.0
    grouped_config.max_evol_dist = 1.0

    torch.manual_seed(19)
    reference = GPNStarSourceModule(loop_config).eval()
    candidate = GPNStarSourceModule(grouped_config).eval()
    candidate.configure_clades(CLADE_DICT)
    candidate.load_state_dict(reference.state_dict(), strict=True)

    source_ids = (torch.arange(2 * 5 * 8).reshape(2, 5, 8) % 6).to(torch.uint8)
    reference_distances = torch.linspace(0.01, 0.08, 8, requires_grad=True)
    candidate_distances = reference_distances.detach().clone().requires_grad_()

    expected = reference(source_ids, CLADE_DICT, reference_distances)
    actual = candidate(source_ids, CLADE_DICT, candidate_distances)
    output_gradient = torch.linspace(-0.7, 0.9, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()

    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    torch.testing.assert_close(
        candidate_distances.grad,
        reference_distances.grad,
        atol=2e-5,
        rtol=2e-5,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=3e-5, rtol=3e-5)


def test_vgp_grouped_projection_preserves_dropout_rng_outputs_and_gradients(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped",
    )
    config.max_evol_dist = 1.0
    config.attention_probs_dropout_prob = 0.25
    clade_dict = _clades_from_size_histogram(VGP_CLADE_SIZE_HISTOGRAM)

    torch.manual_seed(41)
    reference = GPNStarSourceModule(config).train()
    candidate = GPNStarSourceModule(config).train()
    reference.configure_clades(clade_dict)
    candidate.configure_clades(clade_dict)
    candidate.load_state_dict(reference.state_dict(), strict=True)

    assert sum(map(len, clade_dict.values())) == 577
    assert len(clade_dict) == 80
    assert candidate._pool_group_specs == (
        (0, 8, 2),
        (16, 5, 3),
        (31, 6, 4),
        (55, 4, 6),
        (79, 2, 10),
    )
    assert tuple(map(len, candidate._loop_clade_species)) == (
        7,
        8,
        9,
        12,
        13,
        35,
        67,
        125,
        156,
    )
    assert candidate.pooled_species_indices.numel() == 99
    assert candidate.singleton_species_indices.numel() == 46
    assert candidate.clade_output_order.numel() == 80

    source_ids = (torch.arange(2 * 577).reshape(1, 2, 577) % 6).to(torch.uint8)
    reference_distances = torch.linspace(0.001, 0.577, 577, requires_grad=True)
    candidate_distances = reference_distances.detach().clone().requires_grad_()
    reference_dropout = []
    candidate_dropout = []
    candidate_projection_shapes = []

    def record_reference_dropout(_module, _inputs, output):
        reference_dropout.append(output.detach().clone())

    def record_candidate_dropout(_module, _inputs, output):
        candidate_dropout.append(output.detach().clone())

    def record_candidate_projection(_module, inputs):
        candidate_projection_shapes.append(tuple(inputs[0].shape))

    handles = (
        reference.attn_pool.dropout.register_forward_hook(record_reference_dropout),
        candidate.attn_pool.dropout.register_forward_hook(record_candidate_dropout),
        candidate.attn_pool.ffn.register_forward_pre_hook(record_candidate_projection),
    )
    try:
        torch.manual_seed(103)
        expected = _legacy_grouped_forward(reference, source_ids, reference_distances)
        reference_rng_state = torch.random.get_rng_state()
        torch.manual_seed(103)
        actual = candidate(source_ids, clade_dict, candidate_distances)
        candidate_rng_state = torch.random.get_rng_state()
    finally:
        for handle in handles:
            handle.remove()

    expected_dropout_shapes = [
        (1, 2, 8, 2, 1, 2),
        (1, 2, 5, 2, 1, 3),
        (1, 2, 6, 2, 1, 4),
        (1, 2, 4, 2, 1, 6),
        (1, 2, 2, 2, 1, 10),
        *((1, 2, 2, 1, size) for size in (7, 8, 9, 12, 13, 35, 67, 125, 156)),
    ]
    assert [tuple(tensor.shape) for tensor in reference_dropout] == (expected_dropout_shapes)
    assert [tuple(tensor.shape) for tensor in candidate_dropout] == (expected_dropout_shapes)
    assert candidate_projection_shapes == [(1, 2, 34, 8)]
    assert torch.equal(candidate_rng_state, reference_rng_state)
    for expected_dropout, actual_dropout in zip(reference_dropout, candidate_dropout, strict=True):
        torch.testing.assert_close(actual_dropout, expected_dropout, atol=0.0, rtol=0.0)

    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)
    output_gradient = torch.linspace(-0.8, 0.6, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    torch.testing.assert_close(
        candidate_distances.grad,
        reference_distances.grad,
        atol=2e-5,
        rtol=2e-5,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=3e-5, rtol=3e-5)


def test_vgp_grouped_chunked_bounds_lookups_and_preserves_math_rng_and_state(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped",
    )
    candidate_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="grouped_chunked",
    )
    for config in (reference_config, candidate_config):
        config.max_evol_dist = 1.0
        config.attention_probs_dropout_prob = 0.25
    clade_dict = _clades_from_size_histogram(VGP_CLADE_SIZE_HISTOGRAM)

    torch.manual_seed(307)
    reference = GPNStarSourceModule(reference_config).train()
    reference_initial_rng = torch.random.get_rng_state()
    torch.manual_seed(307)
    candidate = GPNStarSourceModule(candidate_config).train()
    candidate_initial_rng = torch.random.get_rng_state()
    reference.configure_clades(clade_dict)
    candidate.configure_clades(clade_dict)
    candidate.load_state_dict(reference.state_dict(), strict=True)

    assert torch.equal(candidate_initial_rng, reference_initial_rng)
    assert tuple(reference.state_dict()) == tuple(candidate.state_dict())
    assert tuple(dict(reference.named_parameters())) == tuple(dict(candidate.named_parameters()))
    assert candidate._chunked_loop_bin_specs == (
        (
            "chunked_loop_species_indices_0",
            0,
            (7, 8, 9, 12, 13, 35, 67),
        ),
        ("chunked_loop_species_indices_1", 7, (125,)),
        ("chunked_loop_species_indices_2", 8, (156,)),
    )
    chunked_widths = [
        int(getattr(candidate, buffer_name).numel())
        for buffer_name, _, _ in candidate._chunked_loop_bin_specs
    ]
    assert chunked_widths == [151, 125, 156]
    assert max(chunked_widths) == candidate.chunked_lookup_species
    assert sum(chunked_widths) + candidate.pooled_species_indices.numel() == 531
    assert all(
        name not in candidate.state_dict() for name, _, _ in candidate._chunked_loop_bin_specs
    )

    source_ids = (torch.arange(2 * 577).reshape(1, 2, 577) % 6).to(torch.uint8)
    reference_distances = torch.linspace(0.001, 0.577, 577, requires_grad=True)
    candidate_distances = reference_distances.detach().clone().requires_grad_()
    reference_dropout = []
    candidate_dropout = []
    lookup_widths = []

    def record_reference_dropout(_module, _inputs, output):
        reference_dropout.append(output.detach().clone())

    def record_candidate_dropout(_module, _inputs, output):
        candidate_dropout.append(output.detach().clone())

    original_lookup = candidate.attn_pool.bounded_embedding_features

    def record_lookup(input_ids):
        lookup_widths.append(int(input_ids.shape[-1]))
        return original_lookup(input_ids)

    candidate.attn_pool.bounded_embedding_features = record_lookup
    handles = (
        reference.attn_pool.dropout.register_forward_hook(record_reference_dropout),
        candidate.attn_pool.dropout.register_forward_hook(record_candidate_dropout),
    )
    try:
        torch.manual_seed(311)
        expected = reference(source_ids, clade_dict, reference_distances)
        reference_rng_state = torch.random.get_rng_state()
        torch.manual_seed(311)
        actual = candidate(source_ids, clade_dict, candidate_distances)
        candidate_rng_state = torch.random.get_rng_state()
    finally:
        for handle in handles:
            handle.remove()

    assert lookup_widths == [99, 151, 125, 156]
    assert torch.equal(candidate_rng_state, reference_rng_state)
    assert [tuple(tensor.shape) for tensor in candidate_dropout] == [
        tuple(tensor.shape) for tensor in reference_dropout
    ]
    for expected_dropout, actual_dropout in zip(reference_dropout, candidate_dropout, strict=True):
        torch.testing.assert_close(actual_dropout, expected_dropout, atol=0.0, rtol=0.0)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)

    output_gradient = torch.linspace(-0.8, 0.6, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    torch.testing.assert_close(
        candidate_distances.grad,
        reference_distances.grad,
        atol=2e-5,
        rtol=2e-5,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=3e-5, rtol=3e-5)


def _row_attention_pair(phylogeny_path, *, dropout_probability=0.0):
    separate_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        row_qk_implementation="separate",
    )
    fused_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        row_qk_implementation="fused",
    )
    separate_config.attention_probs_dropout_prob = dropout_probability
    fused_config.attention_probs_dropout_prob = dropout_probability

    torch.manual_seed(197)
    reference = GPNStarRowSelfAttention(separate_config)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(197)
    candidate = GPNStarRowSelfAttention(fused_config)
    candidate_rng_state = torch.random.get_rng_state()
    assert torch.equal(candidate_rng_state, reference_rng_state)
    assert tuple(candidate.state_dict()) == tuple(reference.state_dict())
    for name, reference_tensor in reference.state_dict().items():
        torch.testing.assert_close(
            candidate.state_dict()[name], reference_tensor, atol=0.0, rtol=0.0
        )
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_fused_row_qk_preserves_parameter_order_state_dict_and_initialization(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _row_attention_pair(phylogeny_path)

    def parameter_specs(module):
        return tuple(
            (name, tuple(parameter.shape), parameter.dtype, parameter.requires_grad)
            for name, parameter in module.named_parameters()
        )

    assert parameter_specs(candidate) == parameter_specs(reference)
    assert tuple(name for name, _ in candidate.named_parameters()) == (
        "query.weight",
        "query.bias",
        "key.weight",
        "key.bias",
        "value.weight",
        "value.bias",
    )
    parameter_ids = tuple(id(parameter) for parameter in candidate.parameters())
    candidate.load_state_dict(reference.state_dict(), strict=True)
    assert tuple(id(parameter) for parameter in candidate.parameters()) == parameter_ids


@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_fused_row_qk_matches_projections_inputs_and_parameter_gradients(
    tmp_path,
    precision,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _row_attention_pair(phylogeny_path)
    reference.eval()
    candidate.eval()

    torch.manual_seed(199)
    reference_input = torch.randn(2, 1, 5, 16, requires_grad=True)
    candidate_input = reference_input.detach().clone().requires_grad_()

    def project(module, hidden_states):
        context = (
            nullcontext() if precision == "fp32" else torch.autocast("cpu", dtype=torch.bfloat16)
        )
        with context:
            return module._project_query_key(hidden_states)

    expected_query, expected_key = project(reference, reference_input)
    actual_query, actual_key = project(candidate, candidate_input)
    query_gradient = torch.linspace(
        -0.7, 0.8, expected_query.numel(), dtype=expected_query.dtype
    ).reshape_as(expected_query)
    key_gradient = torch.linspace(
        0.6, -0.9, expected_key.numel(), dtype=expected_key.dtype
    ).reshape_as(expected_key)
    (expected_query * query_gradient).sum().add((expected_key * key_gradient).sum()).backward()
    (actual_query * query_gradient).sum().add((actual_key * key_gradient).sum()).backward()

    tolerance = 2e-6 if precision == "fp32" else 2e-3
    torch.testing.assert_close(actual_query, expected_query, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_key, expected_key, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(
        candidate_input.grad,
        reference_input.grad,
        atol=tolerance if precision == "fp32" else 1e-2,
        rtol=tolerance if precision == "fp32" else 5e-2,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=tolerance, rtol=tolerance)
    assert reference.value.weight.grad is None
    assert candidate.value.weight.grad is None


def test_fused_row_qk_preserves_dropout_rng_forward_and_gradients(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _row_attention_pair(phylogeny_path, dropout_probability=0.2)
    reference.train()
    candidate.train()
    torch.manual_seed(211)
    reference_input = torch.randn(2, 3, 5, 16, requires_grad=True)
    candidate_input = reference_input.detach().clone().requires_grad_()

    torch.manual_seed(223)
    expected = reference(reference_input)[0]
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(223)
    actual = candidate(candidate_input)[0]
    candidate_rng_state = torch.random.get_rng_state()
    assert torch.equal(candidate_rng_state, reference_rng_state)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)

    output_gradient = torch.linspace(-0.8, 0.7, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    torch.testing.assert_close(candidate_input.grad, reference_input.grad, atol=3e-5, rtol=3e-5)
    _assert_parameter_gradients_close(reference, candidate, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("projection", ("row_qk", "column_kv"))
def test_structural_fusion_preserves_constructor_rng_parameters_and_projection_gradients(
    tmp_path,
    projection,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    config_kwargs = {
        "phylogeny_implementation": "dynamic",
        "source_pooling_implementation": "loop",
    }
    reference_config = _config(phylogeny_path, **config_kwargs)
    candidate_config = _config(
        phylogeny_path,
        **config_kwargs,
        **{f"{projection}_implementation": "structural_fused"},
    )
    module_type = GPNStarRowSelfAttention if projection == "row_qk" else GPNStarColCrossAttention

    torch.manual_seed(331)
    reference = module_type(reference_config).eval()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(331)
    candidate = module_type(candidate_config).eval()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_expanded_named_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert len(tuple(candidate.parameters())) == len(tuple(reference.parameters())) - 2

    torch.manual_seed(337)
    reference_input = torch.randn(2, 3, 5, 16, requires_grad=True)
    candidate_input = reference_input.detach().clone().requires_grad_()
    if projection == "row_qk":
        expected = reference._project_query_key(reference_input)
        actual = candidate._project_query_key(candidate_input)
    else:
        expected = reference._project_key_value(reference_input)
        actual = candidate._project_key_value(candidate_input)
    gradients = (
        torch.linspace(-0.7, 0.8, expected[0].numel()).reshape_as(expected[0]),
        torch.linspace(0.6, -0.9, expected[1].numel()).reshape_as(expected[1]),
    )
    reference_objective = sum(
        (output * gradient).sum() for output, gradient in zip(expected, gradients, strict=True)
    )
    candidate_objective = sum(
        (output * gradient).sum() for output, gradient in zip(actual, gradients, strict=True)
    )
    reference_objective.backward()
    candidate_objective.backward()

    for actual_tensor, expected_tensor in zip(actual, expected, strict=True):
        torch.testing.assert_close(actual_tensor, expected_tensor, atol=0.0, rtol=0.0)
    torch.testing.assert_close(candidate_input.grad, reference_input.grad, atol=3e-6, rtol=3e-6)
    _assert_expanded_named_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=3e-6,
        rtol=3e-6,
    )


def _column_attention_pair(phylogeny_path, *, dropout_probability=0.0):
    separate_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        column_kv_implementation="separate",
    )
    fused_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        column_kv_implementation="fused",
    )
    separate_config.attention_probs_dropout_prob = dropout_probability
    fused_config.attention_probs_dropout_prob = dropout_probability

    torch.manual_seed(211)
    reference = GPNStarColCrossAttention(separate_config)
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(211)
    candidate = GPNStarColCrossAttention(fused_config)
    candidate_rng_state = torch.random.get_rng_state()
    assert torch.equal(candidate_rng_state, reference_rng_state)
    assert tuple(candidate.state_dict()) == tuple(reference.state_dict())
    for name, reference_tensor in reference.state_dict().items():
        torch.testing.assert_close(
            candidate.state_dict()[name], reference_tensor, atol=0.0, rtol=0.0
        )
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_fused_column_kv_preserves_parameter_order_state_dict_and_initialization(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _column_attention_pair(phylogeny_path)

    reference_state = reference.state_dict()
    candidate_state = candidate.state_dict()
    assert tuple(candidate_state) == tuple(reference_state)
    for name, reference_tensor in reference_state.items():
        torch.testing.assert_close(candidate_state[name], reference_tensor, atol=0.0, rtol=0.0)

    def parameter_specs(module):
        return tuple(
            (name, tuple(parameter.shape), parameter.dtype, parameter.requires_grad)
            for name, parameter in module.named_parameters()
        )

    assert parameter_specs(candidate) == parameter_specs(reference)
    projection_names = tuple(
        name
        for name, _parameter in candidate.named_parameters()
        if name.startswith(("key.", "value."))
    )
    assert projection_names == (
        "key.weight",
        "key.bias",
        "value.weight",
        "value.bias",
    )
    parameter_ids = tuple(id(parameter) for parameter in candidate.parameters())
    candidate.load_state_dict(reference_state, strict=True)
    reference.load_state_dict(candidate_state, strict=True)
    assert tuple(id(parameter) for parameter in candidate.parameters()) == parameter_ids


@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_fused_column_kv_matches_outputs_inputs_and_parameter_gradients(
    tmp_path,
    precision,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _column_attention_pair(phylogeny_path)
    reference.eval()
    candidate.eval()

    torch.manual_seed(223)
    reference_source = torch.randn(2, 3, 5, 16, requires_grad=True)
    candidate_source = reference_source.detach().clone().requires_grad_()

    def project(module, source):
        context = (
            nullcontext() if precision == "fp32" else torch.autocast("cpu", dtype=torch.bfloat16)
        )
        with context:
            return module._project_key_value(source)

    expected_key, expected_value = project(reference, reference_source)
    actual_key, actual_value = project(candidate, candidate_source)
    key_gradient = torch.linspace(
        -0.8,
        0.6,
        expected_key.numel(),
        dtype=expected_key.dtype,
    ).reshape_as(expected_key)
    value_gradient = torch.linspace(
        0.7,
        -0.5,
        expected_value.numel(),
        dtype=expected_value.dtype,
    ).reshape_as(expected_value)
    (expected_key * key_gradient).sum().add((expected_value * value_gradient).sum()).backward()
    (actual_key * key_gradient).sum().add((actual_value * value_gradient).sum()).backward()

    tolerance = 2e-6 if precision == "fp32" else 2e-3
    torch.testing.assert_close(actual_key, expected_key, atol=tolerance, rtol=tolerance)
    torch.testing.assert_close(actual_value, expected_value, atol=tolerance, rtol=tolerance)
    source_atol = tolerance if precision == "fp32" else 1e-2
    source_rtol = tolerance if precision == "fp32" else 5e-2
    torch.testing.assert_close(
        candidate_source.grad,
        reference_source.grad,
        atol=source_atol,
        rtol=source_rtol,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=tolerance, rtol=tolerance)
    assert reference.query.weight.grad is None
    assert candidate.query.weight.grad is None


@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_cross_layer_fused_kv_matches_per_layer_projections_and_gradients(
    tmp_path,
    precision,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        column_kv_implementation="fused",
        num_hidden_layers=3,
    )
    candidate_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        column_kv_implementation="cross_layer_fused",
        num_hidden_layers=3,
    )

    torch.manual_seed(251)
    reference = GPNStarModel(reference_config).eval()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(251)
    candidate = GPNStarModel(candidate_config).eval()
    candidate_rng_state = torch.random.get_rng_state()
    assert torch.equal(candidate_rng_state, reference_rng_state)
    assert tuple(candidate.state_dict()) == tuple(reference.state_dict())
    for name, reference_tensor in reference.state_dict().items():
        torch.testing.assert_close(
            candidate.state_dict()[name], reference_tensor, atol=0.0, rtol=0.0
        )

    torch.manual_seed(257)
    reference_source = torch.randn(2, 3, 5, 16, requires_grad=True)
    candidate_source = reference_source.detach().clone().requires_grad_()
    context = nullcontext() if precision == "fp32" else torch.autocast("cpu", dtype=torch.bfloat16)
    with context:
        expected = tuple(
            torch.cat(
                layer.attention.col_attention.self._project_key_value(reference_source),
                dim=-1,
            )
            for layer in reference.encoder.layer
        )
    context = nullcontext() if precision == "fp32" else torch.autocast("cpu", dtype=torch.bfloat16)
    with context:
        actual = candidate.encoder._project_all_column_key_values(candidate_source)
    assert len(actual) == len(expected) == 3
    expected_objective = 0.0
    actual_objective = 0.0
    tolerance = 2e-6 if precision == "fp32" else 2e-3
    for layer_index, (expected_layer, actual_layer) in enumerate(
        zip(expected, actual, strict=True)
    ):
        torch.testing.assert_close(actual_layer, expected_layer, atol=tolerance, rtol=tolerance)
        gradient = torch.linspace(
            -0.7 + 0.1 * layer_index,
            0.8 - 0.1 * layer_index,
            expected_layer.numel(),
            dtype=expected_layer.dtype,
        ).reshape_as(expected_layer)
        expected_objective = expected_objective + (expected_layer * gradient).sum()
        actual_objective = actual_objective + (actual_layer * gradient).sum()
    expected_objective.backward()
    actual_objective.backward()

    source_atol = tolerance if precision == "fp32" else 2e-2
    source_rtol = tolerance if precision == "fp32" else 7e-2
    torch.testing.assert_close(
        candidate_source.grad,
        reference_source.grad,
        atol=source_atol,
        rtol=source_rtol,
    )
    _assert_parameter_gradients_close(reference, candidate, atol=tolerance, rtol=tolerance)


def test_fused_column_kv_preserves_attention_dropout_rng(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _column_attention_pair(phylogeny_path, dropout_probability=0.25)
    reference.train()
    candidate.train()

    torch.manual_seed(227)
    hidden_states = torch.randn(2, 3, 4, 16)
    source_embeddings = torch.randn(2, 3, 5, 16)
    attention_mask = torch.zeros(2, 3, 1, 4, 5)
    evol_time_bias = torch.linspace(-0.2, 0.3, 4 * 5).reshape(1, 1, 1, 4, 5)

    torch.manual_seed(229)
    expected = reference(
        hidden_states,
        source_embeddings,
        attention_mask=attention_mask,
        evol_time_bias=evol_time_bias,
    )[0]
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(229)
    actual = candidate(
        hidden_states,
        source_embeddings,
        attention_mask=attention_mask,
        evol_time_bias=evol_time_bias,
    )[0]
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    torch.testing.assert_close(actual, expected, atol=3e-6, rtol=3e-6)


def test_fused_column_kv_preserves_adamw_step_and_state(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference, candidate = _column_attention_pair(phylogeny_path)
    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=3e-4,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=3e-4,
        weight_decay=0.1,
        foreach=False,
        fused=False,
    )

    torch.manual_seed(233)
    reference_source = torch.randn(2, 3, 5, 16, requires_grad=True)
    candidate_source = reference_source.detach().clone().requires_grad_()
    expected_key, expected_value = reference._project_key_value(reference_source)
    actual_key, actual_value = candidate._project_key_value(candidate_source)
    key_gradient = torch.linspace(-0.6, 0.9, expected_key.numel()).reshape_as(expected_key)
    value_gradient = torch.linspace(0.8, -0.4, expected_value.numel()).reshape_as(expected_value)
    (expected_key * key_gradient).sum().add((expected_value * value_gradient).sum()).backward()
    (actual_key * key_gradient).sum().add((actual_value * value_gradient).sum()).backward()
    reference_optimizer.step()
    candidate_optimizer.step()

    for name, reference_tensor in reference.state_dict().items():
        torch.testing.assert_close(
            candidate.state_dict()[name],
            reference_tensor,
            atol=2e-6,
            rtol=2e-6,
            msg=lambda message: f"{name}: {message}",
        )
    reference_parameters = tuple(reference.parameters())
    candidate_parameters = tuple(candidate.parameters())
    assert len(candidate_parameters) == len(reference_parameters)
    for reference_parameter, candidate_parameter in zip(
        reference_parameters, candidate_parameters, strict=True
    ):
        reference_has_state = reference_parameter in reference_optimizer.state
        candidate_has_state = candidate_parameter in candidate_optimizer.state
        assert candidate_has_state is reference_has_state
        if not reference_has_state:
            continue
        reference_state = reference_optimizer.state[reference_parameter]
        candidate_state = candidate_optimizer.state[candidate_parameter]
        assert candidate_state.keys() == reference_state.keys()
        for name, reference_value in reference_state.items():
            candidate_value = candidate_state[name]
            if torch.is_tensor(reference_value):
                torch.testing.assert_close(
                    candidate_value,
                    reference_value,
                    atol=2e-6,
                    rtol=2e-6,
                    msg=lambda message: f"{name}: {message}",
                )
            else:
                assert candidate_value == reference_value


@pytest.mark.parametrize(
    ("candidate_mode", "parameter_delta"),
    (("structural_fused", 8), ("structural_all", 16)),
)
def test_structural_row_qk_and_column_kv_preserve_full_model_init_forward_and_adamw(
    tmp_path,
    candidate_mode,
    parameter_delta,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    shared = {
        "phylogeny_implementation": "cached",
        "source_pooling_implementation": "grouped",
        "num_hidden_layers": 2,
    }
    reference_config = _config(
        phylogeny_path,
        column_kv_implementation="fused",
        row_qk_implementation="fused",
        **shared,
    )
    candidate_config = _config(
        phylogeny_path,
        column_kv_implementation=candidate_mode,
        row_qk_implementation=candidate_mode,
        **shared,
    )
    for config in (reference_config, candidate_config):
        config.attention_probs_dropout_prob = 0.2

    torch.manual_seed(347)
    reference = GPNStarModel(reference_config).train()
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(347)
    candidate = GPNStarModel(candidate_config).train()
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    _assert_expanded_named_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
    )
    assert len(tuple(candidate.parameters())) == (
        len(tuple(reference.parameters())) - parameter_delta
    )
    assert sum(parameter.numel() for parameter in candidate.parameters()) == sum(
        parameter.numel() for parameter in reference.parameters()
    )

    inputs = {
        "input_ids": (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8),
        "source_ids": (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long),
    }
    torch.manual_seed(349)
    expected = reference(**inputs).last_hidden_state
    reference_forward_rng = torch.random.get_rng_state()
    torch.manual_seed(349)
    actual = candidate(**inputs).last_hidden_state
    candidate_forward_rng = torch.random.get_rng_state()
    assert torch.equal(candidate_forward_rng, reference_forward_rng)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)

    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()
    _assert_expanded_named_tensors_close(
        ((name, parameter.grad) for name, parameter in reference.named_parameters()),
        ((name, parameter.grad) for name, parameter in candidate.named_parameters()),
        atol=2e-4,
        rtol=2e-4,
    )

    reference_optimizer = torch.optim.AdamW(
        reference.parameters(),
        lr=1e-3,
        foreach=False,
        fused=False,
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(),
        lr=1e-3,
        foreach=False,
        fused=False,
    )
    reference_optimizer.step()
    candidate_optimizer.step()
    _assert_expanded_named_tensors_close(
        reference.named_parameters(),
        candidate.named_parameters(),
        atol=2e-6,
        rtol=2e-6,
    )
    for state_name in ("exp_avg", "exp_avg_sq"):
        _assert_expanded_named_tensors_close(
            (
                (name, reference_optimizer.state[parameter].get(state_name))
                for name, parameter in reference.named_parameters()
            ),
            (
                (name, candidate_optimizer.state[parameter].get(state_name))
                for name, parameter in candidate.named_parameters()
            ),
            atol=2e-6,
            rtol=2e-6,
        )

    if candidate_mode == "structural_all":
        restored = GPNStarModel(candidate_config)
        restored.load_state_dict(candidate.state_dict(), strict=True)
        assert any("query_key_value.weight" in key for key in candidate.state_dict())
        assert not any(
            marker in key
            for key in candidate.state_dict()
            for marker in (".query_key.weight", ".key_value.weight")
        )


def test_structural_all_keeps_shape_specific_projection_calls(tmp_path, monkeypatch):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        column_kv_implementation="structural_all",
        row_qk_implementation="structural_all",
    )

    row = GPNStarRowSelfAttention(config).eval()
    row_calls = []
    row_project_range = row.query_key_value.project_range

    def record_row(inputs, start, count):
        row_calls.append((tuple(inputs.shape), start, count))
        return row_project_range(inputs, start, count)

    monkeypatch.setattr(row.query_key_value, "project_range", record_row)
    monkeypatch.setattr(
        row.query_key_value,
        "forward",
        lambda *_args, **_kwargs: pytest.fail("full-width row Q/K/V was executed"),
    )
    row(torch.randn(2, 3, 5, 16))
    assert row_calls == [((2, 1, 5, 16), 0, 2), ((2, 3, 5, 16), 2, 1)]

    column = GPNStarColCrossAttention(config).eval()
    column_calls = []
    column_project_range = column.query_key_value.project_range

    def record_column(inputs, start, count):
        column_calls.append((tuple(inputs.shape), start, count))
        return column_project_range(inputs, start, count)

    monkeypatch.setattr(column.query_key_value, "project_range", record_column)
    monkeypatch.setattr(
        column.query_key_value,
        "forward",
        lambda *_args, **_kwargs: pytest.fail("full-width column Q/K/V was executed"),
    )
    column(
        torch.randn(2, 5, 3, 16),
        torch.randn(2, 5, 4, 16),
        attention_mask=torch.zeros(2, 5, 1, 3, 4),
        evol_time_bias=torch.zeros(2, 1, 1, 3, 4),
    )
    assert column_calls == [((2, 5, 3, 16), 0, 1), ((2, 5, 4, 16), 1, 2)]


def test_cross_layer_grouped_kv_preserves_full_model_dropout_rng(tmp_path):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference_config = _config(
        phylogeny_path,
        phylogeny_implementation="cached",
        source_pooling_implementation="grouped",
        column_kv_implementation="fused",
        num_hidden_layers=5,
    )
    candidate_config = _config(
        phylogeny_path,
        phylogeny_implementation="cached",
        source_pooling_implementation="grouped",
        column_kv_implementation="cross_layer_fused_4",
        num_hidden_layers=5,
    )
    for config in (reference_config, candidate_config):
        config.hidden_dropout_prob = 0.2
        config.attention_probs_dropout_prob = 0.2

    torch.manual_seed(263)
    reference = GPNStarModel(reference_config).train()
    torch.manual_seed(263)
    candidate = GPNStarModel(candidate_config).train()
    candidate.load_state_dict(reference.state_dict(), strict=True)

    inputs = {
        "source_ids": (torch.arange(4 * 8).reshape(1, 4, 8) % 6).to(torch.uint8),
        "input_ids": (torch.arange(4 * 3).reshape(1, 4, 3) % 6).to(torch.uint8),
        "target_species": torch.tensor([[0, 2, 6]], dtype=torch.long),
    }
    torch.manual_seed(269)
    expected = reference(**inputs).last_hidden_state
    reference_rng_state = torch.random.get_rng_state()
    torch.manual_seed(269)
    actual = candidate(**inputs).last_hidden_state
    candidate_rng_state = torch.random.get_rng_state()

    assert torch.equal(candidate_rng_state, reference_rng_state)
    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)


def test_optimization_config_round_trips_and_cached_metadata_is_nonpersistent(
    tmp_path,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    config = _config(
        phylogeny_path,
        phylogeny_implementation="cached",
        source_pooling_implementation="grouped_chunked",
        column_kv_implementation="cross_layer_fused_4",
        row_qk_implementation="fused",
        layer_norm_implementation="structural_fused",
        fire_parameter_implementation="structural_fused",
        layer_bias_implementation="separate",
    )
    config_path = tmp_path / "config"
    config.save_pretrained(config_path)
    restored_config = GPNStarConfig.from_pretrained(config_path)
    assert restored_config.phylogeny_implementation == "cached"
    assert restored_config.source_pooling_implementation == "grouped_chunked"
    assert restored_config.column_kv_implementation == "cross_layer_fused_4"
    assert restored_config.row_qk_implementation == "fused"
    assert restored_config.layer_norm_implementation == "structural_fused"
    assert restored_config.fire_parameter_implementation == "structural_fused"
    assert restored_config.layer_bias_implementation == "separate"

    candidate = GPNStarModel(restored_config)
    buffer_names = dict(candidate.named_buffers())
    optimization_buffers = {
        "cached_in_clade_phylo_dist",
        "cached_clade_phylo_dist",
        "cached_target_clade_mask",
        "source_embedding.pooled_species_indices",
        "source_embedding.singleton_species_indices",
        "source_embedding.clade_output_order",
        "source_embedding.chunked_loop_species_indices_0",
    }
    assert optimization_buffers <= buffer_names.keys()
    assert optimization_buffers.isdisjoint(candidate.state_dict())

    reference = GPNStarModel(
        _config(
            phylogeny_path,
            phylogeny_implementation="dynamic",
            source_pooling_implementation="loop",
            layer_norm_implementation="structural_fused",
            fire_parameter_implementation="structural_fused",
        )
    )
    assert candidate.state_dict().keys() == reference.state_dict().keys()
    candidate.load_state_dict(reference.state_dict(), strict=True)


@pytest.mark.parametrize(
    (
        "phylogeny_implementation",
        "source_pooling_implementation",
        "column_kv_implementation",
        "row_qk_implementation",
        "num_hidden_layers",
    ),
    [
        ("cached", "loop", "separate", "separate", 1),
        ("dynamic", "grouped", "separate", "separate", 1),
        ("cached", "grouped", "separate", "separate", 1),
        ("cached", "grouped", "fused", "separate", 1),
        ("cached", "grouped", "fused", "fused", 1),
        ("cached", "grouped_chunked", "fused", "separate", 1),
        ("cached", "grouped", "cross_layer_fused", "separate", 3),
        ("cached", "grouped", "cross_layer_fused_4", "fused", 5),
    ],
)
def test_optimized_model_matches_dynamic_loop_outputs_and_parameter_gradients(
    tmp_path,
    phylogeny_implementation,
    source_pooling_implementation,
    column_kv_implementation,
    row_qk_implementation,
    num_hidden_layers,
):
    phylogeny_path = _write_phylogeny(tmp_path / "phylogeny")
    reference_config = _config(
        phylogeny_path,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        num_hidden_layers=num_hidden_layers,
    )
    candidate_config = _config(
        phylogeny_path,
        phylogeny_implementation=phylogeny_implementation,
        source_pooling_implementation=source_pooling_implementation,
        column_kv_implementation=column_kv_implementation,
        row_qk_implementation=row_qk_implementation,
        num_hidden_layers=num_hidden_layers,
    )

    torch.manual_seed(73)
    reference = GPNStarModel(reference_config).eval()
    candidate = GPNStarModel(candidate_config).eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    assert reference.phylo_info.clade_dict == CLADE_DICT
    assert candidate.phylo_info.clade_dict == CLADE_DICT

    source_ids = (torch.arange(2 * 4 * 8).reshape(2, 4, 8) % 6).to(torch.uint8)
    input_ids = (torch.arange(2 * 4 * 3).reshape(2, 4, 3) % 6).to(torch.uint8)
    target_species = torch.tensor([[0, 1, 2], [4, 6, 7]], dtype=torch.long)
    inputs = {
        "input_ids": input_ids,
        "source_ids": source_ids,
        "target_species": target_species,
    }

    expected = reference(**inputs).last_hidden_state
    actual = candidate(**inputs).last_hidden_state
    output_gradient = torch.linspace(-0.5, 0.8, expected.numel()).reshape_as(expected)
    (expected * output_gradient).sum().backward()
    (actual * output_gradient).sum().backward()

    torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
    _assert_parameter_gradients_close(reference, candidate, atol=2e-4, rtol=2e-4)
