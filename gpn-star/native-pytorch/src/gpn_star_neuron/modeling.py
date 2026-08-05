import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss
import numpy as np
from dataclasses import dataclass

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForMaskedLM,
    PreTrainedModel,
)
from transformers.modeling_outputs import (
    MaskedLMOutput,
)

from transformers import RoFormerConfig, apply_chunking_to_forward
from transformers.models.roformer.modeling_roformer import (
    RoFormerEncoder,
    RoFormerOnlyMLMHead,
    RoFormerSinusoidalPositionalEmbedding,
    RoFormerLayer,
)

from transformers.utils import ModelOutput

from typing import Optional, Tuple
import math
import networkx as nx


def _scaled_dot_product_attention(
    query,
    key,
    value,
    *,
    attention_mask,
    dropout_p,
    scale,
):
    """Run math SDPA without putting non-CUDA backends behind a CUDA context.

    The CUDA backend-selection context is a generator context manager.  Merely
    entering it on CPU or Trainium introduces a TorchDynamo graph break, even
    though it cannot select a CUDA kernel there.  Keep the upstream CUDA
    behavior while allowing Neuron to capture the complete static graph.
    """
    kwargs = {
        "attn_mask": attention_mask,
        "dropout_p": dropout_p,
        "scale": scale,
    }
    if query.device.type == "cuda":
        with torch.backends.cuda.sdp_kernel(
            enable_flash=False, enable_math=True, enable_mem_efficient=False
        ):
            return F.scaled_dot_product_attention(query, key, value, **kwargs)
    return F.scaled_dot_product_attention(query, key, value, **kwargs)


def _attention_probabilities(query, key, attention_mask, dropout_p, scale):
    """Reference math-SDPA probabilities with explicit static tensor shapes."""
    scores = torch.bmm(query, key.transpose(-1, -2)) * scale
    if attention_mask is not None:
        scores = scores + attention_mask
    # Match SDPA's mixed-precision behavior: reductions are FP32, while the
    # value matmul consumes probabilities in the value dtype.
    probabilities = F.softmax(scores.float(), dim=-1).to(query.dtype)
    if dropout_p:
        probabilities = F.dropout(probabilities, p=dropout_p, training=True)
    return probabilities


def _row_bmm_attention(
    query,
    key,
    value,
    *,
    attention_mask,
    dropout_p,
    scale,
):
    """Shape-aware row attention that computes the shared target map once.

    GPN-Star's row query and key have a singleton target dimension, while the
    value has ``T`` target rows.  Math SDPA therefore forms one probability
    map and broadcasts only the final probability/value product.  Preserve
    that exact behavior explicitly, but concatenate ``T * head_dim`` into one
    wide value matrix so Neuron sees two regular rank-3 BMMs instead of a
    rank-5 broadcasted SDPA.
    """
    batch_size, singleton_targets, num_heads, seq_len, head_dim = query.shape
    if singleton_targets != 1 or key.shape[1] != 1:
        raise ValueError("row BMM attention requires singleton query/key targets")
    num_targets = value.shape[1]

    query_bmm = query[:, 0].reshape(batch_size * num_heads, seq_len, head_dim)
    key_bmm = key[:, 0].reshape(batch_size * num_heads, seq_len, head_dim)
    mask_bmm = None
    if attention_mask is not None:
        mask_bmm = attention_mask.expand(batch_size, 1, num_heads, seq_len, seq_len)[:, 0].reshape(
            batch_size * num_heads, seq_len, seq_len
        )
    probabilities = _attention_probabilities(query_bmm, key_bmm, mask_bmm, dropout_p, scale)

    value_wide = value.permute(0, 2, 3, 1, 4).reshape(
        batch_size * num_heads, seq_len, num_targets * head_dim
    )
    context = torch.bmm(probabilities, value_wide)
    return context.reshape(batch_size, num_heads, seq_len, num_targets, head_dim).permute(
        0, 3, 1, 2, 4
    )


def _column_bmm_attention(
    query,
    key,
    value,
    *,
    attention_mask,
    dropout_p,
    scale,
):
    """Flatten column-attention batch axes into regular rank-3 BMMs."""
    batch_size, seq_len, num_heads, num_targets, head_dim = query.shape
    num_clades = key.shape[-2]
    groups = batch_size * seq_len * num_heads
    query_bmm = query.reshape(groups, num_targets, head_dim)
    key_bmm = key.reshape(groups, num_clades, head_dim)
    value_bmm = value.reshape(groups, num_clades, head_dim)
    mask_bmm = None
    if attention_mask is not None:
        mask_bmm = attention_mask.expand(
            batch_size, seq_len, num_heads, num_targets, num_clades
        ).reshape(groups, num_targets, num_clades)
    probabilities = _attention_probabilities(query_bmm, key_bmm, mask_bmm, dropout_p, scale)
    return torch.bmm(probabilities, value_bmm).reshape(
        batch_size, seq_len, num_heads, num_targets, head_dim
    )


class GPNStarConfig(RoFormerConfig):
    model_type = "GPNStar"

    def __init__(
        self,
        vocab_size=6,
        time_enc="fire_1",
        phylo_dist_path=None,
        clade_thres=0.2,
        phylogeny_implementation="dynamic",
        source_pooling_implementation="loop",
        attention_pool_embedding_implementation="separate",
        layer_norm_implementation="separate",
        fire_parameter_implementation="separate",
        layer_bias_implementation="separate",
        layer_no_decay_implementation="separate",
        encoder_bank_implementation="separate",
        attention_implementation="sdpa",
        row_attention_implementation=None,
        column_attention_implementation=None,
        column_kv_implementation="separate",
        row_qk_implementation="separate",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.vocab_size = vocab_size
        self.time_enc = time_enc
        self.max_evol_dist = None
        self.phylo_dist_path = phylo_dist_path
        self.clade_thres = clade_thres
        self.phylogeny_implementation = phylogeny_implementation
        self.source_pooling_implementation = source_pooling_implementation
        self.attention_pool_embedding_implementation = attention_pool_embedding_implementation
        self.layer_norm_implementation = layer_norm_implementation
        self.fire_parameter_implementation = fire_parameter_implementation
        self.layer_bias_implementation = layer_bias_implementation
        self.layer_no_decay_implementation = layer_no_decay_implementation
        self.encoder_bank_implementation = encoder_bank_implementation
        self.attention_implementation = attention_implementation
        self.row_attention_implementation = row_attention_implementation
        self.column_attention_implementation = column_attention_implementation
        self.column_kv_implementation = column_kv_implementation
        self.row_qk_implementation = row_qk_implementation


class GPNStarPackedLinear(nn.Linear):
    """Store equal-width projections in one parameter without changing initialization."""

    def __init__(self, in_features, projection_size, num_projections=2, bias=True):
        if num_projections < 2:
            raise ValueError("packed linear requires at least two projections")
        self.projection_size = projection_size
        self.num_projections = num_projections
        super().__init__(in_features, projection_size * num_projections, bias=bias)

    def reset_parameters(self):
        weight_slices = self.weight.split(self.projection_size, dim=0)
        bias_slices = (
            (None,) * self.num_projections
            if self.bias is None
            else self.bias.split(self.projection_size, dim=0)
        )
        bound = 1 / math.sqrt(self.in_features)
        for weight, bias in zip(weight_slices, bias_slices, strict=True):
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
            if bias is not None:
                nn.init.uniform_(bias, -bound, bound)

    def project_range(self, inputs, start, count):
        """Apply a static consecutive subset of the stored projections."""
        if start < 0 or count < 1 or start + count > self.num_projections:
            raise ValueError(
                f"invalid projection range start={start}, count={count}, "
                f"num_projections={self.num_projections}"
            )
        first = start * self.projection_size
        last = (start + count) * self.projection_size
        bias = None if self.bias is None else self.bias[first:last]
        return F.linear(inputs, self.weight[first:last], bias)


class GPNStarPackedEmbedding(nn.Embedding):
    """Store feature-wise embedding tables together while preserving RNG order."""

    def __init__(self, num_embeddings, feature_sizes, **kwargs):
        self.feature_sizes = tuple(int(size) for size in feature_sizes)
        if len(self.feature_sizes) < 2 or any(size < 1 for size in self.feature_sizes):
            raise ValueError("packed embedding requires at least two positive feature sizes")
        super().__init__(num_embeddings, sum(self.feature_sizes), **kwargs)

    @torch.no_grad()
    def reset_feature_parameters(self, *, mean=0.0, std=1.0):
        offset = 0
        for feature_size in self.feature_sizes:
            initialized = torch.empty(
                (self.num_embeddings, feature_size),
                device=self.weight.device,
                dtype=self.weight.dtype,
            )
            initialized.normal_(mean=mean, std=std)
            self.weight[:, offset : offset + feature_size].copy_(initialized)
            offset += feature_size
        self._fill_padding_idx_with_zero()

    def reset_parameters(self):
        self.reset_feature_parameters()

    def forward(self, inputs):
        return super().forward(inputs).split(self.feature_sizes, dim=-1)


class GPNStarPackedLayerNorm(nn.LayerNorm):
    """Store LayerNorm scale and bias in one parameter without changing its math."""

    def __init__(self, normalized_shape, eps=1e-5, *, device=None, dtype=None):
        nn.Module.__init__(self)
        self.normalized_shape = (
            (normalized_shape,) if isinstance(normalized_shape, int) else tuple(normalized_shape)
        )
        self.eps = eps
        self.elementwise_affine = True
        self.weight_bias = nn.Parameter(
            torch.empty(
                (2, *self.normalized_shape),
                device=device,
                dtype=dtype,
            )
        )
        self.reset_parameters()

    @property
    def weight(self):
        return None if self.weight_bias is None else self.weight_bias[0]

    @property
    def bias(self):
        return None if self.weight_bias is None else self.weight_bias[1]

    def reset_parameters(self):
        if self.weight_bias is not None:
            nn.init.ones_(self.weight)
            nn.init.zeros_(self.bias)

    def forward(self, inputs, weight_bias=None):
        if weight_bias is None:
            weight, bias = self.weight, self.bias
            if weight is None:
                raise ValueError("packed LayerNorm requires external weight and bias views")
        else:
            if len(weight_bias) != 2:
                raise ValueError("packed LayerNorm requires one weight and one bias view")
            weight, bias = weight_bias
        return F.layer_norm(
            inputs,
            self.normalized_shape,
            weight,
            bias,
            self.eps,
        )


class GPNStarPackedLayerBias(nn.Module):
    """Store one encoder layer's eight linear biases in one local parameter."""

    def __init__(self, biases):
        super().__init__()
        biases = tuple(biases)
        if len(biases) != 8:
            raise ValueError(f"packed layer bias requires 8 tensors, got {len(biases)}")
        if any(bias is None for bias in biases):
            raise ValueError("packed layer bias cannot contain a missing bias tensor")
        if any(bias.ndim != 1 for bias in biases):
            raise ValueError("packed layer bias requires one-dimensional tensors")
        first = biases[0]
        if any(bias.device != first.device for bias in biases[1:]):
            raise ValueError("packed layer bias tensors must share one device")
        if any(bias.dtype != first.dtype for bias in biases[1:]):
            raise ValueError("packed layer bias tensors must share one dtype")
        self.split_sizes = tuple(bias.numel() for bias in biases)
        self.bias = nn.Parameter(torch.cat(tuple(bias.detach() for bias in biases)))

    def views(self):
        """Return the eight legacy-shaped one-dimensional bias views."""
        return self.bias.split(self.split_sizes)

    @torch.no_grad()
    def reset_parameters(self):
        self.bias.zero_()


class GPNStarPackedLayerNoDecay(nn.Module):
    """Store one layer's packed biases and three LayerNorm pairs in one bank."""

    bias_view_count = 8
    layer_norm_count = 3

    def __init__(self, layer_bias, layer_norms):
        super().__init__()
        if not isinstance(layer_bias, GPNStarPackedLayerBias) or layer_bias.bias is None:
            raise ValueError("packed layer no-decay bank requires a local packed layer bias")
        layer_norms = tuple(layer_norms)
        if len(layer_norms) != self.layer_norm_count or any(
            not isinstance(layer_norm, GPNStarPackedLayerNorm)
            or layer_norm.weight_bias is None
            for layer_norm in layer_norms
        ):
            raise ValueError("packed layer no-decay bank requires three packed LayerNorms")
        layer_norm_views = tuple(
            view
            for layer_norm in layer_norms
            for view in (layer_norm.weight, layer_norm.bias)
        )
        tensors = (*layer_bias.views(), *layer_norm_views)
        if any(tensor.ndim != 1 for tensor in tensors):
            raise ValueError("packed layer no-decay values must be one-dimensional")
        first = tensors[0]
        if any(tensor.device != first.device for tensor in tensors[1:]):
            raise ValueError("packed layer no-decay values must share one device")
        if any(tensor.dtype != first.dtype for tensor in tensors[1:]):
            raise ValueError("packed layer no-decay values must share one dtype")
        self.split_sizes = tuple(tensor.numel() for tensor in tensors)
        self.bank = nn.Parameter(torch.cat(tuple(tensor.detach() for tensor in tensors)))

    def views(self):
        """Return eight projection biases followed by three weight/bias pairs."""
        return self.bank.split(self.split_sizes)

    @torch.no_grad()
    def reset_parameters(self):
        views = self.views()
        for bias in views[: self.bias_view_count]:
            bias.zero_()
        for offset in range(self.bias_view_count, len(views), 2):
            views[offset].fill_(1)
            views[offset + 1].zero_()


def _make_layer_norm(config, normalized_shape):
    implementation = getattr(config, "layer_norm_implementation", "separate")
    if implementation == "separate":
        return nn.LayerNorm(normalized_shape, eps=config.layer_norm_eps)
    if implementation == "structural_fused":
        return GPNStarPackedLayerNorm(normalized_shape, eps=config.layer_norm_eps)
    raise ValueError(
        "layer_norm_implementation must be 'separate' or "
        f"'structural_fused', got {implementation!r}"
    )


class FIRETimeBias(nn.Module):
    def __init__(self, max_dist, fire_hidden_size=32):
        super().__init__()
        self.c = nn.Parameter(torch.tensor(100, dtype=torch.float32))
        self.mlp = nn.Sequential(
            nn.Linear(1, fire_hidden_size, bias=False),
            nn.SiLU(),
            nn.Linear(fire_hidden_size, 1, bias=False),
        )
        self.max_dist = max_dist

    def forward(self, rel_pos: torch.tensor) -> torch.tensor:
        rel_pos = rel_pos[:, None, None, :, :, None].to(torch.float32)  # (B, 1 (L), 1 (A), T, C, 1)
        c = self.c.clamp(min=0)
        rel_pos = torch.log(c * rel_pos + 1) / torch.log(c * self.max_dist + 1)
        return self.mlp(rel_pos).squeeze(-1)


class GPNStarPackedFIRETimeBias(nn.Module):
    """Store one FIRE module's c/W1/W2 values in a single local parameter."""

    def __init__(self, max_dist, fire_hidden_size=32):
        super().__init__()
        if fire_hidden_size < 1:
            raise ValueError("FIRE hidden size must be positive")
        self.max_dist = max_dist
        self.fire_hidden_size = int(fire_hidden_size)
        self.fire_parameters = nn.Parameter(
            torch.empty(1 + 2 * self.fire_hidden_size, dtype=torch.float32)
        )
        self._external_initialization_target = None
        self.reset_parameters()

    def parameter_views(self, fire_parameters=None):
        """Return legacy-shaped c, input-weight, and output-weight views."""
        if fire_parameters is None:
            fire_parameters = self.fire_parameters
        expected_size = 1 + 2 * self.fire_hidden_size
        if (
            fire_parameters is None
            or fire_parameters.ndim != 1
            or fire_parameters.numel() != expected_size
        ):
            raise ValueError(f"packed FIRE parameters must have shape ({expected_size},)")
        c, input_weight, output_weight = fire_parameters.split(
            (1, self.fire_hidden_size, self.fire_hidden_size)
        )
        return (
            c.squeeze(0),
            input_weight.reshape(self.fire_hidden_size, 1),
            output_weight.reshape(1, self.fire_hidden_size),
        )

    @torch.no_grad()
    def reset_parameters(self):
        """Match the two legacy nn.Linear constructor initializations exactly."""
        c, input_weight, output_weight = self.parameter_views()
        c.fill_(100)
        for weight in (input_weight, output_weight):
            initialized = torch.empty(
                weight.shape,
                device=weight.device,
                dtype=weight.dtype,
            )
            nn.init.kaiming_uniform_(initialized, a=math.sqrt(5))
            weight.copy_(initialized)

    @torch.no_grad()
    def reset_mlp_parameters(self, *, mean=0.0, std=1.0, fire_parameters=None):
        """Match Hugging Face initialization without changing c or RNG order."""
        _, input_weight, output_weight = self.parameter_views(fire_parameters)
        for weight in (input_weight, output_weight):
            initialized = torch.empty(
                weight.shape,
                device=weight.device,
                dtype=weight.dtype,
            )
            initialized.normal_(mean=mean, std=std)
            weight.copy_(initialized)

    def move_to_encoder_bank(self, fire_parameters):
        """Remove the local root while preserving its post-init RNG position."""
        self.parameter_views(fire_parameters)
        self._external_initialization_target = fire_parameters
        self.register_buffer(
            "_encoder_bank_initialization_sentinel",
            torch.empty(0, device=fire_parameters.device),
            persistent=False,
        )
        self.register_parameter("fire_parameters", None)

    def forward(self, rel_pos: torch.Tensor, fire_parameters=None) -> torch.Tensor:
        c, input_weight, output_weight = self.parameter_views(fire_parameters)
        rel_pos = rel_pos[:, None, None, :, :, None].to(torch.float32)
        c = c.clamp(min=0)
        rel_pos = torch.log(c * rel_pos + 1) / torch.log(c * self.max_dist + 1)
        hidden = F.silu(F.linear(rel_pos, input_weight))
        return F.linear(hidden, output_weight).squeeze(-1)


class GPNStarPackedEncoderFIRE(nn.Module):
    """Store every encoder layer's equal-width packed FIRE root together."""

    def __init__(self, fire_modules):
        super().__init__()
        fire_modules = tuple(fire_modules)
        if not fire_modules or any(
            not isinstance(fire_module, GPNStarPackedFIRETimeBias)
            or fire_module.fire_parameters is None
            for fire_module in fire_modules
        ):
            raise ValueError("packed encoder FIRE bank requires local packed FIRE modules")
        first = fire_modules[0]
        if any(
            fire_module.fire_hidden_size != first.fire_hidden_size
            or fire_module.max_dist != first.max_dist
            for fire_module in fire_modules[1:]
        ):
            raise ValueError("packed encoder FIRE layouts must match")
        if any(
            fire_module.fire_parameters.device != first.fire_parameters.device
            for fire_module in fire_modules[1:]
        ):
            raise ValueError("packed encoder FIRE parameters must share one device")
        if any(
            fire_module.fire_parameters.dtype != first.fire_parameters.dtype
            for fire_module in fire_modules[1:]
        ):
            raise ValueError("packed encoder FIRE parameters must share one dtype")
        self.fire_hidden_size = first.fire_hidden_size
        self.bank = nn.Parameter(
            torch.stack(
                tuple(fire_module.fire_parameters.detach() for fire_module in fire_modules)
            )
        )

    @property
    def num_layers(self):
        return self.bank.shape[0]

    def layer_views(self):
        """Return one full FIRE parameter row view for each encoder layer."""
        return self.bank.unbind(0)


def _make_fire_time_bias(config):
    implementation = getattr(config, "fire_parameter_implementation", "separate")
    if implementation == "separate":
        return FIRETimeBias(config.max_evol_dist)
    if implementation == "structural_fused":
        return GPNStarPackedFIRETimeBias(config.max_evol_dist)
    raise ValueError(
        "fire_parameter_implementation must be 'separate' or "
        f"'structural_fused', got {implementation!r}"
    )


class GPNStarEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.input_embed = nn.Embedding(self.vocab_size, self.hidden_size)

    def forward(self, input_ids=None):
        target_embeddings = self.input_embed(input_ids.to(torch.int))
        return target_embeddings  # (B, L, T, H)


class GPNStarAttentionPool(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.num_attention_heads = config.num_attention_heads // 2
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.embedding_implementation = getattr(
            config, "attention_pool_embedding_implementation", "separate"
        )
        if self.embedding_implementation not in {"separate", "structural_fused"}:
            raise ValueError(
                "attention_pool_embedding_implementation must be 'separate' or "
                f"'structural_fused', got {self.embedding_implementation!r}"
            )
        if self.embedding_implementation == "structural_fused":
            self.attention_value_features = GPNStarPackedEmbedding(
                config.vocab_size,
                (self.num_attention_heads, self.all_head_size),
            )
        else:
            self.attention_weights = nn.Embedding(config.vocab_size, self.num_attention_heads)
            self.value = nn.Embedding(config.vocab_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)

        self.ffn = nn.Linear(self.all_head_size, config.hidden_size)

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.transpose(-2, -3)

    def bounded_embedding_features(self, source_ids):
        """Look up aligned attention and value features for one bounded bin."""
        if self.embedding_implementation == "structural_fused":
            return self.attention_value_features(source_ids)
        return (
            self.attention_weights(source_ids),
            self.value(source_ids),
        )

    def pool_embedded_features(self, attention_weights, values, in_clade_time_bias):
        """Pool one already-embedded clade with the legacy dropout shape."""
        attention_scores = attention_weights.transpose(-1, -2).unsqueeze(-2)
        value_layer = self.transpose_for_scores(values)
        attention_scores = attention_scores + in_clade_time_bias
        attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        attention_probs = self.dropout(attention_probs)
        pooled_layer = torch.matmul(attention_probs, value_layer)
        pooled_layer = pooled_layer.transpose(-2, -3).contiguous()
        new_pooled_layer_shape = pooled_layer.size()[:-3] + (self.all_head_size,)
        return pooled_layer.view(*new_pooled_layer_shape)

    def pool_features(self, source_ids, in_clade_time_bias):
        """Pool one clade to the shared pre-projection feature width."""
        return self.pool_embedded_features(
            *self.bounded_embedding_features(source_ids),
            in_clade_time_bias,
        )

    def forward(self, source_ids, in_clade_time_bias):
        return self.ffn(self.pool_features(source_ids, in_clade_time_bias))

    def grouped_features(self, attention_weights, values, time_bias):
        """Pool same-sized clades together before the shared output projection."""
        batch_size, seq_len, num_clades, clade_size, _ = attention_weights.shape
        attention_scores = attention_weights.permute(0, 1, 2, 4, 3).unsqueeze(-2)
        value_layer = values.view(
            batch_size,
            seq_len,
            num_clades,
            clade_size,
            self.num_attention_heads,
            self.attention_head_size,
        ).permute(0, 1, 2, 4, 3, 5)

        attention_probs = nn.functional.softmax(attention_scores + time_bias, dim=-1)
        attention_probs = self.dropout(attention_probs)
        pooled_layer = torch.matmul(attention_probs, value_layer).squeeze(-2)
        return pooled_layer.reshape(batch_size, seq_len, num_clades, self.all_head_size)


class GPNStarSourceModule(nn.Module):
    chunked_lookup_species = 156

    def __init__(self, config):
        super().__init__()

        self.attn_pool = GPNStarAttentionPool(config)
        self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        self.time_enc, self.time_scale = config.time_enc.split("_")
        self.time_scale = int(self.time_scale)
        self.source_pooling_implementation = getattr(
            config, "source_pooling_implementation", "loop"
        )
        if self.source_pooling_implementation not in {
            "loop",
            "grouped",
            "grouped_chunked",
        }:
            raise ValueError(
                "source_pooling_implementation must be 'loop', 'grouped', or 'grouped_chunked'"
            )
        self._pool_group_specs = ()
        self._loop_clade_species = ()
        self._chunked_loop_bin_specs = ()

        # time embedding modules. Move to higher level?
        if self.time_enc == "fire":
            self.embed_positions = _make_fire_time_bias(config)
        else:
            raise ValueError("time encoding not implemented.")

    def configure_clades(self, clade_dict):
        """Build immutable gather/order metadata for grouped source pooling."""
        pooled_by_size = {}
        singleton_clades = []
        singleton_species = []
        for clade_id, species in clade_dict.items():
            species = tuple(sorted(species))
            if len(species) == 1:
                singleton_clades.append(clade_id)
                singleton_species.append(species[0])
            else:
                pooled_by_size.setdefault(len(species), []).append((clade_id, species))

        pooled_species = []
        pooled_clades = []
        loop_clades = []
        loop_species = []
        group_specs = []
        offset = 0
        for clade_size in sorted(pooled_by_size):
            clades = pooled_by_size[clade_size]
            if len(clades) == 1:
                clade_id, species = clades[0]
                loop_clades.append(clade_id)
                loop_species.append(species)
                continue
            for clade_id, species in clades:
                pooled_clades.append(clade_id)
                pooled_species.extend(species)
            group_specs.append((offset, len(clades), clade_size))
            offset += len(clades) * clade_size

        feature_clades = pooled_clades + loop_clades + singleton_clades
        feature_positions = {clade_id: position for position, clade_id in enumerate(feature_clades)}
        output_order = [feature_positions[clade_id] for clade_id in clade_dict]

        self._pool_group_specs = tuple(group_specs)
        self._loop_clade_species = tuple(loop_species)
        chunked_bin_specs = []
        if self.source_pooling_implementation == "grouped_chunked":
            if len(pooled_species) > self.chunked_lookup_species:
                raise ValueError(
                    "grouped_chunked repeated-size lookup contains "
                    f"{len(pooled_species)} species, exceeding the fixed "
                    f"bound {self.chunked_lookup_species}"
                )
            bins = []
            current_bin = []
            current_width = 0
            first_loop_index = 0
            for loop_index, species in enumerate(loop_species):
                clade_size = len(species)
                if clade_size > self.chunked_lookup_species:
                    raise ValueError(
                        "grouped_chunked unique clade contains "
                        f"{clade_size} species, exceeding the fixed "
                        f"bound {self.chunked_lookup_species}"
                    )
                if current_bin and (current_width + clade_size > self.chunked_lookup_species):
                    bins.append((first_loop_index, tuple(current_bin)))
                    current_bin = []
                    current_width = 0
                    first_loop_index = loop_index
                current_bin.append(species)
                current_width += clade_size
            if current_bin:
                bins.append((first_loop_index, tuple(current_bin)))

            for bin_index, (first_loop_index, species_group) in enumerate(bins):
                buffer_name = f"chunked_loop_species_indices_{bin_index}"
                flat_species = [
                    species_index for species in species_group for species_index in species
                ]
                self.register_buffer(
                    buffer_name,
                    torch.tensor(flat_species, dtype=torch.long),
                    persistent=False,
                )
                chunked_bin_specs.append(
                    (
                        buffer_name,
                        first_loop_index,
                        tuple(map(len, species_group)),
                    )
                )
        self._chunked_loop_bin_specs = tuple(chunked_bin_specs)
        self.register_buffer(
            "pooled_species_indices",
            torch.tensor(pooled_species, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "singleton_species_indices",
            torch.tensor(singleton_species, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "clade_output_order",
            torch.tensor(output_order, dtype=torch.long),
            persistent=False,
        )

    def _forward_grouped(self, source_ids, in_clade_time_bias):
        source_ids = source_ids.to(torch.int)
        flat_source_ids = source_ids.index_select(-1, self.pooled_species_indices)
        flat_attention_weights, flat_values = self.attn_pool.bounded_embedding_features(
            flat_source_ids
        )
        flat_time_bias = in_clade_time_bias.index_select(-1, self.pooled_species_indices)

        pooled_features = []
        for offset, num_clades, clade_size in self._pool_group_specs:
            end = offset + num_clades * clade_size
            weights = flat_attention_weights[:, :, offset:end, :].reshape(
                *flat_attention_weights.shape[:2],
                num_clades,
                clade_size,
                self.attn_pool.num_attention_heads,
            )
            values = flat_values[:, :, offset:end, :].reshape(
                *flat_values.shape[:2],
                num_clades,
                clade_size,
                self.attn_pool.all_head_size,
            )
            time_bias = (
                flat_time_bias[..., offset:end]
                .reshape(1, 1, 1, 1, num_clades, clade_size)
                .permute(0, 1, 4, 2, 3, 5)
            )
            pooled_features.append(self.attn_pool.grouped_features(weights, values, time_bias))

        for species in self._loop_clade_species:
            pooled_features.append(
                self.attn_pool.pool_features(
                    source_ids[..., list(species)],
                    in_clade_time_bias[..., list(species)],
                ).unsqueeze(2)
            )
        pooled = self.attn_pool.ffn(torch.cat(pooled_features, dim=2))
        singletons = self.embed(source_ids.index_select(-1, self.singleton_species_indices))
        features = torch.cat((pooled, singletons), dim=2)
        return features.index_select(2, self.clade_output_order)

    def _forward_grouped_chunked(self, source_ids, in_clade_time_bias):
        """Pool VGP clades with bounded embedding lookups."""
        source_ids = source_ids.to(torch.int)
        pooled_features = []

        if self.pooled_species_indices.numel():
            flat_source_ids = source_ids.index_select(-1, self.pooled_species_indices)
            flat_attention_weights, flat_values = self.attn_pool.bounded_embedding_features(
                flat_source_ids
            )
            flat_time_bias = in_clade_time_bias.index_select(-1, self.pooled_species_indices)
            for offset, num_clades, clade_size in self._pool_group_specs:
                end = offset + num_clades * clade_size
                weights = flat_attention_weights[:, :, offset:end, :].reshape(
                    *flat_attention_weights.shape[:2],
                    num_clades,
                    clade_size,
                    self.attn_pool.num_attention_heads,
                )
                values = flat_values[:, :, offset:end, :].reshape(
                    *flat_values.shape[:2],
                    num_clades,
                    clade_size,
                    self.attn_pool.all_head_size,
                )
                time_bias = (
                    flat_time_bias[..., offset:end]
                    .reshape(1, 1, 1, 1, num_clades, clade_size)
                    .permute(0, 1, 4, 2, 3, 5)
                )
                pooled_features.append(self.attn_pool.grouped_features(weights, values, time_bias))

        for buffer_name, first_loop_index, clade_sizes in self._chunked_loop_bin_specs:
            bin_source_ids = source_ids.index_select(-1, getattr(self, buffer_name))
            bin_attention_weights, bin_values = self.attn_pool.bounded_embedding_features(
                bin_source_ids
            )
            offset = 0
            for relative_index, clade_size in enumerate(clade_sizes):
                end = offset + clade_size
                species = self._loop_clade_species[first_loop_index + relative_index]
                pooled_features.append(
                    self.attn_pool.pool_embedded_features(
                        bin_attention_weights[:, :, offset:end, :],
                        bin_values[:, :, offset:end, :],
                        in_clade_time_bias[..., list(species)],
                    ).unsqueeze(2)
                )
                offset = end

        if pooled_features:
            pooled = self.attn_pool.ffn(torch.cat(pooled_features, dim=2))
        else:
            pooled = self.embed.weight.new_empty(
                (*source_ids.shape[:2], 0, self.embed.embedding_dim)
            )
        singletons = self.embed(source_ids.index_select(-1, self.singleton_species_indices))
        features = torch.cat((pooled, singletons), dim=2)
        return features.index_select(2, self.clade_output_order)

    def forward(self, source_ids, clade_dict, in_clade_phylo_dist):
        in_clade_time_bias = self.embed_positions(
            in_clade_phylo_dist[None, None, :] * self.time_scale
        )

        if self.source_pooling_implementation == "grouped":
            return self._forward_grouped(source_ids, in_clade_time_bias)
        if self.source_pooling_implementation == "grouped_chunked":
            return self._forward_grouped_chunked(source_ids, in_clade_time_bias)

        # Attention pooling: per-species token -> per-clade token
        clade_pooled_source_ids = []
        for clade, species in clade_dict.items():
            species = list(species)
            if len(species) > 1:
                clade_pooled_source_ids.append(
                    self.attn_pool(
                        source_ids[..., species].to(torch.int),  # (B, L, N_c)
                        in_clade_time_bias[..., species],
                    )
                )  # (B, L, A, 1, N_c)
            else:
                clade_pooled_source_ids.append(
                    self.embed(source_ids[..., species[0]].to(torch.int))
                )
        clade_pooled_source_ids = torch.stack(clade_pooled_source_ids, dim=-2)  # (B, L, C, H)

        return clade_pooled_source_ids


class GPNStarColCrossAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(
            config, "embedding_size"
        ):
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )

        self.num_attention_heads = config.num_attention_heads // 2
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        # Time encoding
        self.time_enc, self.time_scale = config.time_enc.split("_")
        self.time_scale = int(self.time_scale)

        self.column_kv_implementation = getattr(config, "column_kv_implementation", "separate")
        if self.column_kv_implementation not in {
            "separate",
            "fused",
            "structural_fused",
            "structural_all",
            "cross_layer_fused",
            "cross_layer_fused_4",
        }:
            raise ValueError(
                "column_kv_implementation must be 'separate', 'fused', "
                "'structural_fused', 'structural_all', or "
                "a supported cross-layer fused mode, got "
                f"{self.column_kv_implementation!r}"
            )
        if self.column_kv_implementation == "structural_all":
            self.query_key_value = GPNStarPackedLinear(
                config.hidden_size, self.all_head_size, num_projections=3
            )
        else:
            self.query = nn.Linear(config.hidden_size, self.all_head_size)
        if self.column_kv_implementation == "structural_fused":
            self.key_value = GPNStarPackedLinear(config.hidden_size, self.all_head_size)
        elif self.column_kv_implementation != "structural_all":
            self.key = nn.Linear(config.hidden_size, self.all_head_size)
            self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.attention_probs_dropout_prob = config.attention_probs_dropout_prob
        self.attention_implementation = getattr(config, "column_attention_implementation", None)
        if self.attention_implementation is None:
            self.attention_implementation = getattr(config, "attention_implementation", "sdpa")

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.transpose(-2, -3)

    def _project_query(self, hidden_states, bias=None):
        if bias is not None:
            if self.column_kv_implementation != "structural_fused":
                raise ValueError("external column query bias requires structural_fused projections")
            return F.linear(hidden_states, self.query.weight, bias)
        if self.column_kv_implementation == "structural_all":
            return self.query_key_value.project_range(hidden_states, 0, 1)
        return self.query(hidden_states)

    def _project_key_value(self, source_embeddings, bias=None):
        if bias is not None:
            if self.column_kv_implementation != "structural_fused":
                raise ValueError(
                    "external column K/V bias requires structural_fused projections"
                )
            return F.linear(source_embeddings, self.key_value.weight, bias).split(
                self.all_head_size, dim=-1
            )
        if self.column_kv_implementation == "separate":
            return self.key(source_embeddings), self.value(source_embeddings)
        if self.column_kv_implementation == "structural_fused":
            return self.key_value(source_embeddings).split(self.all_head_size, dim=-1)
        if self.column_kv_implementation == "structural_all":
            return self.query_key_value.project_range(source_embeddings, 1, 2).split(
                self.all_head_size, dim=-1
            )

        weight = torch.cat((self.key.weight, self.value.weight), dim=0)
        if self.key.bias is None:
            if self.value.bias is not None:
                raise AssertionError("key and value projection bias settings differ")
            bias = None
        else:
            if self.value.bias is None:
                raise AssertionError("key and value projection bias settings differ")
            bias = torch.cat((self.key.bias, self.value.bias), dim=0)
        key_value = F.linear(source_embeddings, weight, bias)
        return key_value.split(self.all_head_size, dim=-1)

    def _resolve_key_value(self, source_embeddings, bias=None):
        if self.column_kv_implementation not in {
            "cross_layer_fused",
            "cross_layer_fused_4",
        }:
            return self._project_key_value(source_embeddings, bias)
        if bias is not None:
            raise ValueError("cross-layer column K/V cannot use an external bias")
        expected_width = 2 * self.all_head_size
        if source_embeddings.size(-1) != expected_width:
            raise ValueError(
                "cross-layer fused column K/V input has width "
                f"{source_embeddings.size(-1)}, expected {expected_width}"
            )
        return source_embeddings.split(self.all_head_size, dim=-1)

    def forward(
        self,
        hidden_states,
        source_embeddings,
        attention_mask=None,
        evol_time_bias=None,
        output_attentions=False,
        query_bias=None,
        key_value_bias=None,
    ):
        query_layer = self.transpose_for_scores(
            self._project_query(hidden_states, query_bias)
        )
        key_states, value_states = self._resolve_key_value(source_embeddings, key_value_bias)
        key_layer = self.transpose_for_scores(key_states)
        value_layer = self.transpose_for_scores(value_states)

        attention_mask = attention_mask + evol_time_bias.to(query_layer.dtype)
        # shape (B, L, A, T, D) x (B, L, A, D, C) -> (B, L, A, T, C)

        if output_attentions:
            attention_scores = torch.matmul(query_layer, key_layer.transpose(-1, -2))
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            if attention_mask is not None:
                attention_scores = attention_scores + attention_mask

            attention_probs = nn.functional.softmax(attention_scores, dim=-1)

            context_layer = torch.matmul(attention_probs, value_layer)

            context_layer = context_layer.transpose(-2, -3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)

            outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        elif self.attention_implementation == "bmm":
            context_layer = _column_bmm_attention(
                query_layer,
                key_layer,
                value_layer,
                attention_mask=attention_mask if attention_mask is not None else None,
                dropout_p=self.attention_probs_dropout_prob if self.training else 0.0,
                scale=1 / math.sqrt(self.attention_head_size),
            )

            context_layer = context_layer.transpose(-2, -3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)
            outputs = (context_layer,)

        else:
            context_layer = _scaled_dot_product_attention(
                query_layer,
                key_layer,
                value_layer,
                attention_mask=attention_mask if attention_mask is not None else None,
                dropout_p=self.attention_probs_dropout_prob if self.training else 0.0,
                scale=1 / math.sqrt(self.attention_head_size),
            )

            context_layer = context_layer.transpose(-2, -3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)

            outputs = (context_layer,)

        return outputs


class GPNStarColCrossOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size // 2, config.hidden_size)
        self.LayerNorm = _make_layer_norm(config, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_tensor: torch.Tensor = None,
        bias: torch.Tensor = None,
        layer_norm_weight_bias=None,
    ) -> torch.Tensor:
        hidden_states = (
            self.dense(hidden_states)
            if bias is None
            else F.linear(hidden_states, self.dense.weight, bias)
        )
        hidden_states = self.dropout(hidden_states)
        residual = hidden_states + input_tensor
        hidden_states = (
            self.LayerNorm(residual)
            if layer_norm_weight_bias is None
            else self.LayerNorm(residual, weight_bias=layer_norm_weight_bias)
        )
        return hidden_states


class GPNStarColAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = GPNStarColCrossAttention(config)
        self.out = GPNStarColCrossOutput(config)

        self.time_enc, self.time_scale = config.time_enc.split("_")
        self.time_scale = int(self.time_scale)

        if self.time_enc == "fire":
            self.embed_positions = _make_fire_time_bias(config)
        else:
            raise ValueError(f"Time encoding {self.time_enc} not implemented!")

    def forward(
        self,
        hidden_states,
        source_embeddings,
        attention_mask=None,
        phylo_dist=None,
        output_attentions=False,
        projection_biases=None,
        layer_norm_weight_bias=None,
        fire_parameters=None,
    ):
        if projection_biases is None:
            query_bias = key_value_bias = output_bias = None
        else:
            if len(projection_biases) != 3:
                raise ValueError("column attention requires three external bias tensors")
            query_bias, key_value_bias, output_bias = projection_biases
        if fire_parameters is None:
            evol_time_bias = self.embed_positions(phylo_dist)
        else:
            if not isinstance(self.embed_positions, GPNStarPackedFIRETimeBias):
                raise ValueError(
                    "external encoder FIRE parameters require structural_fused FIRE"
                )
            evol_time_bias = self.embed_positions(
                phylo_dist,
                fire_parameters=fire_parameters,
            )

        self_outputs = self.self(
            hidden_states=hidden_states,
            source_embeddings=source_embeddings,
            attention_mask=attention_mask,
            evol_time_bias=evol_time_bias,
            output_attentions=output_attentions,
            query_bias=query_bias,
            key_value_bias=key_value_bias,
        )
        output = (
            self.out(
                self_outputs[0],
                hidden_states,
                bias=output_bias,
                layer_norm_weight_bias=layer_norm_weight_bias,
            ),
        )
        if output_attentions:
            output = output + (self_outputs[1],)
        return output


class GPNStarRowSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        if config.hidden_size % config.num_attention_heads != 0 and not hasattr(
            config, "embedding_size"
        ):
            raise ValueError(
                f"The hidden size ({config.hidden_size}) is not a multiple of the number of attention "
                f"heads ({config.num_attention_heads})"
            )

        self.num_attention_heads = config.num_attention_heads // 2
        self.attention_head_size = int(config.hidden_size / config.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size

        self.time_enc, self.time_scale = config.time_enc.split("_")
        self.time_scale = int(self.time_scale)

        self.row_qk_implementation = getattr(config, "row_qk_implementation", "separate")
        if self.row_qk_implementation not in {
            "separate",
            "fused",
            "structural_fused",
            "structural_all",
        }:
            raise ValueError(
                "row_qk_implementation must be 'separate', 'fused', or "
                "'structural_fused', or 'structural_all', got "
                f"{self.row_qk_implementation!r}"
            )
        if self.row_qk_implementation == "structural_all":
            self.query_key_value = GPNStarPackedLinear(
                config.hidden_size, self.all_head_size, num_projections=3
            )
        elif self.row_qk_implementation == "structural_fused":
            self.query_key = GPNStarPackedLinear(config.hidden_size, self.all_head_size)
        else:
            self.query = nn.Linear(config.hidden_size, self.all_head_size)
            self.key = nn.Linear(config.hidden_size, self.all_head_size)
        if self.row_qk_implementation != "structural_all":
            self.value = nn.Linear(config.hidden_size, self.all_head_size)

        self.dropout = nn.Dropout(config.attention_probs_dropout_prob)
        self.attention_probs_dropout_prob = config.attention_probs_dropout_prob

        self.rotary_value = config.rotary_value
        self.attention_implementation = getattr(config, "row_attention_implementation", None)
        if self.attention_implementation is None:
            self.attention_implementation = getattr(config, "attention_implementation", "sdpa")

    def transpose_for_scores(self, x):
        new_x_shape = x.size()[:-1] + (
            self.num_attention_heads,
            self.attention_head_size,
        )
        x = x.view(*new_x_shape)
        return x.transpose(-2, -3)

    def _project_query_key(self, hidden_states, bias=None):
        if bias is not None:
            if self.row_qk_implementation != "structural_fused":
                raise ValueError("external row Q/K bias requires structural_fused projections")
            query_key = F.linear(hidden_states, self.query_key.weight, bias)
            return query_key.split(self.all_head_size, dim=-1)
        if self.row_qk_implementation == "separate":
            return self.query(hidden_states), self.key(hidden_states)
        if self.row_qk_implementation == "structural_fused":
            return self.query_key(hidden_states).split(self.all_head_size, dim=-1)
        if self.row_qk_implementation == "structural_all":
            return self.query_key_value.project_range(hidden_states, 0, 2).split(
                self.all_head_size, dim=-1
            )

        weight = torch.cat((self.query.weight, self.key.weight), dim=0)
        if self.query.bias is None:
            if self.key.bias is not None:
                raise AssertionError("query and key projection bias settings differ")
            bias = None
        else:
            if self.key.bias is None:
                raise AssertionError("query and key projection bias settings differ")
            bias = torch.cat((self.query.bias, self.key.bias), dim=0)
        query_key = F.linear(hidden_states, weight, bias)
        return query_key.split(self.all_head_size, dim=-1)

    def _project_value(self, hidden_states, bias=None):
        if bias is not None:
            if self.row_qk_implementation != "structural_fused":
                raise ValueError("external row value bias requires structural_fused projections")
            return F.linear(hidden_states, self.value.weight, bias)
        if self.row_qk_implementation == "structural_all":
            return self.query_key_value.project_range(hidden_states, 2, 1)
        return self.value(hidden_states)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        sinusoidal_pos=None,
        output_attentions=False,
        query_key_bias=None,
        value_bias=None,
    ):
        # attention scores are only calculated wrt the human genome
        query_states, key_states = self._project_query_key(
            hidden_states[:, :1, ...], query_key_bias
        )
        query_layer = self.transpose_for_scores(query_states)
        key_layer = self.transpose_for_scores(key_states)
        value_layer = self.transpose_for_scores(self._project_value(hidden_states, value_bias))

        if sinusoidal_pos is not None:
            if self.rotary_value:
                query_layer, key_layer, value_layer = self.apply_rotary_position_embeddings(
                    sinusoidal_pos, query_layer, key_layer, value_layer
                )
            else:
                query_layer, key_layer = self.apply_rotary_position_embeddings(
                    sinusoidal_pos, query_layer, key_layer
                )

        if output_attentions:
            attention_scores = torch.matmul(
                query_layer, key_layer.transpose(-1, -2)
            )  # (B, 1, A, L, L)
            attention_scores = attention_scores / math.sqrt(self.attention_head_size)
            if attention_mask is not None:
                # Apply the attention mask is (precomputed for all layers in RoFormerModel forward() function)
                attention_scores = attention_scores + attention_mask

            # Normalize the attention scores to probabilities.
            attention_probs = nn.functional.softmax(attention_scores, dim=-1)  # (B, 1, A, L, L)
            attention_probs = self.dropout(attention_probs)

            context_layer = torch.matmul(
                attention_probs, value_layer
            )  # (B, 1, A, L, L) x (B, T, A, L, D) -> (B, T, A, L, D)

            context_layer = context_layer.transpose(-2, -3).contiguous()  # (B, T, L, A, D)
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)  # (B, T, L, H/2)
            outputs = (context_layer, attention_probs) if output_attentions else (context_layer,)

        elif self.attention_implementation == "bmm":
            context_layer = _row_bmm_attention(
                query_layer,
                key_layer,
                value_layer,
                attention_mask=attention_mask if attention_mask is not None else None,
                dropout_p=self.attention_probs_dropout_prob if self.training else 0.0,
                scale=1 / math.sqrt(self.attention_head_size),
            )

            context_layer = context_layer.transpose(-2, -3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)
            outputs = (context_layer,)

        else:
            context_layer = _scaled_dot_product_attention(
                query_layer,
                key_layer,
                value_layer,
                attention_mask=attention_mask if attention_mask is not None else None,
                dropout_p=self.attention_probs_dropout_prob if self.training else 0.0,
                scale=1 / math.sqrt(self.attention_head_size),
            )

            context_layer = context_layer.transpose(-2, -3).contiguous()
            new_context_layer_shape = context_layer.size()[:-2] + (self.all_head_size,)
            context_layer = context_layer.view(*new_context_layer_shape)
            outputs = (context_layer,)

        return outputs

    @staticmethod
    def apply_rotary_position_embeddings(sinusoidal_pos, query_layer, key_layer, value_layer=None):
        # https://kexue.fm/archives/8265
        # sin [batch_size, num_heads, sequence_length, embed_size_per_head//2]
        # cos [batch_size, num_heads, sequence_length, embed_size_per_head//2]
        sin, cos = sinusoidal_pos.chunk(2, dim=-1)
        # sin [θ0,θ1,θ2......θd/2-1] -> sin_pos [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
        sin_pos = torch.stack([sin, sin], dim=-1).reshape_as(sinusoidal_pos)
        # cos [θ0,θ1,θ2......θd/2-1] -> cos_pos [θ0,θ0,θ1,θ1,θ2,θ2......θd/2-1,θd/2-1]
        cos_pos = torch.stack([cos, cos], dim=-1).reshape_as(sinusoidal_pos)
        # rotate_half_query_layer [-q1,q0,-q3,q2......,-qd-1,qd-2]
        rotate_half_query_layer = torch.stack(
            [-query_layer[..., 1::2], query_layer[..., ::2]], dim=-1
        ).reshape_as(query_layer)
        query_layer = query_layer * cos_pos + rotate_half_query_layer * sin_pos
        # rotate_half_key_layer [-k1,k0,-k3,k2......,-kd-1,kd-2]
        rotate_half_key_layer = torch.stack(
            [-key_layer[..., 1::2], key_layer[..., ::2]], dim=-1
        ).reshape_as(key_layer)
        key_layer = key_layer * cos_pos + rotate_half_key_layer * sin_pos
        if value_layer is not None:
            # rotate_half_value_layer [-v1,v0,-v3,v2......,-vd-1,vd-2]
            rotate_half_value_layer = torch.stack(
                [-value_layer[..., 1::2], value_layer[..., ::2]], dim=-1
            ).reshape_as(value_layer)
            value_layer = value_layer * cos_pos + rotate_half_value_layer * sin_pos
            return query_layer, key_layer, value_layer
        return query_layer, key_layer


class GPNStarRowSelfOutput(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dense = nn.Linear(config.hidden_size // 2, config.hidden_size)
        self.LayerNorm = _make_layer_norm(config, config.hidden_size)
        self.dropout = nn.Dropout(config.hidden_dropout_prob)

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_tensor: torch.Tensor = None,
        bias: torch.Tensor = None,
        layer_norm_weight_bias=None,
    ) -> torch.Tensor:
        hidden_states = (
            self.dense(hidden_states)
            if bias is None
            else F.linear(hidden_states, self.dense.weight, bias)
        )
        hidden_states = self.dropout(hidden_states)
        residual = hidden_states + input_tensor
        hidden_states = (
            self.LayerNorm(residual)
            if layer_norm_weight_bias is None
            else self.LayerNorm(residual, weight_bias=layer_norm_weight_bias)
        )
        return hidden_states


class GPNStarRowAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.self = GPNStarRowSelfAttention(config)
        self.out = GPNStarRowSelfOutput(config)

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        sinusoidal_pos=None,
        output_attentions=False,
        projection_biases=None,
        layer_norm_weight_bias=None,
    ):
        if projection_biases is None:
            query_key_bias = value_bias = output_bias = None
        else:
            if len(projection_biases) != 3:
                raise ValueError("row attention requires three external bias tensors")
            query_key_bias, value_bias, output_bias = projection_biases
        self_outputs = self.self(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            sinusoidal_pos=sinusoidal_pos,
            output_attentions=output_attentions,
            query_key_bias=query_key_bias,
            value_bias=value_bias,
        )
        output = (
            self.out(
                self_outputs[0],
                hidden_states,
                bias=output_bias,
                layer_norm_weight_bias=layer_norm_weight_bias,
            ),
        )
        if output_attentions:
            output = output + (self_outputs[1],)
        return output


class GPNStarAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.row_attention = GPNStarRowAttention(config)
        self.col_attention = GPNStarColAttention(config)

    def forward(
        self,
        hidden_states,
        source_embeddings,
        attention_mask=None,
        sinusoidal_pos=None,
        phylo_dist=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
        layer_biases=None,
        layer_norm_weight_biases=None,
        fire_parameters=None,
    ):
        if layer_biases is None:
            row_biases = col_biases = None
        else:
            if len(layer_biases) != 6:
                raise ValueError("layer attention requires six external bias tensors")
            row_biases = layer_biases[:3]
            col_biases = layer_biases[3:]
        if layer_norm_weight_biases is None:
            row_layer_norm = col_layer_norm = None
        else:
            if len(layer_norm_weight_biases) != 4:
                raise ValueError("layer attention requires four external LayerNorm tensors")
            row_layer_norm = layer_norm_weight_biases[:2]
            col_layer_norm = layer_norm_weight_biases[2:]
        row_output = self.row_attention(
            hidden_states=hidden_states.transpose(-2, -3),
            attention_mask=None,
            sinusoidal_pos=sinusoidal_pos,
            output_attentions=output_attentions,
            projection_biases=row_biases,
            layer_norm_weight_bias=row_layer_norm,
        )
        col_output = self.col_attention(
            hidden_states=row_output[0].transpose(-2, -3),
            source_embeddings=source_embeddings,
            attention_mask=attention_mask,
            phylo_dist=phylo_dist,
            output_attentions=output_attentions,
            projection_biases=col_biases,
            layer_norm_weight_bias=col_layer_norm,
            fire_parameters=fire_parameters,
        )
        out = (col_output[0],)
        if output_attentions:
            out = out + (
                row_output[1],
                col_output[1],
            )
        return out


class GPNStarLayer(RoFormerLayer):
    def __init__(self, config):
        super().__init__(config)
        self.output.LayerNorm = _make_layer_norm(config, config.hidden_size)
        self.attention = GPNStarAttention(config)
        self.layer_bias_implementation = getattr(config, "layer_bias_implementation", "separate")
        if self.layer_bias_implementation not in {"separate", "structural_fused"}:
            raise ValueError(
                "layer_bias_implementation must be 'separate' or "
                f"'structural_fused', got {self.layer_bias_implementation!r}"
            )
        if self.layer_bias_implementation == "separate":
            self.layer_bias = None
        else:
            row_mode = getattr(config, "row_qk_implementation", "separate")
            column_mode = getattr(config, "column_kv_implementation", "separate")
            if row_mode != "structural_fused" or column_mode != "structural_fused":
                raise ValueError(
                    "structural_fused layer bias requires structural_fused row Q/K "
                    "and column K/V projections"
                )
            bias_modules = (
                self.attention.row_attention.self.query_key,
                self.attention.row_attention.self.value,
                self.attention.row_attention.out.dense,
                self.attention.col_attention.self.query,
                self.attention.col_attention.self.key_value,
                self.attention.col_attention.out.dense,
                self.intermediate.dense,
                self.output.dense,
            )
            biases = tuple(module.bias for module in bias_modules)
            expected_split_sizes = (
                config.hidden_size,
                config.hidden_size // 2,
                config.hidden_size,
                config.hidden_size // 2,
                config.hidden_size,
                config.hidden_size,
                config.intermediate_size,
                config.hidden_size,
            )
            actual_split_sizes = tuple(bias.numel() for bias in biases if bias is not None)
            if actual_split_sizes != expected_split_sizes:
                raise ValueError(
                    "unexpected structural_fused layer bias sizes: "
                    f"expected {expected_split_sizes}, got {actual_split_sizes}"
                )
            self.layer_bias = GPNStarPackedLayerBias(biases)
            for module in bias_modules:
                module.register_parameter("bias", None)

        self.layer_no_decay_implementation = getattr(
            config,
            "layer_no_decay_implementation",
            "separate",
        )
        if self.layer_no_decay_implementation not in {"separate", "structural_fused"}:
            raise ValueError(
                "layer_no_decay_implementation must be 'separate' or "
                f"'structural_fused', got {self.layer_no_decay_implementation!r}"
            )
        if self.layer_no_decay_implementation == "separate":
            self.layer_no_decay = None
        else:
            layer_norms = (
                self.attention.row_attention.out.LayerNorm,
                self.attention.col_attention.out.LayerNorm,
                self.output.LayerNorm,
            )
            if self.layer_bias is None or any(
                not isinstance(layer_norm, GPNStarPackedLayerNorm)
                for layer_norm in layer_norms
            ):
                raise ValueError(
                    "structural_fused layer no-decay bank requires structural_fused "
                    "layer bias and LayerNorm implementations"
                )
            self.layer_no_decay = GPNStarPackedLayerNoDecay(
                self.layer_bias,
                layer_norms,
            )
            self.layer_bias = None
            for layer_norm in layer_norms:
                layer_norm.register_parameter("weight_bias", None)

    def _feed_forward_chunk_with_bias(
        self,
        attention_output,
        intermediate_bias,
        output_bias,
        layer_norm_weight_bias=None,
    ):
        intermediate_output = F.linear(
            attention_output,
            self.intermediate.dense.weight,
            intermediate_bias,
        )
        intermediate_output = self.intermediate.intermediate_act_fn(intermediate_output)
        layer_output = F.linear(intermediate_output, self.output.dense.weight, output_bias)
        layer_output = self.output.dropout(layer_output)
        residual = layer_output + attention_output
        if layer_norm_weight_bias is None:
            return self.output.LayerNorm(residual)
        return self.output.LayerNorm(
            residual,
            weight_bias=layer_norm_weight_bias,
        )

    def _apply_chunked_feed_forward_with_bias(
        self,
        attention_output,
        intermediate_bias,
        output_bias,
        layer_norm_weight_bias=None,
    ):
        if self.chunk_size_feed_forward <= 0:
            return self._feed_forward_chunk_with_bias(
                attention_output,
                intermediate_bias,
                output_bias,
                layer_norm_weight_bias,
            )

        tensor_shape = attention_output.shape[self.seq_len_dim]
        if tensor_shape % self.chunk_size_feed_forward != 0:
            raise ValueError(
                f"The dimension to be chunked {tensor_shape} has to be a multiple of the chunk "
                f"size {self.chunk_size_feed_forward}"
            )
        num_chunks = tensor_shape // self.chunk_size_feed_forward
        output_chunks = tuple(
            self._feed_forward_chunk_with_bias(
                attention_output_chunk,
                intermediate_bias,
                output_bias,
                layer_norm_weight_bias,
            )
            for attention_output_chunk in attention_output.chunk(
                num_chunks,
                dim=self.seq_len_dim,
            )
        )
        return torch.cat(output_chunks, dim=self.seq_len_dim)

    def forward(
        self,
        hidden_states,
        source_embeddings,
        attention_mask=None,
        sinusoidal_pos=None,
        phylo_dist=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_value=None,
        output_attentions=False,
        encoder_fire_parameters=None,
    ):
        # decoder uni-directional self-attention cached key/values tuple is at positions 1,2
        self_attn_past_key_value = past_key_value[:2] if past_key_value is not None else None
        layer_norm_weight_biases = None
        if self.layer_no_decay is None:
            layer_biases = None if self.layer_bias is None else self.layer_bias.views()
        else:
            layer_no_decay = self.layer_no_decay.views()
            layer_biases = layer_no_decay[: GPNStarPackedLayerNoDecay.bias_view_count]
            layer_norm_weight_biases = layer_no_decay[
                GPNStarPackedLayerNoDecay.bias_view_count :
            ]
        self_attention_outputs = self.attention(
            hidden_states,
            source_embeddings,
            attention_mask,
            sinusoidal_pos,
            phylo_dist,
            head_mask,
            output_attentions=output_attentions,
            past_key_value=self_attn_past_key_value,
            layer_biases=None if layer_biases is None else layer_biases[:6],
            layer_norm_weight_biases=(
                None
                if layer_norm_weight_biases is None
                else layer_norm_weight_biases[:4]
            ),
            fire_parameters=encoder_fire_parameters,
        )
        attention_output = self_attention_outputs[0]

        # if decoder, the last output is tuple of self-attn cache
        if self.is_decoder:
            outputs = self_attention_outputs[1:-1]
            present_key_value = self_attention_outputs[-1]
        else:
            outputs = self_attention_outputs[
                1:
            ]  # add self attentions if we output attention weights

        cross_attn_present_key_value = None
        if self.is_decoder and encoder_hidden_states is not None:
            if not hasattr(self, "crossattention"):
                raise ValueError(
                    f"If `encoder_hidden_states` are passed, {self} has to be instantiated with cross-attention "
                    "layers by setting `config.add_cross_attention=True`"
                )

            # cross_attn cached key/values tuple is at positions 3,4 of past_key_value tuple
            cross_attn_past_key_value = past_key_value[-2:] if past_key_value is not None else None
            cross_attention_outputs = self.crossattention(
                attention_output,
                attention_mask,
                sinusoidal_pos,
                head_mask,
                encoder_hidden_states,
                encoder_attention_mask,
                cross_attn_past_key_value,
                output_attentions,
            )
            attention_output = cross_attention_outputs[0]
            outputs = (
                outputs + cross_attention_outputs[1:-1]
            )  # add cross attentions if we output attention weights

            # add cross-attn cache to positions 3,4 of present_key_value tuple
            cross_attn_present_key_value = cross_attention_outputs[-1]
            present_key_value = present_key_value + cross_attn_present_key_value

        if layer_biases is None:
            layer_output = apply_chunking_to_forward(
                self.feed_forward_chunk,
                self.chunk_size_feed_forward,
                self.seq_len_dim,
                attention_output,
            )
        else:
            layer_output = self._apply_chunked_feed_forward_with_bias(
                attention_output,
                *layer_biases[-2:],
                layer_norm_weight_bias=(
                    None
                    if layer_norm_weight_biases is None
                    else layer_norm_weight_biases[-2:]
                ),
            )
        outputs = (layer_output,) + outputs

        # if decoder, return the attn key/values as the last output
        if self.is_decoder:
            outputs = outputs + (present_key_value,)

        return outputs


class GPNStarEncoder(RoFormerEncoder):
    def __init__(self, config):
        super().__init__(config)
        self.layer = nn.ModuleList(
            [GPNStarLayer(config) for _ in range(config.num_hidden_layers)]
        )  #
        self.column_kv_implementation = getattr(config, "column_kv_implementation", "separate")
        self.encoder_bank_implementation = getattr(
            config,
            "encoder_bank_implementation",
            "separate",
        )
        if self.encoder_bank_implementation not in {"separate", "fire_fused"}:
            raise ValueError(
                "encoder_bank_implementation must be 'separate' or "
                f"'fire_fused', got {self.encoder_bank_implementation!r}"
            )
        self.fire_bank = None
        if self.encoder_bank_implementation == "separate":
            return
        fire_modules = tuple(
            layer.attention.col_attention.embed_positions for layer in self.layer
        )
        if any(
            not isinstance(fire_module, GPNStarPackedFIRETimeBias)
            for fire_module in fire_modules
        ):
            raise ValueError(
                "fire_fused encoder bank requires structural_fused "
                "FIRE implementation"
            )
        self.fire_bank = GPNStarPackedEncoderFIRE(fire_modules)
        fire_views = self.fire_bank.layer_views()
        for fire_module, fire_parameters in zip(
            fire_modules,
            fire_views,
            strict=True,
        ):
            fire_module.move_to_encoder_bank(fire_parameters)

    def _project_column_key_values(self, source_embeddings, start_layer=0, end_layer=None):
        """Project the shared source once for a consecutive group of layers."""
        all_projections = tuple(layer.attention.col_attention.self for layer in self.layer)
        if end_layer is None:
            end_layer = len(all_projections)
        projections = all_projections[start_layer:end_layer]
        if not projections:
            raise ValueError("column K/V projection group must contain a layer")
        projection_width = 2 * projections[0].all_head_size
        weights = tuple(
            weight
            for projection in projections
            for weight in (projection.key.weight, projection.value.weight)
        )
        biases = tuple(
            bias
            for projection in projections
            for bias in (projection.key.bias, projection.value.bias)
        )
        if all(bias is None for bias in biases):
            bias = None
        elif any(bias is None for bias in biases):
            raise AssertionError("column key/value projection bias settings differ")
        else:
            bias = torch.cat(biases, dim=0)
        projected = F.linear(
            source_embeddings,
            torch.cat(weights, dim=0),
            bias,
        )
        return projected.split(projection_width, dim=-1)

    def _project_all_column_key_values(self, source_embeddings):
        """Project the shared source once for every encoder layer's column K/V."""
        return self._project_column_key_values(source_embeddings, 0, len(self.layer))

    def forward(
        self,
        hidden_states,
        source_embeddings,
        attention_mask=None,
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        past_key_values=None,
        use_cache=None,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=True,
        phylo_dist=None,
        **kwargs,
    ):
        if self.gradient_checkpointing and self.training:
            use_cache = False
        all_hidden_states = () if output_hidden_states else None
        all_row_attentions = () if output_attentions else None
        all_col_attentions = () if output_attentions else None

        past_key_values_length = (
            past_key_values[0][0].shape[2] if past_key_values is not None else 0
        )

        # [sequence_length, embed_size_per_head] -> [batch_size, num_heads, sequence_length, embed_size_per_head]
        sinusoidal_pos = self.embed_positions(hidden_states.shape[:-1], past_key_values_length)[
            None, None, :, :
        ]

        if self.fire_bank is None:
            fire_views = (None,) * len(self.layer)
        else:
            fire_views = self.fire_bank.layer_views()

        projection_group_size = None
        if self.column_kv_implementation == "cross_layer_fused":
            projection_group_size = len(self.layer)
        elif self.column_kv_implementation == "cross_layer_fused_4":
            projection_group_size = 4
        projected_source_embeddings = None
        next_decoder_cache = () if use_cache else None
        for i, layer_module in enumerate(self.layer):
            if output_hidden_states:
                all_hidden_states = all_hidden_states + (hidden_states,)

            layer_head_mask = head_mask[i] if head_mask is not None else None
            past_key_value = past_key_values[i] if past_key_values is not None else None
            fire_parameters = fire_views[i]
            if projection_group_size is not None and i % projection_group_size == 0:
                projected_source_embeddings = self._project_column_key_values(
                    source_embeddings,
                    i,
                    min(i + projection_group_size, len(self.layer)),
                )
            layer_source_embeddings = (
                source_embeddings
                if projected_source_embeddings is None
                else projected_source_embeddings[i % projection_group_size]
            )

            if self.gradient_checkpointing and self.training:

                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(
                            *inputs[:-1],
                            past_key_value,
                            output_attentions,
                            encoder_fire_parameters=inputs[-1],
                        )

                    return custom_forward

                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer_module),
                    hidden_states,
                    layer_source_embeddings,
                    attention_mask,
                    sinusoidal_pos,
                    phylo_dist,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    fire_parameters,
                )
            else:
                layer_outputs = layer_module(
                    hidden_states,
                    layer_source_embeddings,
                    attention_mask,
                    sinusoidal_pos,
                    phylo_dist,
                    layer_head_mask,
                    encoder_hidden_states,
                    encoder_attention_mask,
                    past_key_value,
                    output_attentions,
                    encoder_fire_parameters=fire_parameters,
                )

            hidden_states = layer_outputs[0]
            if use_cache:
                next_decoder_cache += (layer_outputs[-1],)
            if output_attentions:
                all_row_attentions = all_row_attentions + (layer_outputs[1],)
                all_col_attentions = all_col_attentions + (layer_outputs[2],)

        if output_hidden_states:
            all_hidden_states = all_hidden_states + (hidden_states,)

        if not return_dict:
            return tuple(
                v
                for v in [
                    hidden_states,
                    next_decoder_cache,
                    all_hidden_states,
                    all_row_attentions,
                    all_col_attentions,
                ]
                if v is not None
            )
        return BaseModelOutputWithRowAndColAttentions(
            last_hidden_state=hidden_states,
            past_key_values=next_decoder_cache,
            hidden_states=all_hidden_states,
            row_attentions=all_row_attentions,
            col_attentions=all_col_attentions,
        )


@dataclass
class BaseModelOutputWithRowAndColAttentions(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    past_key_values: Optional[Tuple[Tuple[torch.FloatTensor]]] = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    row_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None
    col_attentions: Optional[Tuple[torch.FloatTensor, ...]] = None


class GPNStarPreTrainedModel(PreTrainedModel):
    config_class = GPNStarConfig
    base_model_prefix = "model"

    def _init_weights(self, module):
        """Initialize the weights"""
        if isinstance(module, GPNStarPackedLayerNoDecay):
            module.reset_parameters()
        elif isinstance(module, GPNStarPackedLayerBias):
            module.reset_parameters()
        elif isinstance(module, GPNStarPackedLayerNorm):
            if module.weight_bias is not None:
                module.reset_parameters()
        elif isinstance(module, GPNStarPackedFIRETimeBias):
            initialization_target = module._external_initialization_target
            if module.fire_parameters is not None or initialization_target is not None:
                module.reset_mlp_parameters(
                    std=self.config.initializer_range,
                    fire_parameters=initialization_target,
                )
            module._external_initialization_target = None
            if hasattr(module, "_encoder_bank_initialization_sentinel"):
                module.register_buffer(
                    "_encoder_bank_initialization_sentinel",
                    None,
                    persistent=False,
                )
        elif isinstance(module, GPNStarPackedEmbedding):
            module.reset_feature_parameters(std=self.config.initializer_range)
        elif isinstance(module, GPNStarPackedLinear):
            for weight in module.weight.data.split(module.projection_size, dim=0):
                weight.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, nn.Linear):
            # Slightly different from the TF version which uses truncated_normal for initialization
            # cf https://github.com/pytorch/pytorch/pull/5617
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, RoFormerSinusoidalPositionalEmbedding):
            pass
        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(mean=0.0, std=self.config.initializer_range)
            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()
        elif isinstance(module, nn.LayerNorm):
            module.bias.data.zero_()
            module.weight.data.fill_(1.0)

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, RoFormerEncoder):
            module.gradient_checkpointing = value


class GPNStarPhyloInfo:
    def __init__(self, config):
        # Four variables extracted from the phylogenetic tree
        # Pairwise distance (N, N)
        # Distance to MRCA of the clade (N,)
        # Clades dict {clade: set(species)}
        # Clade labels (N,)

        # Read
        self.phylo_dist_pairwise = torch.tensor(np.load(config.phylo_dist_path + "/pairwise.npy"))
        self.in_clade_phylo_dist = torch.tensor(np.load(config.phylo_dist_path + "/in_clade.npy"))

        self.clade_dict = self.cluster_clades(self.phylo_dist_pairwise, config.clade_thres)

        self.clade_labels = torch.zeros(self.phylo_dist_pairwise.shape[0], dtype=torch.int64)
        for clade_id, species in self.clade_dict.items():
            for s in species:
                self.clade_labels[s] = clade_id

        self.max_evol_dist = self.phylo_dist_pairwise.max().item()

    @staticmethod
    def cluster_clades(phylo_dist_pairwise, threshold):
        N = phylo_dist_pairwise.shape[0]
        G = nx.Graph()
        G.add_nodes_from(range(N))
        for i in range(N):
            for j in range(i + 1, N):
                if phylo_dist_pairwise[i, j] <= threshold:
                    G.add_edge(i, j)
        clade_dict = {i: nodes for i, nodes in enumerate(list(nx.connected_components(G)))}
        return clade_dict


class GPNStarModel(GPNStarPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.config = config
        self.phylo_info = GPNStarPhyloInfo(config)
        self.config.max_evol_dist = self.phylo_info.max_evol_dist
        self.target_embedding = GPNStarEmbedding(self.config)
        self.source_embedding = GPNStarSourceModule(self.config)
        self.encoder = GPNStarEncoder(self.config)

        self.phylogeny_implementation = getattr(config, "phylogeny_implementation", "dynamic")
        if self.phylogeny_implementation not in {"dynamic", "cached"}:
            raise ValueError("phylogeny_implementation must be 'dynamic' or 'cached'")
        if self.source_embedding.source_pooling_implementation in {
            "grouped",
            "grouped_chunked",
        }:
            self.source_embedding.configure_clades(self.phylo_info.clade_dict)

        if self.phylogeny_implementation == "cached":
            num_clades = len(self.phylo_info.clade_dict)
            clade_phylo_dist = self.compute_clade_means(
                self.phylo_info.phylo_dist_pairwise.unsqueeze(0),
                self.phylo_info.clade_labels,
                num_clades,
            )[0]
            self.register_buffer(
                "cached_in_clade_phylo_dist",
                self.phylo_info.in_clade_phylo_dist.to(torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "cached_clade_phylo_dist",
                clade_phylo_dist.to(torch.float32),
                persistent=False,
            )
            self.register_buffer(
                "cached_target_clade_mask",
                F.one_hot(self.phylo_info.clade_labels, num_classes=num_clades).to(torch.bool),
                persistent=False,
            )

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        input_ids=None,
        source_ids=None,
        target_species=None,
        output_attentions=False,
        **kwargs,
    ):
        hidden_states = self.target_embedding(
            input_ids=input_ids,
        )  # (B, L, T, H)

        clade_dict = self.phylo_info.clade_dict
        if self.phylogeny_implementation == "cached":
            in_clade_phylo_dist = self.cached_in_clade_phylo_dist
        else:
            in_clade_phylo_dist = self.phylo_info.in_clade_phylo_dist.to(hidden_states.device)
            phylo_dist_pairwise = self.phylo_info.phylo_dist_pairwise.to(hidden_states.device)
            clade_labels = self.phylo_info.clade_labels.to(hidden_states.device)

        # Embed source sequences
        source_embeddings = self.source_embedding(
            source_ids, clade_dict, in_clade_phylo_dist
        )  # (B, L, C, H)

        # Source-target phylo distance
        if self.phylogeny_implementation == "cached":
            phylo_dist = self.cached_clade_phylo_dist[target_species]
            target_clade_mask = self.cached_target_clade_mask[target_species]
        else:
            phylo_dist = phylo_dist_pairwise[target_species]  # (B, T, N)
            phylo_dist = self.compute_clade_means(
                phylo_dist, clade_labels, len(clade_dict)
            )  # (B, T, C)
            target_clades = clade_labels[target_species]  # (B, T)
            target_clade_mask = F.one_hot(target_clades, num_classes=phylo_dist.size(-1))
        # Each target species do not query the clade it comes from
        attention_mask = target_clade_mask.to(hidden_states.dtype)  # (B, T, C)
        attention_mask = attention_mask * torch.finfo(hidden_states.dtype).min  # (B, T, C)
        attention_mask = attention_mask[:, None, None, :, :]

        x = self.encoder(
            hidden_states,
            source_embeddings,
            phylo_dist=phylo_dist,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            **kwargs,
        )
        return x

    @staticmethod
    def compute_clade_means(A, indices, C):
        B, T, N = A.shape
        A_flat = A.reshape(-1, N)  # Shape: (B*T, N)
        indices_expanded = indices.unsqueeze(0).expand(A_flat.shape[0], N)  # Shape: (B*T, N)
        sums = torch.zeros(A_flat.shape[0], C, device=A.device, dtype=A.dtype)
        counts = torch.zeros(A_flat.shape[0], C, device=A.device, dtype=A.dtype)
        sums.scatter_add_(dim=1, index=indices_expanded, src=A_flat)
        ones = torch.ones_like(A_flat)
        counts.scatter_add_(dim=1, index=indices_expanded, src=ones)
        counts = counts.clamp(min=1)
        means_flat = sums / counts
        means = means_flat.view(B, T, C)
        return means


def compute_loss(
    logits,
    labels,
    output_probs,
    loss_weight,
    vocab_size,
    loss_denominator=None,
):
    loss = None
    if labels is not None and loss_weight is None:
        loss_fct = CrossEntropyLoss()
        loss = loss_fct(logits.view(-1, vocab_size), labels.view(-1))

    elif labels is not None and loss_weight is not None:
        # Keep the reduction static-shaped.  Boolean-indexing the masked tokens
        # creates a data-dependent tensor length, which forces Trainium to
        # compile a new graph whenever the stochastic MLM mask count changes.
        # Replacing ignored labels with a valid sentinel and multiplying their
        # weights by zero is algebraically identical to filtering them out.
        labels = labels.view(-1)
        include = labels != -100
        safe_labels = labels.masked_fill(~include, 0)
        loss_weight = loss_weight.view(-1).masked_fill(~include, 0)
        # Neuron's cross_entropy kernel validates ignore_index through an
        # internal nonzero, reintroducing a large data-dependent allocation.
        # The usual log-softmax + target gather is the same hard-label CE and
        # remains fully static-shaped.
        log_probs = F.log_softmax(logits.view(-1, vocab_size).float(), dim=-1)
        token_loss = -torch.gather(log_probs, dim=1, index=safe_labels[:, None]).squeeze(1)
        denominator = loss_weight.sum() if loss_denominator is None else loss_denominator
        # B=1 can legitimately contain no masked, positive-weight targets.
        # Preserve a zero contribution rather than producing 0/0; an external
        # logical-group denominator remains unchanged whenever it is positive.
        denominator = denominator + denominator.eq(0).to(denominator.dtype)
        loss = (token_loss * loss_weight).sum() / denominator

    elif output_probs is not None:
        output_probs = output_probs.view(-1, vocab_size)
        include = (output_probs != 0.0).any(dim=-1)
        loss_weight = loss_weight.view(-1).masked_fill(~include, 0)
        log_probs = F.log_softmax(logits.view(-1, vocab_size).float(), dim=-1)
        token_loss = -(output_probs * log_probs).sum(dim=-1)
        denominator = loss_weight.sum()
        # The original filtered expression returns zero for an all-empty soft
        # target batch (the sum is over an empty tensor), so retain that edge
        # case while keeping the graph static-shaped.
        denominator = denominator + (~include.any()).to(denominator.dtype)
        loss = (token_loss * loss_weight / denominator).sum()
    return loss


class GPNStarForMaskedLM(GPNStarPreTrainedModel):
    # NEURON PATCH (dev, head compat fix): transformers 4.x used a LIST for `_tied_weights_keys`;
    # transformers 5.x expects a DICT (a list raises `'list' object has no attribute 'keys'` in
    # post_init/get_expanded_tied_weights_keys). The checkpoint stores `cls.predictions.decoder.weight`;
    # only `decoder.bias` is absent and is tied to `cls.predictions.bias` by the loader. No math change.
    _tied_weights_keys = {}

    def __init__(self, config):
        super().__init__(config)

        self.model = GPNStarModel(config)
        self.cls = RoFormerOnlyMLMHead(config)
        self.cls.predictions.transform.LayerNorm = _make_layer_norm(config, config.embedding_size)

        # Initialize weights and apply final processing
        self.post_init()

    def forward(
        self,
        labels=None,
        output_probs=None,
        loss_weight=None,
        loss_denominator=None,
        **kwargs,
    ):
        hidden_state = self.model(**kwargs).last_hidden_state
        logits = self.cls(hidden_state)
        loss = compute_loss(
            logits,
            labels,
            output_probs,
            loss_weight,
            self.config.vocab_size,
            loss_denominator=loss_denominator,
        )
        return MaskedLMOutput(
            loss=loss,
            logits=logits,
        )


def load_model(model_path):
    """Load model with validated phylo_dist_path.

    If config.phylo_dist_path doesn't exist on filesystem, tries fallback
    path at model_path/phylo_dist/. Raises Exception if neither exists.
    """
    config = AutoConfig.from_pretrained(model_path)

    if not os.path.exists(config.phylo_dist_path):
        fallback_path = os.path.join(model_path, "phylo_dist")
        if os.path.exists(fallback_path):
            config.phylo_dist_path = fallback_path
        else:
            raise Exception(
                f"phylo_dist_path '{config.phylo_dist_path}' does not exist "
                f"and fallback path '{fallback_path}' does not exist"
            )

    return AutoModelForMaskedLM.from_pretrained(model_path, config=config)


AutoConfig.register("GPNStar", GPNStarConfig)
AutoModel.register(GPNStarConfig, GPNStarModel)
AutoModelForMaskedLM.register(GPNStarConfig, GPNStarForMaskedLM)
