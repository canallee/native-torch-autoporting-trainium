"""gpn_star_neuron — GPN-Star's OWN definition, on Trainium (DEV mode).

The porting product is GPN-Star's own, editable, composable definition — the full
`GPNStarForMaskedLM` (phylogeny-aware MSA encoder + masked-LM head), **vendored** in `modeling.py`
(from `gpn/star/model.py`, MIT; see VENDORED.md) and made to run on Trainium — so you can
subclass it, swap the axial-attention / FIRE-bias modules, and build/train new genomic models from it.
Vendoring the definition also drops the `gpn`-package dependency: `modeling.py` needs only transformers +
networkx (+ torch/numpy).

GPN-Star (`songlab/gpn-star-tair10-b18-25m`, `GPNStarConfig(RoFormerConfig)`, ~25M, 512-hidden/8-layer)
is a phylogeny-aware, MSA-input genomic LM: axial attention over a whole-genome alignment (row
self-attention along the sequence + column/cross attention across aligned species/clades), a FIRE
relative-position + phylo-distance bias, and RoFormer rotary positions. Its forward takes MSA-style
tensors, NOT a single DNA string:
    input_ids       (B, L, T)   token ids for the T target rows (T=1 = reference genome)
    source_ids      (B, L, N)   token ids for the full N-species alignment column (N=18 for tair10-b18)
    target_species  (B, T)      index (into the N species) of each target row

    import gpn_star_neuron as G
    model = G.load(device="neuron")                        # full GPNStarForMaskedLM, on Trainium
    N = G.num_species()
    input_ids, source_ids, target_species = G.build_synthetic_msa(N)   # or your real tokenized MSA
    out = model(input_ids=input_ids.to("neuron"), source_ids=source_ids.to("neuron"),
                target_species=target_species.to("neuron"), output_hidden_states=True)
    logits = out.logits                                    # (B, L, T, vocab)  MLM head
    parts  = G.submodules(model)                           # encoder / cls head — compose freely

The encoder/MLM-head compute path needs no Neuron op patch (axial attention is matmul/softmax + rotary and
lowers cleanly forward + backward). The weighted training loss uses an algebraically equivalent
static-shape reduction to avoid mask-count recompilation. Two loading/compatibility shims construct on the
real device (transformers-5.13 meta-init crashes GPN-Star's tensor-computing __init__) and adapt
`_tied_weights_keys` list→{} plus the absent tied decoder bias. Use the pinned Trainium environment documented in the native-PyTorch environment documented in this directory.
"""

import os

import numpy as np
import torch

from .modeling import (
    GPNStarConfig,
    GPNStarForMaskedLM,
    GPNStarModel as GPNStarModel,
    GPNStarPackedEncoderFIRE as GPNStarPackedEncoderFIRE,
    GPNStarPackedLayerNoDecay as GPNStarPackedLayerNoDecay,
)  # vendored definition

MODEL_NAME = "songlab/gpn-star-tair10-b18-25m"  # arabidopsis, 25M params, 18-species alignment
FAST_DROPOUT_RNG_VERSION = "aws-f6db353-nki05-physical-2d-lnc2-full-state-v3"


def _logical_nc_config() -> int:
    raw = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1")
    try:
        logical_nc_config = int(raw)
    except ValueError as exc:
        raise ValueError(
            "NEURON_LOGICAL_NC_CONFIG must be 1 or 2 before enabling fast dropout"
        ) from exc
    if logical_nc_config not in {1, 2}:
        raise ValueError("NEURON_LOGICAL_NC_CONFIG must be 1 or 2 before enabling fast dropout")
    return logical_nc_config


def _padded_rng_elements(total: int, logical_nc_config: int) -> int:
    if total < 0:
        raise ValueError("RNG element count must be non-negative")
    alignment = 128 * logical_nc_config
    return (total + alignment - 1) // alignment * alignment


def _fast_rng_state_shape(logical_nc_config: int) -> tuple[int, int]:
    if logical_nc_config not in {1, 2}:
        raise ValueError("logical NC configuration must be 1 or 2")
    return (128, 6 * logical_nc_config)


def enable_fast_dropout_rng() -> str:
    """Enable AWS's all-lane Trainium2 RNG for compiled native dropout.

    Returns a source label for the selected implementation.  LNC2 always uses
    this port's SPMD backport because the upstream flat-output kernel is LNC1.
    The patch is process-local and must run before ``torch.compile`` captures
    the training graph or ``torch.neuron.manual_seed`` initializes GPSIMD.
    """
    from math import prod

    import torch_neuronx.neuron_dynamo_backend.decompositions as decompositions
    from torch_neuronx.nki_hop import wrap_nki
    from torch_neuronx.python_ops.nki_kernels import rng_state

    logical_nc_config = _logical_nc_config()
    cached_source = getattr(rng_state, "_gpn_star_fast_rng_source", None)
    cached_lnc = getattr(rng_state, "_gpn_star_fast_rng_lnc", None)
    if cached_source is not None:
        if cached_lnc != logical_nc_config:
            raise RuntimeError(
                "fast dropout RNG was already enabled for "
                f"LNC{cached_lnc}, not requested LNC{logical_nc_config}"
            )
        return cached_source

    use_vendored = logical_nc_config == 2
    if not use_vendored:
        try:
            from nkilib.experimental.rng.rng import generate_random_fast
        except ImportError:
            use_vendored = True
        else:
            wrapped_rand = wrap_nki(generate_random_fast)[1]
            wrapped_rand.has_side_effect = True
            rng_state.wrapped_rand = wrapped_rand
            source = "upstream-lnc1"

    from .fast_rng import (
        NUM_LANES,
        get_rng_state_gpsimd_all_lanes,
        get_rng_state_gpsimd_all_lanes_lnc2,
        set_rng_state_gpsimd_all_lanes,
        set_rng_state_gpsimd_all_lanes_lnc2,
    )

    if use_vendored:
        from .fast_rng import (
            generate_random_fast_2d,
            generate_random_fast_2d_lnc2,
            set_rng_state_gpsimd_lnc2,
        )

        # The upstream flat-output kernel relies on an HBM reshape lowering
        # not supported correctly by the validated stack.  Use an explicit
        # physical [128, N/128] buffer and flatten it in the captured graph.
        if logical_nc_config == 2:
            kernel = generate_random_fast_2d_lnc2.enable_core_barrier_checker()
            # ``wrap_nki(kernel)[2]`` sets the HOP launch grid.  Indexing the
            # raw kernel before wrapping loses that grid in this TorchNeuron.
            wrapped_rand_2d = wrap_nki(kernel)[2]
            rng_state.set_rng_state_gpsimd = (
                set_rng_state_gpsimd_lnc2.enable_core_barrier_checker()[2]
            )
            source = "vendored-2d-lnc2"
        else:
            wrapped_rand_2d = wrap_nki(generate_random_fast_2d)[1]
            source = "vendored-2d-lnc1"
        wrapped_rand_2d.has_side_effect = True

        def fast_rand(ref, size, dtype=torch.float32):
            total = prod(size)
            if total == 0:
                return torch.empty(size, dtype=dtype, device=ref.device)
            padded_total = _padded_rng_elements(total, logical_nc_config)
            raw_2d = torch.empty(
                (NUM_LANES, padded_total // NUM_LANES),
                dtype=torch.int32,
                device=ref.device,
            )
            raw = (
                wrapped_rand_2d(raw_2d, padded_total // NUM_LANES).reshape(-1)[:total].reshape(size)
            )
            bits = (raw & 0x7FFFFF) | 0x3F800000
            return (bits.view(dtype=torch.float32) - 1.0).to(dtype=dtype)

        # native_dropout's compiled decomposition imported rand by value, while
        # the eager custom op resolves it from rng_state.  Update both globals.
        rng_state.rand = fast_rand
        decompositions.rand = fast_rand

    if logical_nc_config == 2:
        get_state_kernel = get_rng_state_gpsimd_all_lanes_lnc2.enable_core_barrier_checker()
        set_state_kernel = set_rng_state_gpsimd_all_lanes_lnc2.enable_core_barrier_checker()
    else:
        get_state_kernel = get_rng_state_gpsimd_all_lanes
        set_state_kernel = set_rng_state_gpsimd_all_lanes
    wrapped_get_state = wrap_nki(get_state_kernel)[logical_nc_config]
    wrapped_set_state = wrap_nki(set_state_kernel)[logical_nc_config]
    wrapped_get_state.has_side_effect = True
    wrapped_set_state.has_side_effect = True
    rng_state._gpn_star_fast_rng_get_state = wrapped_get_state
    rng_state._gpn_star_fast_rng_set_state = wrapped_set_state
    rng_state._gpn_star_fast_rng_source = source
    rng_state._gpn_star_fast_rng_lnc = logical_nc_config
    return source


def capture_fast_dropout_rng_state(device: torch.device) -> torch.Tensor:
    """Capture every GPSIMD lane used by the enabled fast-dropout kernel."""
    from torch_neuronx.python_ops.nki_kernels import rng_state

    logical_nc_config = _logical_nc_config()
    if getattr(rng_state, "_gpn_star_fast_rng_lnc", None) != logical_nc_config:
        raise RuntimeError("fast dropout RNG is not enabled for the active LNC mode")
    state = torch.empty(
        _fast_rng_state_shape(logical_nc_config),
        dtype=torch.int32,
        device=device,
    )
    return rng_state._gpn_star_fast_rng_get_state(state)


def restore_fast_dropout_rng_state(state: torch.Tensor, device: torch.device) -> None:
    """Restore every GPSIMD lane used by the enabled fast-dropout kernel."""
    from torch_neuronx.python_ops.nki_kernels import rng_state

    logical_nc_config = _logical_nc_config()
    expected_shape = _fast_rng_state_shape(logical_nc_config)
    if tuple(state.shape) != expected_shape or state.dtype != torch.int32:
        raise ValueError(
            "invalid fast-dropout GPSIMD state: "
            f"expected int32{expected_shape}, got {state.dtype}{tuple(state.shape)}"
        )
    if getattr(rng_state, "_gpn_star_fast_rng_lnc", None) != logical_nc_config:
        raise RuntimeError("fast dropout RNG is not enabled for the active LNC mode")
    device_state = state.to(device=device, dtype=torch.int32)
    rng_state._gpn_star_fast_rng_set_state(device_state)


def set_attention_implementation(
    model: GPNStarForMaskedLM, implementation: str
) -> GPNStarForMaskedLM:
    """Select the exact math-SDPA or shape-aware BMM attention path.

    ``bmm`` preserves GPN-Star's attention and dropout semantics, but exposes
    regular rank-3 matrix multiplies that accelerator compilers can optimize
    more directly than its broadcasted rank-5 SDPA calls.
    """
    if implementation not in {"sdpa", "bmm"}:
        raise ValueError(
            f"unsupported attention implementation {implementation!r}; expected 'sdpa' or 'bmm'"
        )
    model.config.attention_implementation = implementation
    for module in model.modules():
        if hasattr(module, "attention_implementation"):
            module.attention_implementation = implementation
    return model


def _snapshot(model_name: str = MODEL_NAME) -> str:
    if os.path.isdir(model_name):
        return os.path.abspath(model_name)
    from huggingface_hub import snapshot_download

    return snapshot_download(model_name)


def _config(model_name: str = MODEL_NAME):
    """Build the vendored GPNStarConfig from config.json, repairing `phylo_dist_path` to the snapshot's
    bundled `phylo_dist/` dir (the checkpoint records a training-time path that doesn't exist at inference)."""
    path = _snapshot(model_name)
    cfg = GPNStarConfig.from_pretrained(path)
    recorded_phylo_path = cfg.phylo_dist_path
    if recorded_phylo_path and not os.path.isabs(recorded_phylo_path):
        local_recorded_path = os.path.join(path, recorded_phylo_path)
        if os.path.isdir(local_recorded_path):
            cfg.phylo_dist_path = local_recorded_path
    if not cfg.phylo_dist_path or not os.path.isdir(cfg.phylo_dist_path):
        cfg.phylo_dist_path = os.path.join(path, "phylo_dist")
    return cfg, path


def num_species(model_name: str = MODEL_NAME) -> int:
    """N — number of aligned species in the checkpoint's phylogeny (18 for tair10-b18)."""
    path = _snapshot(model_name)
    return int(np.load(os.path.join(path, "phylo_dist", "pairwise.npy")).shape[0])


def load(model_name: str = MODEL_NAME, device="cpu", dtype=torch.float32) -> GPNStarForMaskedLM:
    """Load the FULL GPN-Star (`GPNStarForMaskedLM`) on `device`, fp32, from the VENDORED definition.

    Constructs on the real device (bypassing transformers-5.13 meta-init, which GPN-Star's __init__ can't
    survive) + `load_state_dict`, then ties the one absent `decoder.bias` (standard MLM head)."""
    from safetensors.torch import load_file

    cfg, path = _config(model_name)
    torch.manual_seed(0)  # deterministic pre-load init (weights overwritten)
    model = GPNStarForMaskedLM(cfg).eval().to(dtype)
    missing, unexpected = model.load_state_dict(
        load_file(os.path.join(path, "model.safetensors")), strict=False
    )
    assert missing == ["cls.predictions.decoder.bias"] and not unexpected, (
        f"unexpected weight mismatch: missing={missing} unexpected={unexpected}"
    )
    model.cls.predictions.decoder.bias = model.cls.predictions.bias  # tie the one absent bias
    return model.to(torch.device(device))


def init_random_model(
    model_name: str = MODEL_NAME,
    *,
    phylo_dist_path: str | None = None,
    clade_threshold: float | None = None,
    seed: int = 42,
    device="cpu",
    dtype=torch.float32,
) -> GPNStarForMaskedLM:
    """Initialize GPN-Star from a released config and phylogeny, without loading weights.

    ``model_name`` may be a Hub model id or a local directory containing a
    ``config.json``.  The latter makes resumable training checkpoints
    self-contained.  This follows the upstream scratch-training initialization
    path (``post_init`` / ``_init_weights``), while retaining the transformers-5
    decoder-bias compatibility tie used by :func:`load`.
    """
    cfg, _ = _config(model_name)
    if clade_threshold is not None:
        clade_threshold = float(clade_threshold)
        if not np.isfinite(clade_threshold) or clade_threshold < 0:
            raise ValueError("clade_threshold must be finite and non-negative")
        # Clustering occurs in GPNStarForMaskedLM.__init__, so assign this
        # before model construction rather than patching the model afterward.
        cfg.clade_thres = clade_threshold
    if phylo_dist_path is not None:
        cfg.phylo_dist_path = os.path.abspath(phylo_dist_path)
    if not cfg.phylo_dist_path or not os.path.isdir(cfg.phylo_dist_path):
        raise FileNotFoundError(
            f"phylogenetic-distance directory does not exist: {cfg.phylo_dist_path!r}"
        )
    torch.manual_seed(seed)
    model = GPNStarForMaskedLM(cfg).to(dtype)
    model.cls.predictions.decoder.bias = model.cls.predictions.bias
    return model.to(torch.device(device))


def submodules(model: GPNStarForMaskedLM) -> dict:
    """Named handles to GPN-Star's own building blocks, for composing into new models."""
    return {
        "encoder": model.model,  # GPNStarModel (axial attention + FIRE phylo-bias)
        "transformer": model.model.encoder,  # the axial-attention layer stack
        "target_embedding": model.model.target_embedding,
        "source_embedding": model.model.source_embedding,
        "cls": model.cls,  # masked-LM head
    }


def build_synthetic_msa(
    n_species: int,
    batch_size: int = 1,
    seq_len: int = 64,
    n_targets: int = 1,
    vocab_size: int = 6,
    seed: int = 1234,
):
    """Deterministic, VALID-SHAPED synthetic MSA inputs (correct dtypes/shapes/vocab ranges) for parity.
    Returns (input_ids (B,L,T), source_ids (B,L,N), target_species (B,T))."""
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len, n_targets), generator=g)
    source_ids = torch.randint(0, vocab_size, (batch_size, seq_len, n_species), generator=g)
    target_species = torch.zeros((batch_size, n_targets), dtype=torch.long)
    return input_ids, source_ids, target_species


def freeze(module: torch.nn.Module):
    for p in module.parameters():
        p.requires_grad_(False)
    return module


def unfreeze(module: torch.nn.Module):
    for p in module.parameters():
        p.requires_grad_(True)
    return module
