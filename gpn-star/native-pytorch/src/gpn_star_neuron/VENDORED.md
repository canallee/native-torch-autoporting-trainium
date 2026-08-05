# Vendored source

`modeling.py` is GPN-Star's model definition, vendored from the `gpn` package's
`gpn/star/model.py` ([songlab-cal/gpn](https://github.com/songlab-cal/gpn), MIT) — the
`GPNStarConfig` + `GPNStarModel` (phylogeny-aware axial-attention MSA encoder) + `GPNStarForMaskedLM`
(masked-LM head). It is self-contained: needs only transformers + networkx (+ torch/numpy), so vendoring
it drops the `gpn`-package dependency for the port. The changes from upstream are documented below.

## Encoder / MLM-head patches: none
The active path (row self-attention + column/cross attention, FIRE relative-position/phylo bias, RoFormer
rotary, MLM head) is plain matmul / softmax / linear — it lowers cleanly on Neuron for both **inference and
backprop** (verified: logits cosine 1.000000, all 240 param gradients match CPU on the Trainium core).

## Static weighted-loss adaptation (inline in `modeling.py`)
- Upstream filters ignored MLM tokens with boolean indexing before weighted cross-entropy. The stochastic
  mask count therefore creates a different data-dependent tensor length on each step. On native Trainium
  this caused repeated compilation and made larger batches exceed HBM inside the cross-entropy kernel's
  own dynamic validation.
- The port keeps full static tensors, zeros excluded token weights, and computes the identical hard-label
  cross-entropy as `log_softmax` plus `gather` (and the standard probability-weighted form for soft
  targets). Randomized CPU loss/gradient parity is within FP32 rounding; the published `loss_weight`
  training path no longer recompiles when the mask count changes.

## Head compat shim (1, inline in `modeling.py`)
- **`GPNStarForMaskedLM._tied_weights_keys` list → `{}`** (`NEURON PATCH`). transformers 4.x used a LIST;
  5.x `post_init`/`get_expanded_tied_weights_keys` expects a DICT (a list raises `'list' object has no
  attribute 'keys'`). The checkpoint stores `cls.predictions.decoder.weight`; only `decoder.bias` is absent
  and is tied to `cls.predictions.bias` by the loader. No architecture/math change.

## Load-time shim (in `__init__.load`, not a source edit)
- **Construct on the real device + `load_state_dict`**, not `from_pretrained`. GPN-Star's `__init__` does
  real tensor work (loads `phylo_dist/` numpy, clusters clades via networkx, `.item()`/`.max()`), but
  transformers 5.13 builds every `from_pretrained` model under `torch.device("meta")` → `Tensor.item()
  cannot be called on meta tensors`. Direct construction avoids the meta context. See the custom loader in `__init__.py` and `../../README.md`.

Use the validated environment described in `../../README.md`.

## Trainium2 all-lane RNG backport (`fast_rng.py`)

`fast_rng.py` vendors AWS Neuron's Apache-2.0 `generate_random_fast` kernel from
[`aws-neuron/nki-library`](https://github.com/aws-neuron/nki-library/blob/f6db353a2cc5b10f355ab5f36725e65034aab527/src/nkilib_src/nkilib/experimental/rng/rng.py).
The validated installed library implementation generates 128 GPSIMD lanes but
retains only lane zero; the upstream kernel derives independent per-lane states
and consumes every lane. The port uses the installed upstream kernel
automatically for LNC1 once a package provides it, and otherwise selects this
process-local backport only when explicitly requested by the trainer. The
backport uses an explicit physical `[128, N/128]` HBM output instead of
upstream's reshaped flat HBM view.

Under LNC2, the wrapper pads to a multiple of 256 elements and launches a
two-program SPMD kernel. Each physical core seeds 128 distinct streams, writes a
disjoint half of shared HBM, and meets at a core barrier before return. The
process-local patch also replaces the installed LNC1-only seed kernel before
Neuron runtime initialization. Checkpoints capture and restore all 256 GPSIMD
lane states per rank in a physical `[128, 12]` tensor. The copyright and
Apache-2.0 notice are retained in the source file.
