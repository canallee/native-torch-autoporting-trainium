# Precision pitfalls & source triage

## Precision (R6)
- **Default fp32 for correctness.** bf16 collapses in known spots:
  - evo2: layers 24–25 emit ~1.8e16 activations the final RMSNorm absorbs; in bf16 on Neuron the
    norm collapses to exactly 0. `model.float()` fixes it.
  - FLUX / high-res diffusion: residual/softmax reductions past ~1 MP need fp32 or the image goes gray.
- **Mixed precision is the optimization, not the default.** Once correct in fp32, isolate fp32 to just
  the norm / massive-activation layers and run the rest in bf16 (~2× on the matrix engines, and the
  path to fitting bigger models). Re-validate against the oracle after any precision change.
- **Match the reference's accumulation.** Op-rewrites compute in fp32 then cast back, matching the
  original's fp32 FFT/accumulation (evo2). A head that's slightly off (alphagenome `contact_maps` ~0.4%)
  is usually fp32-accumulation drift — force that head's einsums to fp32 if it matters.
- **⚠️ A definition may force its OWN dtype in `__init__`.** Some models call a `force_dtype()`/`half()` in
  their constructor (evo2 → bf16-except-poles) — so `from_pretrained(..., dtype=torch.float32)` does NOT
  yield fp32. Apply **`.float()` AFTER construction** (or after `load()`), and verify a param's dtype.

## ⚠️ bf16 is not automatically faster — measure the op, do not assume

`torch.autocast` promotes `layer_norm` to **fp32** for numerical stability (its
output dtype is `float32` even with bf16 inputs). The obvious inference is that
this doubles memory traffic on a bandwidth-bound op and forcing bf16 would help.

On Trainium it is the opposite. Measured on a (8, 2548, 512) tensor:

```
layer_norm fp32 in/out   0.320 ms
layer_norm bf16 in/out   0.538 ms     <- SLOWER
layer_norm under autocast 0.492 ms    -> output dtype float32
```

Leave autocast's promotion alone. bf16's ~2× applies to the matrix engines, not
to every op, and a normalization kernel can be better optimized for fp32.

(The real cost in that case was layout, not dtype: the norm's input was a
non-contiguous transposed view and paid 1.59× for strided access. See
`performance_profiling.md` §6 — and note that fix ALSO evaporated end-to-end
under `torch.compile`, which had already handled it.)

## Source triage (R1 / Phase A2)
- **Pick the pure-PyTorch entry point.** HF `transformers` class or a `trust_remote_code` port over the
  CUDA-native original.
  - evo2 → `Taykhoom/Evo2-1B-8K` HF port, NOT `vortex`/TransformerEngine.
  - bacformer → plain `EsmModel` for Stage-1, NOT `faesm` (CUDA flash-attn).
- **Red-flag deps** that can't run on Neuron: `flash-attn`, `transformer_engine`/FP8, `vortex`, `faesm`,
  custom CUDA kernels, `torch.fft`/complex, `sort`/top-k over long sequences.
- **Size → instance:** single NeuronCore for <~1B; `trn2.48xlarge` + tensor/sequence sharding for 40B+.
- **Two-stage models** (bacformer: ESM-2 embed → genome transformer): port/validate each stage separately.

## How to actually MEASURE a precision/parity change

Two metrics that look reasonable will mislead you on a deep residual+LayerNorm
model. Measured on a 72-block genomic CNN (~132M params):

- **Elementwise relative error is unusable.** `|a-b| / |a|` exceeds 1e3 at
  points where cosine is still 0.9999, because post-LayerNorm activations sit
  near zero and the denominator collapses. Compare against the tensor's own
  SCALE instead: `max|a-b| / max|reference|`.
- **Loss-trajectory agreement cannot be a gate.** Perturbing initial weights by
  a relative 1e-6 — roughly 4000× finer than bf16's precision — already makes
  20-step loss curves diverge ~2%. Training is chaotic, so any perturbation
  separates the curves and a "loss curves match within X%" bar is unmeetable
  regardless of whether the device is correct. Compare **gradients** (they
  don't compound across steps) or final weights instead.

A gate that works: `cosine >= 0.99` **AND** `max|a-b| / max|reference| <= 1e-2`.
Both are needed — cosine is invariant to a uniform rescale (a 5%-scaled tensor
still scores exactly 1.000000), and the magnitude check alone is weak on
tensors dominated by one large element.

**Always run a control arm.** When a dtype change "diverges", re-run fp32
against fp32 with a tiny (1e-6) perturbation first. If the control diverges
comparably, you measured the task's sensitivity, not the dtype. In our case
bf16 diverged only ~4× more than a perturbation 4000× smaller — i.e. it was not
amplifying error disproportionately, and single-step gradient cosine
(min 0.993 / mean 0.9985) passed cleanly. So "bf16 is unsafe" was NOT the right
read; the trajectory metric was simply the wrong instrument.

One more trap when the head is zero-initialized (common for a final projection):
an untrained model emits exactly 0, so every parity metric on its output is
degenerate — cosine returns 0 against a zero vector. Perturb the head before
measuring, or you'll conclude the port is broken when it hasn't been exercised.
