# Production training at scale on native eager — the 64-rank chapter

Everything in `performance_profiling.md` was learned on 1-4 cores. This chapter is what
changed when the same kind of model went to **production training: trn2.48xlarge, 64 ranks
(LNC=2, 4 ranks/device), batch 12, days-long runs**. Source campaign: a 447-taxon
phylogenetic CTMC model (RCE conv backbone + a ~450-stage log-space tree recursion as the
loss), Beta-3 native eager, torch 2.12.1 / torch-neuronx 2.12.3.0.1636 / neuronx-cc
2.27.2878.0. Over five days: **20,000 → 142,000 positions/sec (7.1x)** on unchanged math.
Every number below was measured there; where a lever FAILED, that is recorded too, because
the failures are where the next person loses a day.

---

## 1. The cost model: count ops, not FLOPs

Native eager dispatches one NEFF per aten op at a roughly **flat ~0.3 ms/op** — nearly
independent of tensor size at small-model shapes. Our forward was **11,889 ops**, so the
loss (many small ops) was 48% of the step while the FLOP-heavy backbone was 5%. Predict
step time as `ops x 0.3ms`, not from FLOPs; it was accurate within ~20% for us.

Two corollaries that broke "obvious" optimizations:

- **Batch scaling dies.** Per-op cost is NOT flat once tensors get big: doubling batch
  6→12 under eager took the loss forward 7.1→17.2 s and *net throughput fell* (20,902 →
  6,940 pos/s). Batch scaling only became a win **after** the op count collapsed (kernels).
- **`torch.compile` of the big graph can be slower than eager.** 11x slower here
  (36.7 vs 3.30 s forward) even after it lowered. Compile is not the default answer for a
  dispatch-bound model; fewer-launches-by-construction (below) is.

**Host dispatch contention is superlinear in rank count.** The same kernel sequence,
single-process vs concurrent: 1 proc 2.54 s → 8 procs 4.28 → 16 procs 6.30 → 32 procs
7.98 s. Treat any isolated probe as a **ratio, never an absolute**: a "0.6 s" CPU stage
measured alone ran at 2.87 s inside the 64-rank step (~5x). Budget from measurements taken
at the deployment rank count or don't budget at all.

## 2. The levers, ranked by measured payoff

| lever | effect | notes |
|---|---|---|
| **Hand-written NKI kernels** for the hot inner op | 17x per call; step 19.2→5.5 s | The only thing that beat dispatch. One launch replaces hundreds of aten ops. See §3. |
| **Batch ↑ after kernels** | 2x positions/step | Only viable once kernels freed HBM (20→10.4 GB/rank) and removed the per-op wall. |
| **Bake frozen parametrizations** | 5,173→977 dispatches/fwd | `torch.nn.utils.parametrize` reconstructs weights in-graph EVERY forward; for a frozen module, materialize once into plain tensors. Bit-identical. |
| **Cache derived constant tensors** (device+dtype keyed dict) | fwd dispatches 9,295→5,173 | Anything rebuilt per-forward from constants (index maps, exchange matrices) is pure dispatch waste. |
| **Replace host-fallback reductions with packed-key `amin`** | 0.6 s/step back | `aten::argmin.out` has no device kernel. `key = position*K + slot; amin; remainder` reproduces first-occurrence argmin exactly in int32. |
| **Move pure preprocessing into a prefetch DataLoader worker** | +54% (7.4→4.7 s/step) | ONLY with overlap — see §4. Synchronous CPU offload of the same work was a wash (the 5x contention trap). |
| torch.compile (whole or sub-graph) | **negative** | 11x slower; also see error_codes on silent cache-limit fallback. |
| bf16 | dead end here | fp32 throughout; see `precision_and_triage.md`. |

## 3. NKI kernels: when and the dialect potholes

When a single logical op (here: one tree-recursion stage) expands to hundreds of aten
dispatches, an `@nki.jit` kernel is within a day's reach and is the real fix. Numerics can
be developed entirely on CPU with `nki.simulate(kernel)(numpy_args)`; dispatch on device
via `wrap_nki(kernel)[(lnc,)]`. Validated here: forward 2e-6 rel, hand-derived adjoint
backward 1.6e-4 rel vs fp64 CPU, then bit-stable for days at 64 ranks (it also eliminated
a slow eager-only step-time drift we never root-caused).

Dialect rules that each cost a compile-debug round:

- Layout is the whole game: **entry-major `[16, T, F]` tiles of `[128, F]`**, not
  `[128, small]` tiles (1/128 engine use + unrolled-loop code blob overflow).
- No list comprehensions in the kernel body; no `math.*` / `float()` calls (pass
  precomputed tuples as hyperparameters).
- `nl.where` needs a tensor `x`; there is no `nl.concatenate`; no `nl.divide` on hardware
  (use `nl.reciprocal`); dict with tuple keys = "multi-dimensional access" error (nest lists).
- `affine_range` is fully unrolled — size loops accordingly.
- Materialize kernel outputs with a **2-D transpose + `.contiguous()`** before any
  slice/reshape: fused transpose-view prologues hit `NCC_INLA001` on some shapes.
- N distinct input shapes ⇒ N NEFFs per kernel. Set a shared `TORCH_NEURONX_NEFF_CACHE_DIR`
  so restarts are cheap (~2-7 min for 64 ranks warm, vs full recompile).

## 4. DataLoader workers on a many-rank box

The received wisdom "workers OOM the host" needs numbers: 4 workers x 64 ranks = 256
processes did OOM (43.8 GB/proc). **1 worker/rank = 64 processes was fine** (~11 GB each,
2 TB host) and bought +54% by hiding a 2.9 s CPU collate behind compute
(`prefetch_factor=2` default; add `persistent_workers=True` so epoch boundaries don't
re-fork).

**`--shm-size` is mandatory.** Worker→main batch transfer goes through `/dev/shm`;
Docker's default is 64 MB and every rank dies instantly with
`unable to allocate shared memory ... No space left on device`. We run `--shm-size=32g`.
This single line is the difference between "workers are impossible" and +54%.

And the order matters: **offload without overlap is a wash.** The identical CPU collate
at `num_workers=0` moved 2.2 s from the forward into a 2.9 s synchronous data stage —
net zero. Measure the overlapped configuration, not the offload alone.

## 5. Multi-rank pathologies (none of these exist below 4 ranks)

- **Process-group sizes are constrained**: 1/2/4/8/16/multiples-of-32 only. A 60/4 split
  of a 64-core box is impossible; plan splits around this before promising them.
- **A numerically-exact refactor can be a scale-dependent crash.** Sharing two long-lived
  tensors across ~40 kernels: exact on CPU, exact at 1 rank, deterministic
  `NRT_EXEC_HW_ERR_DMA_ABORT` (1203) at ≥2 ranks/device. `NEURON_RT_DBG_ZEROCOPY=0`
  (which torch-neuronx silently setdefaults to 1) rescued exactly 2 ranks, nothing more.
  No user-level mitigation found; the refactor was abandoned. Full bisect in our report.
- **Rank-0-only work inside the training loop desyncs collectives.** Mid-run validation on
  rank 0 (others waiting at a barrier) produced the same NRT 1203 abort at the epoch
  boundary, wedging the job in a relaunch loop. Safe pattern: do rank-0 validation at
  **process start** (before steady-state collectives), and get per-epoch cadence by
  setting max-steps to one epoch so the run **exits cleanly and relaunches** (~10 min on a
  warm NEFF cache; weights-only resume measured indistinguishable in loss).
- **Timeout plumbing interacts.** `NEURON_RT_EXEC_TIMEOUT` (default 300 s) bounds how long
  waiting ranks survive rank-0 work; but a long exec timeout also delays crash detection
  past your watchdog's fast-failure window. We run 600 s and a watchdog whose
  fast-failure threshold exceeds it.
- `CCOM WARN Timeout waiting for RX` lines during rank-0-only phases are benign wait
  chatter, not the failure.

## 6. Validation doctrine: the gate is the deployment configuration

Three changes passed every cheap gate and failed the real one:

| change | CPU exact | 1-rank device exact | production |
|---|---|---|---|
| shared-tensor refactor | ✅ fp64-elementwise | ✅ full training path | 💥 DMA abort at ≥4 ranks |
| chunk padding | ✅ bit-exact | — | ❌ loss 3x wrong on device |
| compiled loss graph | ✅ branches bit-identical | — | ❌ returns ~1/4 the correct value, **no error**, reproducible to 4 decimals |

So: (1) CPU fp64 value+grad, (2) device value at production shapes, (3) **an 8-step run at
the production rank count / ranks-per-device on the real entry point** — and only then
touch the production config. A smooth, reproducible, decreasing loss curve is **not**
evidence of correctness; we trained on the wrong loss for two days. Diff every compiled or
device result against eager/CPU as standing policy, and keep the harness for it (an
env-gated both-ways compare inside the real step) in the tree.

One subtlety for A/Bs on a training run: if the input pipeline has stochastic augmentation
seeded per process, cross-launch step-matched loss identity is NOT a valid correctness
gate — matched losses come only from matched RNG streams. Use a single-process both-ways
compare, or disable augmentation for the check.

## 7. Long-run ops that saved the campaign more than once

- **Watchdog + known-good reset.** A supervisor loop that relaunches on exit, counts new
  steps per attempt, and after 2 fast failures rewrites the launch env to the last proven
  config. Every experimental flag must have a known-good value in that reset table —
  including the ones you added yesterday.
- **Checkpoints and code snapshots on a non-DeleteOnTermination volume.** The root disk
  dies with the instance/capacity block. We nearly lost a week of uncommitted working-tree
  optimizations that existed only on the root disk; a 25 MB `cp -a` snapshot to the
  persistent volume is the whole insurance premium.
- **wandb drops backdated steps silently.** After any relaunch (or probe run that logged
  ahead), `log(..., step=global_step)` with a step behind wandb's counter is discarded
  with only a WARN. Log irregular events (validation) **without** `step=` and carry the
  real step in the payload.
- `optimizer.step()` after `load_state_dict()` can be 23-57x slower (see the optstate
  report); `AdamW(foreach=True)` measured 31x slower than `foreach=False` on this stack.
  Both are silent; time `opt.step()` explicitly once per campaign.
