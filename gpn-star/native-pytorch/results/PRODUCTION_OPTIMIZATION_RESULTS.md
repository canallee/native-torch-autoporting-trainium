# Performance and resource-safety findings

The mature throughput findings below came from the TAIR10 25M validation run
on one `trn2.3xlarge`. A separate bounded VGP validation record documents the
LNC2/r64 configuration on `trn2.48xlarge`; its probe table is historical
batch-size-1, one-accumulation-step evidence, not a production-throughput
promise. A later coordinate-only r64 production run is retained only as a
diagnostic baseline.

## Bounded VGP LNC2/r64 validation

On 2026-07-31, the 25M VGP configuration passed a fresh-cache one-rank gate and
the historical staged probe ladder `r2 -> r4 -> r8 -> r16 -> r32 -> r64` on one
`trn2.48xlarge`. The initial cold-cache gate identity was
`71956172a7beab5c96165df32350d4dab203f4464bd1202aaf7cc5daa0734a3d`.
It used TorchNeuron `2.11.3.0.1420`, Neuron compiler `2.26.6360`, and cache
`.cache/neuron/gpn-star-vgp-lnc2-fullstate-stack1420-cc2636`.
The validated geometry was LNC2, BF16, sequence length 128, 20 targets, 577
source species, 80 clades at threshold `0.2`, batch size 1 per rank, one
accumulation step, native fused AdamW, and the vendored two-core fast-dropout
NKI kernel.

Each row below is a bounded one-update run with one evaluation batch. Step
elapsed time includes any graph compilation or cache loading and must not be
extrapolated to steady-state training.

| Phase | Ranks / global batch | Step elapsed (s) | Train loss | Eval loss | Cgroup peak (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| fresh-cache gate | 1 / 1 | 432.79 | 2.1145 | 1.6269 | 9.64 |
| r2 | 2 / 2 | 358.54 | 2.1751 | 1.5804 | 9.40 |
| r4 | 4 / 4 | 27.95 | 2.2059 | 1.9503 | 8.81 |
| r8 | 8 / 8 | 28.35 | 2.1621 | 1.8751 | 18.06 |
| r16 | 16 / 16 | 28.61 | 2.1729 | 1.9073 | 33.85 |
| r32 | 32 / 32 | 28.60 | 2.1761 | 2.1318 | 67.19 |
| r64 | 64 / 64 | 33.03 | 2.2222 | 2.1250 | 135.48 |

All runs completed with finite loss and gradient norm, Neuron fallback
execution disabled, and zero cgroup `high`, `max`, OOM, or OOM-kill events.
The cold gate exercised both capture and restore of the full GPSIMD state. The
r64 checkpoint contained all 64 rank files; every fast-dropout state was an
`int32` tensor with shape `(128, 12)`; all words were nonzero, and the two
logical-core halves were distinct.

Live `neuron-ls` inspection during r64 showed 16 of 16 physical Trainium2
devices with four trainer processes apiece: 64 unique ranks on contiguous
logical cores 0 through 63. Thus LNC2/r64 uses every chip on this instance. The
cold gate produced 73 identity-bound NEFF artifacts, and the distributed probes
expanded the validated cache to 101 artifacts without changing the source or
run identity.

These probes validate bounded full-node forward/backward, DDP, checkpoint and
evaluation, plus in-process fast-RNG capture and restore. They are not
throughput or convergence measurements: evaluation used only one batch, the
rank counts consumed different examples, and the first warmup-step learning
rate was zero.

### New-process resume and fixed-source refresh

An explicit LNC2/r2 A/B test then compared two uninterrupted updates with a
new systemd/`torchrun` process restored from the uninterrupted branch's exact
checkpoint 1. The first comparison exposed one bookkeeping mismatch:
TorchNeuron's default Neuron RNG setter also reset the process's CPU Torch
generator. The model, optimizer, scheduler, losses, Neuron RNG, and full
fast-dropout state already matched. `restore_rng_state` was changed to restore
accelerator state first and make the saved host generators authoritative last;
a regression test simulates that TorchNeuron side effect.

The post-fix A/B identity was
`c321494868607853ad7edec53a0f5740da0511a27e7111eb30d363a9524a0da5`.
Its uninterrupted and restarted step 2 matched exactly across 995 tensors and
77,425,868 tensor elements, including all 248 serialized model tensors,
optimizer and scheduler state, progress, and every Python, NumPy, Torch,
Neuron, and `(128, 12)` fast-GPSIMD RNG field on both ranks. Both branches
reported loss `2.232440233230591`, gradient norm `33.10071563720703`, learning
rate `0.0001`, and model SHA-256
`7829d870f518a64e31043d0b93b3aaf620dbe6dcb5527baa299dc6c6b26874a0`.

Because that fix changed an identity-bound source file, the full production
argument vector was gated and probed again on the warm validated cache. The
historical coordinate-only fixed-source identity was
`e52e3e62e499fcabc01084ea6eb62b1941e1e0f6fa3acb4ba6a711344fb680ff`.
Its gate and historical `r2 -> r4 -> r8 -> r16 -> r32 -> r64` ladder reproduced
the finite losses above with zero resource events. The final r64 probe peaked
at 135.62 GiB, wrote 64 valid full-state RNG files, and live inspection again
showed four ranks on each of all 16 devices across logical cores 0 through 63.
The 150,000-update production run was deliberately not started as part of this
validation. It was launched later and completed with the coordinate-only,
auxiliary-disabled dataset at r64, batch size 1, and one accumulation step: a
global batch of 64 and 9.6 million examples over 150,000 updates. That run is
now a diagnostic baseline, not the corrected training recipe. Do not resume its
checkpoint with the conservation-selected dataset or auxiliary objective. The
corrected run requires a fresh output and a fresh gate with eight accumulation
steps, evaluation batch size 2, and eight loss-normalization replicas (global
training batch 512).

## Conservation-corrected weighted-loss geometry

The corrected production geometry reconstructs the original eight-GPU
weighted-loss objective, not merely its global example count. At r64, ranks are
partitioned into eight interleaved rank-modulo-8 groups. Within each group,
eight ranks times eight microbatches times batch size 1 reconstruct the
published per-GPU training batch of 64; eight ranks times evaluation batch size
2 reconstruct per-GPU evaluation batch 16. The eight group ratios are then
equal-weighted, matching the [GPN-Star paper and Supplementary Table
1](https://doi.org/10.1101/2025.09.21.677619) and upstream recipe.

Each multi-rank group performs one small CPU/Gloo scalar-denominator reduction
per optimizer update, and one per evaluated batch; gradient reduction remains
on the native Neuron backend. The selected path keeps denominator reduction
synchronous on the main thread. `--prefetch-train-updates` prepares the next
host accumulation group only. The world-size-1 gate is explicitly supported by
emulating one effective replica. Distributed probes must start at r8 and
proceed through `r8 -> r16 -> r32 -> r64`, because every distributed world size
must be at least 8 and divisible by 8. The corrected one-update probe includes
eight train microbatches and a batch-2 evaluation, potentially including a
second static-shape compile/cache load, so the historical roughly 28–33 second
one-microbatch probe times above are not comparable to steady state.

## Corrected VGP full-node optimization

The corrected B1/A8 LNC2/r64 production run was stopped with checkpoint 25,000
complete (the last logged update was 28,000) while the runtime path was
optimized. The original rate below aggregates 22 clean 1,000-update production
windows. Every short-run rate uses the same updates 11–100 and excludes the
compile-heavy first update:

| Recipe | Updates/s | Seconds/update | Examples/s | Pure 150k projection |
| --- | ---: | ---: | ---: | ---: |
| Original production | 0.608668 | 1.642933 | 311.638 | 68.456 h |
| Batched scalar synchronization | 0.631261 | 1.584132 | 323.205 | 66.005 h |
| Host update prefetch v1 | 0.655797 | 1.524862 | 335.768 | 63.536 h |
| v5: shared source projection + fused column K/V | 0.924046 | 1.082198 | 473.111 | 45.092 h |
| v10: bounded chunked source lookup | 0.906089 | 1.103645 | 463.917 | 45.985 h |
| v11: batched deferred-loss fences | 0.927470 | 1.078202 | 474.865 | 44.925 h |
| v12: fused row Q/K | 0.945162 | 1.058019 | 483.923 | 44.084 h |
| v13: tiny source groups | 0.930505 | 1.074685 | 476.418 | 44.779 h |
| v14: explicit O2 control | 0.969251 | 1.031724 | 496.257 | 42.989 h |
| v21: late control | 0.964758 | 1.036529 | 493.956 | 43.189 h |
| v22: all-QKV packing (rejected) | 0.898795 | 1.112601 | 460.183 | 46.358 h |
| v23: pooled-lookup packing (rejected) | 0.664595 | 1.504676 | 340.273 | 62.695 h |
| v24: structural layer norms | 0.981218 | 1.019142 | 502.384 | 42.464 h |
| v25: structural per-layer FIRE | 1.018799 | 0.981548 | 521.625 | 40.898 h |
| v26: structural per-layer biases | 1.066390 | 0.937743 | 545.992 | 39.073 h |
| v27: optimizer-group split | 1.104578 | 0.905323 | 565.544 | 37.722 h |
| v29: structural per-layer no-decay bank | 1.163419 | 0.859535 | 595.671 | 35.814 h |
| **v31 selected: encoder FIRE bank** | **1.178413** | **0.848599** | **603.348** | **35.358 h** |

V31 improves throughput by 93.610% over original production (`0.608668`) and
1.288803% over v29. The matched v29/v31 mature intervals at steps 20--100 all
favor v31; their paired geometric-mean gain is 1.288416%, with a one-sided 95%
lower bound of 0.993252%. Its pure-update projection saves 33.098 hours versus
original production and 0.456 hours versus v29. Periodic evaluation and
checkpoint overhead are excluded.

The selected stack keeps B1/A8, cached phylogeny tables, equal-size grouped
source pooling with one shared projection, compiled SDPA, structural per-layer
column K/V and row Q/K projections, structural layer norms, structural FIRE
parameters, structural layer biases, structural per-layer no-decay banks, and
one encoder-level bank containing only the eight tiny FIRE rows. It also keeps
foreach gradient clipping with required DDP bucket views and one validated
bucket, FP32 gradient reduction, deferred loss materialization, legacy host
batches, fused AdamW, and the vendored fast-dropout RNG. It prefetches one
complete accumulation group with one host thread per rank, requires
`--num-workers 0`, and keeps loss-denominator reduction synchronous. The v31
gate identity is
`e953de98cb91362eb0e4a44cbe8a4049584b7452e6c54834a06f5c4804d73095`.
Its matched 100-update r64 run completed with a 128,366,383,104-byte
(119.550510 GiB) cgroup peak and zero cgroup `high`, `max`, OOM, or OOM-kill
events. The r64 probe reproduced loss `2.247331787138819` and gradient norm
`30.495960235595703` with all 85 trainable roots in one DDP bucket.

V31 changes parameter storage as well as identity-bound graph and runtime
fields. It must start from a fresh initialization, output directory, gate, and
probe; no checkpoint-resume compatibility is claimed for this structural
recipe. The earlier host-prefetch-only r8 new-process A/B remains evidence for
the earlier graph only.

Increasing per-rank batch remained unfavorable under the optimized stack:
B2/A4 reached only 0.154373 updates/s after compiler expansion in attention
pooling and gather, while B4/A2 reached 0.765676 updates/s. Other rejected
variants include compact host batches (0.854088 updates/s versus the 0.857588
legacy-host v4 control), one-thread-per-core plus NUMA placement (0.892038
versus v5's 0.924046), and prefetched denominator reduction (0.923816, no gain
over v5). BF16 DDP reduction was not selected because it changes training math;
cross-layer K/V fusion lacked an accepted steady-state result. O3 reached
0.965426 updates/s versus the v14 O2 control's 0.969251 and was not selected.
Flattening
all 531 non-singleton source species into one lookup failed compilation with
`NCC_IBTN020` (`convertAccessPattern`: step out of int16 range). V10's bounded
replacement compiled but lost to grouped pooling, v11 lost to v12, and v13's
tiny groups also lost to v12. The corrected fused packed-dropout NKI candidate
failed its five-minute hardware materialization gate. A cross-layer FIRE plus
no-decay bank reduced the root count further but was rejected after more than
42 minutes in the compiler: it caused 8.3 times as many scheduled instructions
and 22.2 times as many retained dependencies as the FIRE-only design. The
FIRE-only encoder bank avoided that pathology and became v31.

## Validated one-chip training geometry

- Trainium2 LNC1, eight ranks;
- BF16, sequence length 256, 20 targets;
- batch 4 per rank, eight accumulated microbatches, global batch 256;
- one 128 MiB DDP bucket;
- native fused AdamW;
- scalar gradient clipping;
- one full static compiled graph;
- all-lane Trainium2 dropout RNG.

The mature compute benchmark averaged 4.693 seconds per global update before
clipping (54.55 examples/s). A real-data window over steps 2–100 averaged
4.974 seconds per update (51.47 examples/s), projecting to about 69.1 training
hours for 50,000 updates before periodic evaluation/checkpoint overhead. The
completed run reproduced the published broad TAIR10 variant-effect performance
closely.

These numbers must not be extrapolated to VGP. VGP has 577 source species and,
at threshold `0.2`, 80 clades. That activates wider source-pooling paths and
changes graph size, HBM, compile memory, I/O, and throughput.

## Major speed findings

1. Non-CUDA SDP context managers caused graph breaks on Neuron. Avoiding those
   irrelevant contexts produced one full graph.
2. The installed NKI 0.4 dropout path generated 128 lanes of random values but
   retained only one. Dropout accounted for about 92% of the early compiled
   forward. The Apache-2.0 all-lane backport in `fast_rng.py` removed that
   bottleneck.
3. Native DDP initially rebuilt gradients into several buckets without useful
   NCCL-style overlap. A 128 MiB cap holds the approximately 98.310 MiB gradient
   payload in one bucket.
4. Fused AdamW reduced optimizer time from roughly 0.45 seconds to single-digit
   milliseconds in the measured geometry.
5. SDPA remains selected. BMM has no accepted matched full-node throughput A/B,
   so no relative-speed conclusion is claimed.
6. LNC1 batch 8 per rank was not safe on the tested chip because sibling
   logical cores share a 24 GiB HBM bank. Batch 4 was the measured safe shape.

The VGP gate may select a smaller batch. Preserve global batch intentionally
with gradient accumulation only after a safe per-rank shape is known.

## Confirmed host OOM

On 2026-07-22, two concurrent `walrus_driver` compiler processes used
approximately 41.4 and 78.3 GiB RSS—about 119.7 GiB together—on a 124 GiB
host with no swap. The kernel killed one. This is direct evidence that a cold
multi-rank compiler stampede can exhaust host memory even when the steady-state
model is small.

A separate 2026-07-26 freeze was not conclusively an OOM: the last surviving
sysstat sample still showed about 118 GiB available, while reboot logs showed
filesystem recovery. A cold eight-rank launch occurred near the failure, so
serial cold compilation remains the leading preventable risk, not a proven
cause of that incident.

## Required controls

- one-rank cold compile gate;
- per-user whole-job lock (or a scheduler-provided shared lock);
- cgroup `MemoryHigh`, `MemoryMax`, zero swap, and group OOM kill;
- watchdog sampling at short intervals with durable JSONL heartbeats;
- minimum host-memory and disk headroom before launch;
- refusal to launch while another compiler is active;
- bounded rank-concurrency probes;
- strict no-fallback execution;
- atomic checkpoints and gate markers;
- durable, fsynced resource-heartbeat logs;
- explicit per-rank Neuron core placement;
- persistent but fingerprint-bound compile cache.

The safe launcher exposes cgroup thresholds as environment overrides because a
larger node has different host memory. Raising them without a one-rank compile
measurement defeats the purpose of the guard.
