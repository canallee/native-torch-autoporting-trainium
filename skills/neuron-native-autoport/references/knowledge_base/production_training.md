# Scaling a correct Neuron port to production training

A one-core inference/backprop parity port proves that the model lowers. It does not prove that a
multi-chip training job is fast, stable, scientifically equivalent, or safe to cold-compile. This
guide covers the second stage: turning a correct native-PyTorch port into a measured production
training path.

The examples come from optimizing a 25M-parameter GPN-Star model on a full trn2.48xlarge. Treat the
numbers as evidence for the method, not universal performance claims: alignment width, clade count,
sequence length, target count, batch geometry, compiler version, and precision all change the graph.

## 1. Freeze semantics before optimizing

Write down the training identity before changing code:

- data and coordinate revision;
- model initialization and state-dict layout;
- per-rank batch, accumulation, world size, and global batch;
- weighted-loss normalization and replica grouping;
- stochastic masking, flipping, and dropout;
- optimizer, schedule, clipping, precision, and collective dtype;
- static input shapes and evaluation cadence.

A faster run with a different global batch, loss denominator, or RNG policy is not an A/B. Keep a
machine-readable identity in checkpoints and refuse mismatched resume. Structural packing changes
parameter storage; label it fresh-initialization-only unless an explicit converter is tested.

## 2. Eliminate data-dependent tensor shapes

Masked and weighted objectives often filter active tokens:

    active = labels != ignore_index
    loss = cross_entropy(logits[active], labels[active], reduction="none")

The active count changes every step, so a compiler sees a changing tensor length. On Neuron this can
cause repeated compilation or a large dynamic-validation allocation inside a loss kernel.

Keep the full shape:

    active = labels != ignore_index
    safe_labels = labels.masked_fill(~active, 0)
    safe_weights = weights.masked_fill(~active, 0)
    log_probs = logits.float().log_softmax(-1)
    token_loss = -log_probs.gather(-1, safe_labels[..., None]).squeeze(-1)
    denominator = safe_weights.sum()
    denominator = denominator + denominator.eq(0).to(denominator.dtype)
    loss = (token_loss * safe_weights).sum() / denominator

Validate loss and logits gradients against the filtered CPU expression over randomized masks,
including an all-empty microbatch. If normalization spans accumulation steps or logical replicas,
reduce the denominator according to the original objective rather than averaging per-rank ratios.

## 3. Compile the program you ship

A CUDA-only context manager can graph-break a non-CUDA backend even when its enclosed operation is
supported. Enter CUDA SDP selection only for CUDA; call SDPA directly on Neuron.

Check graph-count/counter evidence rather than assuming torch.compile captured the full step. Profile
the compiled end-to-end program after full warmup. An eager microbenchmark win is not a production
win if the compiler already performs the transformation.

Cold compilation is a host-memory workload. Gate one rank first, bind the gate to code/config/compiler
and input geometry, then climb a bounded world-size ladder. Never start a cold full-node compiler
stampede merely because steady-state HBM fits.

## 4. Audit stochastic kernels, including lane utilization

A function named fast RNG may still waste most of the hardware. In one validated NKI 0.4 path, the
kernel generated 128 independent GPSIMD lanes and copied only lane zero; dropout dominated the early
compiled forward. An all-lane implementation removed that bottleneck.

For a custom RNG path:

- inspect generated/written lanes, not just the API name;
- prove output statistics and independence;
- feature-detect SDK versions instead of assuming one implementation;
- enable the patch before graph capture and RNG initialization;
- record that the seeded bitstream changes even when the distribution does not;
- save and restore every lane used by each logical-core configuration;
- test LNC1 and LNC2 separately, including SPMD write ownership and barriers;
- preserve third-party copyright, license, and exact source commit.

Do not infer correctness from similar loss curves. Test deterministic state capture/restore in a new
process and distribution properties independently.

## 5. Treat BF16 compute and collective precision separately

BF16 can accelerate matrix-heavy compute, but it is not a universal 2x speedup. Non-matmul work,
launch overhead, reductions, input preparation, and collectives may dominate. Some normalization
operations can even be slower when forcibly cast.

Select parameter/compute precision and DDP reduction dtype independently. Keep FP32 reduction unless a
matched convergence and throughput experiment justifies BF16 collectives. Record autocast policy and
optimizer-state precision in the run identity.

## 6. Measure DDP buckets rather than importing NCCL folklore

Neuron DDP does not necessarily benefit from many small buckets or NCCL-style overlap. Inspect the
active dense-gradient payload and actual bucket roots.

For the 25M GPN-Star case, about 98 MiB of gradients fit in one 128 MiB bucket. One bucket plus
gradient_as_bucket_view avoided rebuilding gradients across several buckets. This is shape-specific,
not a universal 128 MiB rule.

If clipping through bucket roots:

1. verify every gradient is a view of a compatible flat root;
2. sort intervals and prove there are no gaps or overlaps;
3. prove distinct roots do not alias;
4. compute the norm from the intended tensors;
5. scale each complete root once;
6. fail closed when required coverage is unavailable.

Log bucket count, gradient count, element count, and whether root scaling is active. Do not assert
only that a flag was requested.

## 7. Optimize the whole update

After synchronization and warmup, separately price:

- data preparation and host-to-device staging;
- forward/backward;
- loss/finite-value materialization;
- DDP collectives;
- clipping;
- optimizer;
- evaluation/checkpoint fences.

Fused AdamW changed measured optimizer cost from roughly 0.45 seconds to single-digit milliseconds in
one GPN-Star geometry. That finding was real because it survived synchronized end-to-end timing; do
not generalize it without measuring.

Host prefetch can overlap preparation of one complete accumulation group. Keep the queue bounded and
make thread/process ownership explicit. Deferred loss materialization removes per-update host fences,
but NaN checking must occur before evaluation, checkpoint writes, and final success.

## 8. Bigger per-rank batches can be slower

Accelerator utilization is not monotonic in batch size when attention, gathers, or compiler expansion
change the graph. In one matched campaign:

| geometry | updates/s | outcome |
| --- | ---: | --- |
| B1/A8 | 1.178413 | selected |
| B2/A4 | 0.154373 | compiler expansion in attention/gather |
| B4/A2 | 0.765676 | safe but slower |

Preserve global batch with accumulation only after finding a safe and fast per-rank shape. On shared
HBM banks, test sibling logical cores together rather than extrapolating from one rank.

## 9. Structural fusion has a compatibility cost

Functional fusion preserves parameter keys but may leave compiler-visible parameter/root overhead.
Structural packing can reduce roots and dispatches, but it changes initialization ownership,
state-dict keys, optimizer grouping, checkpoint compatibility, and sometimes compiler dependency
structure.

For every structural candidate, test:

- output and input/parameter gradients versus the baseline;
- FP32 and BF16;
- initialization RNG order and parameter statistics;
- parameter/root counts;
- state-dict keys and nonpersistent buffers;
- optimizer decay/no-decay membership;
- compiler scheduled instructions and retained dependencies;
- matched end-to-end throughput.

Fewer roots are not automatically better. A cross-layer FIRE plus no-decay bank reduced roots but
caused 8.3x scheduled instructions and 22.2x retained dependencies, so it was rejected.

## 10. Preserve negative evidence

Keep a table of every candidate, stack, geometry, timing interval, and rejection reason. Expensive
failures are part of the result.

Examples from one campaign:

- O3 did not beat O2;
- BF16 DDP reduction was rejected on semantics grounds;
- fully flattening 531 species exceeded compiler int16 access-pattern limits;
- all-QKV and pooled-lookup packing regressed;
- a packed-dropout kernel failed hardware materialization;
- a larger cross-layer parameter bank exploded compiler dependencies.

An agent without this record will rediscover the same dead ends.

## 11. Use a falsifiable matched A/B protocol

For each candidate:

1. same box, session, data, graph identity, world size, and cache state;
2. full-model warmup before timing;
3. synchronized boundaries where attribution is needed;
4. exclude or separately report cold compile, evaluation, and checkpoint time;
5. compare the same mature update interval;
6. assert the candidate is actually active and absent in the control;
7. log compiler/resource events and peak cgroup memory;
8. retain the control code and exact command;
9. revert candidates that do not improve shipped end-to-end throughput.

The GPN-Star campaign improved matched mature throughput from 0.608668 to 1.178413 updates/s
(+93.610%; 311.638 to 603.348 examples/s) on VGP577, LNC2/r64, BF16, B1/A8, global batch 512.
This number is useful because the geometry and exclusions are explicit. It is not a claim about
another alignment or model tier.

## 12. Production readiness checklist

Before a full run:

- CPU baseline-versus-optimized loss/output/gradient gates pass;
- released-checkpoint baseline still loads when the optimized profile is disabled;
- one-rank cold compile gate passes for the exact full-run arguments;
- bounded distributed probes pass through the intended world size;
- topology and LNC mode agree across runtime/compiler/device inventory;
- compile cache is fingerprint-bound;
- no overlapping compiler process exists;
- finite cgroup memory and disk guards are active;
- RNG state is complete for the selected LNC mode;
- DDP bucket/root telemetry matches expectation;
- no unchecked loss is allowed into a checkpoint;
- checkpoint compatibility is stated explicitly;
- throughput reporting names warmup, exclusions, and software versions.

A correct port is the starting point. A production training port is a separate, evidence-backed
deliverable.
