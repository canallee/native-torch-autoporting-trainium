# Measuring performance on Neuron — how to not fool yourself

Everything here was learned by getting it wrong first, on a 132M-param genomic
model (72-block conv/FFN body, RCE-parametrized weights) trained on
`trn2.3xlarge`. Over one optimization campaign, **four measurement bugs produced
confident, wrong conclusions, against three real findings**. Two of those wrong
conclusions were acted on before being caught.

The common thread: every one of them **failed as success**. None raised. A wrong
flag errors loudly and costs minutes; a profiler that silently mis-attributes
costs days of work aimed at the wrong thing.

---

## 1. Synchronize, or every number is fiction

Neuron executes **asynchronously**. Dispatching an op queues it and returns. A
naive timer therefore reports ~0 for everything until the first line that forces
a sync, which then absorbs the entire step.

```python
import torch_neuronx
torch_neuronx.synchronize()          # at EVERY phase boundary being timed
```

Symptoms of having got this wrong — all observed, all initially believed:

| stale claim | reality once synchronized |
|---|---|
| `optimizer.step()` = 74% of step | 0.4% |
| DDP all-reduce = ~90% of step | not material |

Both figures survived in code comments for weeks and shaped real decisions. If a
profile says the optimizer or the all-reduce dominates a compute-heavy model,
suspect the timer before believing it.

Note the cost of syncing: it removes overlap a real step gets for free, so summed
phases exceed wall-clock. **Report both** and read proportions, not absolutes.

---

## 2. Warm the WHOLE model before timing anything

A per-block warmup iteration is not enough. Process-level one-time costs —
first-ever lowering of an op, HBM pool growth, runtime init — land entirely on
**whichever blocks execute first**, and blocks are normally visited in model
order.

This manufactured a completely false, and very persuasive, finding:

```
              (per-block warmup only)      (full warmup pass)
conv d=1              4.7 TFLOP/s                46.3 TFLOP/s
conv d=2              2.5 TFLOP/s                25.0 TFLOP/s
conv d=4..32        23-26 TFLOP/s              24-27 TFLOP/s
```

Read left-hand column: "dilation 1 and 2 are pathologically slow, 10.3× spread."
It is entirely an artifact — those are simply the first two convolutions
profiled. The same artifact reported convolutions as **3.3× less efficient than
the model's feedforward layers**, which became the justification for a planned
custom-kernel effort. Warmed properly the gap is ~30 vs ~34 TFLOP/s: no gap at
all.

**Fix:** run a full forward/backward pass over every block before timing any of
them, and record per-block input shapes during that pass.

**The tell:** an untouched op type changing between runs. `FeedforwardNetwork`
read 33.1 then 13.2 TFLOP/s across two runs of unmodified code. A 2.5× swing in
code you did not touch is not a discovery, it is a broken instrument. Keep an
unmodified op type in every profile as a control.

---

## 3. Bucketing by training phase hides costs inside buckets

Synchronized, warmed attribution of a step gave:

```
forward + backward   97.5%
data loading          1.0%
optimizer             0.4%
```

True, reproducible, and nearly useless. It says "it's compute" and stops. Hidden
*inside* `forward` was a weight-reconstruction step costing **22.9% of the entire
step** — invisible because it lives in the largest bucket.

Two rounds of optimization work went after convolutions and LayerNorm before
anyone looked inside `forward`.

**Fix:** once a bucket dominates, decompose *it*, cumulatively:

```
transpose in        0.006 ms    0.2%
+ conv (the GEMM)   1.307 ms   46.4%
+ f * silu(g)       0.287 ms   10.2%
+ layer_norm        0.991 ms   35.2%     <-- zero FLOPs
+ residual          0.238 ms    8.4%
```

Difference consecutive rows to price each op. Use **min over repeats, not mean** —
differencing turns noise into negative costs (a mean-based first pass produced
negative deltas and >100% cumulative shares).

---

## 4. Roofline-probe against the model's OWN shapes

"Is 34 TFLOP/s good?" is unanswerable in the abstract. Make it concrete: time
**bare matmuls at the shapes the model actually uses**, on the same core.

```
                    M       K      N     TFLOP/s
square 8192      8192    8192   8192       146.5   <- friendliest case
ffn up          20384     512   4096       115.8
conv k=5 as GEMM 20384    2560   1024       122.2
--------------------------------------------------
achieved inside the model                 30-34
```

This single measurement reframed everything. The convolutions were fine; the
model was running at ~¼ of what its own GEMMs could do, and the loss was
everywhere-and-nowhere rather than in one op.

**Include the model's real (often tall-skinny) shapes, not just a big square.**
A square-only bound is unfair and invites the excuse "our shapes are awkward" —
here the tall-skinny shapes hit 100-128 TFLOP/s, so that excuse was unavailable.

**Corollary — uniform efficiency is not evidence of efficiency.** Convolutions at
30 and feedforward at 34 TFLOP/s was read as "no badly-mapped op, nothing for a
kernel to fix." Wrong: both were losing the same ~3.5× to something that was not
the matmul.

---

## 5. Many small eager ops = dispatch latency, not bandwidth

A weight reconstruction moving 1058 MB took 602 ms — **1.76 GB/s, ~600× below
HBM**. Across 434 tensors that is **~1.39 ms per op**, which is dispatch latency,
not memory traffic.

Compute effective bandwidth whenever something memory-shaped looks slow. If it
lands orders of magnitude under HBM, the problem is op count, not bytes.

The fix is fewer/larger ops — but see §6 for what did *not* work.

---

## 6. Verify end-to-end. Eager microbenchmarks mislead under `torch.compile`

Two optimizations that were real in an eager microbenchmark and worth **nothing**
in production:

- **`.contiguous()` before a LayerNorm reading a transposed view.** `swapaxes` is
  free only in that it defers cost to its consumer; LayerNorm paid 1.59× for
  strided access, and materializing first measured 0.138 ms/block cheaper.
  End-to-end under `--compile`: 13.25 vs 13.22 s/step. Nothing. The compiler had
  already fixed the layout; the explicit copy was redundant work.
- **Chunk-compiling the reconstruction** to fuse those 434 small ops. Failed
  three ways (see `error_codes.md`), including — decisively — **no change to the
  backward**, which was the actual cost.

**Rule:** a microbenchmark win that does not appear in `s/step` is not a win.
Revert it; the added complexity is a real cost and the gain is not.

Profile in the mode you ship. If production runs `--compile`, an eager profile
describes a program you are not running.

---

## 7. Assert on BEHAVIOUR, never on source text

An A/B of a weight-caching optimization reported "no improvement." The
optimization had **never run**: the training loop obtained its handle through a
helper that unwrapped one layer too far (past the wrapper owning the method, to
the inner model), so a `hasattr` capability check silently disabled it. Both arms
executed identical code.

The A/B's own guard did not catch it — it checked that the *source* contained the
method name, which was true while the feature was inert.

What caught it was an **arithmetic contradiction**: an independent probe still
measured the supposedly-eliminated cost at 22.9% of the step. Both results could
not be true.

**Fixes that work:**

- Count the thing. A `reconstruct_count` incremented where work actually happens,
  logged after step 1: `1` per step means caching is live, `grad_accum_steps`
  means it is off. Checkable, and it cannot lie.
- Make arms falsifiable. Assert the arm under test is the arm running, and assert
  the *absence* of the feature in the control arm.
- Cross-check independent measurements. Two numbers that cannot both be true is
  the strongest signal you get.

Related trap: a `git checkout` of the control file failed silently inside a
container (`fatal: detected dubious ownership`, root-owned repo). Both arms ran
identical code and a 3% delta nearly shipped as a result. Check exit codes on
anything that switches what you are measuring.

---

## 8. Same box, same session, or it is not an A/B

Do not compare against numbers from a previous instance. The DLC image tag is
`:latest` — **mutable** — so the stack underneath may differ between sessions.
Run both arms back to back on one box with nothing else running.

Concurrent work matters less than expected but is worth excluding: a 1.9 GB
download overlapping the first minutes of a 23-minute profile was checked and
ruled out as the cause of a discrepancy, correctly.

---

## Scorecard from the campaign these lessons came from

Landed and verified end-to-end, on a 132M-param model at 4 NeuronCores:

| change | s/step | note |
|---|---|---|
| baseline (compiled, bf16) | 13.95 | |
| fuse two same-shape convs into one double-width GEMM | 13.24 | 5.9%, see `op_rewrites.md` |
| reconstruct weights once per optimizer step, not per micro-batch | 10.75 | **18.8%** |

Reverted after failing end-to-end verification: the `.contiguous()` layout fix,
chunk-compiled reconstruction.

Retracted after being traced to measurement error: the 3.3× conv/FFN efficiency
gap, and the ~2× end-to-end opportunity that appeared to follow from it.

**The single highest-value habit: when an optimization does not behave as
predicted, suspect the measurement before the hardware.** It was the instrument
four times out of seven.
