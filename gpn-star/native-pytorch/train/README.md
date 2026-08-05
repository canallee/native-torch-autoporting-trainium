# GPN-Star production training on Trainium2

This directory adds an opt-in production trainer to the existing correctness port. The default
GPN-Star class/configuration remains checkpoint-compatible with the released models and with the
three parity notebooks. Every structural v31 switch must be selected explicitly.

## Scope and compatibility

The validated v31 profile was trained from random initialization on VGP577. It changes parameter
storage (packed projections, LayerNorm/FIRE/bias/no-decay banks), the compiled graph, and RNG state.
It is not compatible with baseline-layout optimizer checkpoints. Start it in a fresh output
directory. The optional static-loss, cached-phylogeny, compile, DDP, optimizer, and host-prefetch
paths are controlled independently so an agent can isolate and A/B each change.

The all-lane dropout patch preserves Bernoulli statistics but deliberately changes the seeded
bitstream. LNC2 checkpoints capture 256 GPSIMD lane states per rank. Enable it before
`torch.compile` or any Neuron RNG initialization.

## Input contract

The trainer expects:

- a Zarr MSA group whose chromosome arrays are `(reference_positions, species)`;
- train and validation Parquet files containing genomic coordinates and the objective columns;
- `phylo_dist/pairwise.npy`, `phylo_dist/in_clade.npy`, `phylo_dist/metadata.json`, and an
  indexed species TSV;
- a local or Hub GPN-Star model configuration; fresh v31 training loads configuration and
  phylogeny, not released model weights.

The trainer validates species order, array encoding, clade threshold/count, manifests, checksums,
static shapes, and all resume-identity fields before launching.

## Validated v31 switches

Run from `gpn-star/native-pytorch`. Fill the data paths for the alignment being trained:

```bash
export GPN_PYTHON=/path/to/native-neuron/python
export GPN_TRAIN_CACHE_DIR=/persistent/neuron-cache/gpn-star-v31
export NEURON_LOGICAL_NC_CONFIG=2
export NEURON_CC_FLAGS='--model-type=transformer --logical-nc-config=2'

TRAIN_ARGS=(
  --output-dir /persistent/checkpoints/gpn-star-v31
  --model-name /path/to/model-config
  --msa-zarr /path/to/alignment.zarr
  --train-parquet /path/to/train.parquet
  --validation-parquet /path/to/validation.parquet
  --dataset-metadata /path/to/dataset-metadata.json
  --phylo-dist-path /path/to/phylo_dist
  --phylo-species-tsv /path/to/species.tsv
  --clade-threshold 0.2
  --expected-clades 80
  --sequence-length 128
  --num-targets 20
  --mlm-probability 0.15
  --phylogeny-implementation cached
  --source-pooling-implementation grouped
  --attention-implementation sdpa
  --column-kv-implementation structural_fused
  --row-qk-implementation structural_fused
  --row-attention-implementation sdpa
  --column-attention-implementation sdpa
  --attention-pool-embedding-implementation separate
  --layer-norm-implementation structural_fused
  --fire-parameter-implementation structural_fused
  --layer-bias-implementation structural_fused
  --layer-no-decay-implementation structural_fused
  --encoder-bank-implementation fire_fused
  --precision bf16
  --fast-dropout-rng
  --fused-adamw
  --ddp-bucket-cap-mb 128
  --ddp-gradient-as-bucket-view
  --no-ddp-static-graph
  --ddp-reduce-dtype fp32
  --batch-size 1
  --eval-batch-size 2
  --gradient-accumulation-steps 8
  --loss-normalization-replicas 8
  --loss-normalization-implementation synchronous
  --loss-materialization-implementation deferred
  --host-batch-implementation legacy
  --gradient-clipping-implementation foreach
  --gradient-clipping-scaling bucket_required
  --prefetch-train-updates
  --max-grad-norm 1.0
  --learning-rate 0.0001
  --weight-decay 0.01
  --warmup-steps 2500
  --seed 42
  --data-seed 42
  --resume-from-checkpoint none
)
```

The VGP experiment additionally enabled its conservation weights and random flipping. Those are
scientific-recipe choices, not accelerator optimizations, and are intentionally not hard-coded here.

## Safe launch order

Never cold-compile all 64 ranks simultaneously. The launcher owns `--device neuron`,
`--torch-compile`, resource/cgroup settings, topology validation, and cache identity:

```bash
train/run_trainium_training_safe.sh gate "${TRAIN_ARGS[@]}"

GPN_TRAIN_WORLD_SIZE=8  train/run_trainium_training_safe.sh probe "${TRAIN_ARGS[@]}"
GPN_TRAIN_WORLD_SIZE=16 train/run_trainium_training_safe.sh probe "${TRAIN_ARGS[@]}"
GPN_TRAIN_WORLD_SIZE=32 train/run_trainium_training_safe.sh probe "${TRAIN_ARGS[@]}"
GPN_TRAIN_WORLD_SIZE=64 train/run_trainium_training_safe.sh probe "${TRAIN_ARGS[@]}"

GPN_TRAIN_WORLD_SIZE=64 train/run_trainium_training_safe.sh full "${TRAIN_ARGS[@]}"
```

The gate fingerprints code, flags, topology, model/data identity, compiler stack, and cache inventory.
A mismatched or incomplete marker is rejected. The full launcher also refuses overlapping compiler
processes and enforces host-memory, cgroup, and disk guards.

## Evidence and interpretation

On one `trn2.48xlarge`, LNC2/r64 uses all 16 Trainium2 chips. With BF16, B1/A8, 20 targets,
sequence length 128, and global batch 512, matched mature updates 11--100 improved from
0.608668 to 1.178413 updates/s (+93.610%; 311.638 to 603.348 examples/s). Compilation,
evaluation, and checkpoint overhead are excluded. See
`../results/PRODUCTION_OPTIMIZATION_RESULTS.md` for every intermediate candidate, rejected
experiment, software version, memory peak, and measurement boundary.

Do not extrapolate that throughput to TAIR10 or another species/clade geometry without a matched
on-device A/B. The existing notebooks remain the authoritative released-checkpoint parity gate.
