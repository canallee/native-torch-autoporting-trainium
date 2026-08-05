#!/usr/bin/env python
"""Resumable native-PyTorch/Trainium trainer for GPN-Star models.

This driver owns the orchestration that Hugging Face Trainer does not provide
for native (non-XLA) ``torch-neuronx``:

* scratch initialization from an explicit config and validated phylogeny;
* Parquet coordinates + Zarr alignment loading;
* target-clade sampling, clade-aware MLM masking, and auxiliary loss weights;
* native ``backend="neuron"`` DDP with gradient accumulation;
* AdamW, cosine warmup, clipping, evaluation, and complete auto-resume.

All batch geometry and cadence settings are configurable for CPU smoke tests,
cold-compile gates, and full Trainium runs.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import itertools
import json
import math
import os
import random
import re
import shutil
import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable, Iterator

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import zarr
from datasets import Dataset as ArrowDataset
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import BatchSampler, DataLoader, Dataset
from torch.utils.data.distributed import DistributedSampler
from transformers import get_cosine_schedule_with_warmup


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
import gpn_star_neuron as G  # noqa: E402

try:
    from train.resource_guard import (
        MemoryWatchdog,
        append_snapshot,
        require_guarded_cgroup,
        require_resources,
    )
except ModuleNotFoundError:  # Direct execution as train/train_gpn_star.py.
    from resource_guard import (
        MemoryWatchdog,
        append_snapshot,
        require_guarded_cgroup,
        require_resources,
    )


CHECKPOINT_RE = re.compile(r"^checkpoint-(\d+)$")
ONE_THREAD_PROXY_CPU_MASK = "32-47,80-95,128-143,176-191"
ONE_THREAD_APPLICATION_CPU_MASK = "0-31,48-79,96-127,144-175"
ONE_THREAD_NODE0_APPLICATION_CPU_MASK = "0-31,96-127"
ONE_THREAD_NODE1_APPLICATION_CPU_MASK = "48-79,144-175"
ONE_THREAD_NODE0_APPLICATION_CPUS = frozenset((*range(0, 32), *range(96, 128)))
ONE_THREAD_NODE1_APPLICATION_CPUS = frozenset((*range(48, 80), *range(144, 176)))
ONE_THREAD_APPLICATION_CPUS = frozenset(
    itertools.chain(
        range(0, 32),
        range(48, 80),
        range(96, 128),
        range(144, 176),
    )
)
ONE_THREAD_RUNTIME_ENV = {
    "NEURON_RT_ONE_THREAD_PER_CORE": "1",
    "NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY": ONE_THREAD_PROXY_CPU_MASK,
    "NEURON_RT_RANKS_PER_NETWORK_PROXY": "1",
    "NEURON_RT_DISABLE_EXECUTION_BARRIER": "0",
    "NEURON_NUMA_PIN": "0",
    "TORCH_NEURONX_ENABLE_HOST_CC": "0",
    "GPN_TRAIN_APPLICATION_CPU_MASK": ONE_THREAD_APPLICATION_CPU_MASK,
    "GPN_TRAIN_PROXY_CPU_MASK": ONE_THREAD_PROXY_CPU_MASK,
}
ONE_THREAD_RUNTIME_ENV_MUST_BE_UNSET = (
    "NEURON_RT_ENABLE_HW_EXECUTION_BARRIER",
    "GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK",
)
LOSS_NORMALIZATION_LAYOUT = "interleaved-rank-mod-v1"
PreparedTrainBatch = tuple[int, int, dict[str, torch.Tensor]]
PreparedTrainUpdate = tuple[list[PreparedTrainBatch], float | None]
RUN_IDENTITY_PATH_FIELDS = {
    "dataset_metadata_path",
    "msa_zarr",
    "model_config_path",
    "phylo_metadata_path",
    "train_parquet",
    "validation_parquet",
    "phylo_dist_path",
    "phylo_species_tsv",
}
RUN_IDENTITY_FIELDS = (
    # Data and initialization.
    "dataset_metadata_path",
    "dataset_metadata_sha256",
    "msa_zarr",
    "msa_metadata_sha256",
    "msa_zarr_format",
    "msa_storage_dtype",
    "msa_shard_shape",
    "msa_base_encoding",
    "msa_species_count",
    "msa_chromosome_count",
    "train_parquet",
    "validation_parquet",
    "sequence_length",
    "limit_train_samples",
    "limit_eval_samples",
    "model_name",
    "model_config_path",
    "model_config_sha256",
    "phylo_dist_path",
    "phylo_metadata_path",
    "phylo_metadata_sha256",
    "phylo_pairwise_sha256",
    "phylo_in_clade_sha256",
    "phylo_species_tsv",
    "phylo_species_sha256",
    "phylo_species_count",
    "phylo_clade_count",
    "clade_threshold",
    "expected_clades",
    # Stochastic objective.
    "num_targets",
    "mlm_probability",
    "use_aux_features",
    "soft_masked_loss_weight_train",
    "soft_masked_loss_weight_eval",
    "weight_conserved",
    "flip_nonconserved",
    "seed",
    "data_seed",
    # Optimization trajectory and final checkpoint selection.
    "max_steps",
    "batch_size",
    "eval_batch_size",
    "gradient_accumulation_steps",
    "loss_normalization_replicas",
    "learning_rate",
    "weight_decay",
    "warmup_steps",
    "max_grad_norm",
    "precision",
    "phylogeny_implementation",
    "source_pooling_implementation",
    "attention_pool_embedding_implementation",
    "layer_norm_implementation",
    "fire_parameter_implementation",
    "layer_bias_implementation",
    "layer_no_decay_implementation",
    "encoder_bank_implementation",
    "attention_implementation",
    "row_attention_implementation",
    "column_attention_implementation",
    "column_kv_implementation",
    "row_qk_implementation",
    "gradient_clipping_implementation",
    "gradient_clipping_scaling",
    "loss_normalization_implementation",
    "loss_materialization_implementation",
    "host_batch_implementation",
    "neuron_one_thread_per_core",
    "torch_compile",
    "fast_dropout_rng",
    "fused_adamw",
    "ddp_bucket_cap_mb",
    "ddp_gradient_as_bucket_view",
    "ddp_static_graph",
    "ddp_reduce_dtype",
    "eval_drop_last",
    "eval_steps",
    "max_eval_batches",
    "load_best_at_end",
)
TOKEN_TABLE = np.zeros(256, dtype=np.uint8)
for _token_id, _char in enumerate("-ACGT?"):
    TOKEN_TABLE[ord(_char)] = _token_id
    TOKEN_TABLE[ord(_char.lower())] = _token_id
COMPLEMENT_IDS = np.asarray([0, 4, 3, 2, 1, 5], dtype=np.uint8)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_argument_group("data")
    data.add_argument("--msa-zarr", required=True)
    data.add_argument("--train-parquet", required=True)
    data.add_argument("--validation-parquet")
    data.add_argument(
        "--dataset-metadata",
        dest="dataset_metadata_path",
        help="JSON manifest that records the exact prepared-dataset provenance.",
    )
    data.add_argument("--dataset-cache-dir")
    data.add_argument("--sequence-length", type=int, default=256)
    data.add_argument("--limit-train-samples", type=int)
    data.add_argument("--limit-eval-samples", type=int)
    data.add_argument("--num-workers", type=int, default=2)
    data.add_argument(
        "--prefetch-train-updates",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Prepare one complete accumulation group ahead on a host thread. "
            "This exact scheduling optimization requires --num-workers 0."
        ),
    )
    data.add_argument(
        "--host-batch-implementation",
        choices=("legacy", "compact"),
        default="legacy",
        help=(
            "Prepare int64 token tensors with species-domain masking or retain "
            "uint8 tokens and compute source masks in the smaller clade domain."
        ),
    )
    data.add_argument(
        "--eval-drop-last",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Keep validation shapes static (disable to evaluate the final short batch).",
    )

    model = parser.add_argument_group("model and objective")
    model.add_argument("--model-name", default=G.MODEL_NAME)
    model.add_argument("--phylo-dist-path")
    model.add_argument(
        "--phylo-species-tsv",
        help=(
            "Authoritative index/accession table. Defaults to species.tsv in "
            "the phylo directory or its parent."
        ),
    )
    model.add_argument(
        "--clade-threshold",
        type=float,
        required=True,
        help=(
            "Explicit threshold used for source clades. It must match "
            "phylo_dist/metadata.json and is applied before model construction."
        ),
    )
    model.add_argument(
        "--expected-clades",
        type=int,
        required=True,
        help=(
            "Independent expected threshold-graph component count. VGP 577-way "
            "must pass 80; a mismatch fails before model construction."
        ),
    )
    model.add_argument("--num-targets", type=int, default=20)
    model.add_argument("--mlm-probability", type=float, default=0.15)
    model.add_argument(
        "--use-aux-features",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    model.add_argument("--soft-masked-loss-weight-train", type=float, default=0.1)
    model.add_argument("--soft-masked-loss-weight-eval", type=float, default=0.1)
    model.add_argument(
        "--weight-conserved",
        default="True",
        choices=("True", "False", "true", "false", "neutral"),
    )
    model.add_argument("--flip-nonconserved", type=float, default=0.1)
    model.add_argument(
        "--phylogeny-implementation",
        choices=("dynamic", "cached"),
        default="dynamic",
        help="Compute phylogeny features per forward or use immutable cached tables.",
    )
    model.add_argument(
        "--source-pooling-implementation",
        choices=("loop", "grouped", "grouped_chunked"),
        default="loop",
        help=(
            "Pool source clades independently, group equal-sized clades, or "
            "use bounded embedding lookups for the VGP grouped path."
        ),
    )
    model.add_argument(
        "--attention-pool-embedding-implementation",
        choices=("separate", "structural_fused"),
        default="separate",
        help=(
            "Keep attention-pool token features in separate embedding tables or "
            "structurally pack them into one lookup for fresh training."
        ),
    )
    model.add_argument(
        "--layer-norm-implementation",
        choices=("separate", "structural_fused"),
        default="separate",
        help=(
            "Keep LayerNorm scale and bias as separate parameters or structurally "
            "pack each pair for fresh training."
        ),
    )
    model.add_argument(
        "--fire-parameter-implementation",
        choices=("separate", "structural_fused"),
        default="separate",
        help=(
            "Keep each FIRE time-bias c/W1/W2 as separate parameters or "
            "structurally pack each local module for fresh training."
        ),
    )
    model.add_argument(
        "--layer-bias-implementation",
        choices=("separate", "structural_fused"),
        default="separate",
        help=(
            "Keep each encoder layer's eight linear biases separate or "
            "structurally pack them into one local bank for fresh training."
        ),
    )
    model.add_argument(
        "--layer-no-decay-implementation",
        choices=("separate", "structural_fused"),
        default="separate",
        help=(
            "Keep each layer's packed bias and three packed LayerNorm parameters "
            "separate or structurally combine them into one no-decay bank."
        ),
    )
    model.add_argument(
        "--encoder-bank-implementation",
        choices=("separate", "fire_fused"),
        default="separate",
        help=(
            "Keep the eight local encoder-layer FIRE banks separate or structurally "
            "stack them into one encoder-level decay bank for fresh training."
        ),
    )
    model.add_argument(
        "--attention-implementation",
        choices=("sdpa", "bmm"),
        default="sdpa",
        help="Attention kernel implementation used by the model.",
    )
    model.add_argument(
        "--row-attention-implementation",
        choices=("sdpa", "bmm"),
        default=None,
        help="Override the attention kernel for row attention only.",
    )
    model.add_argument(
        "--column-attention-implementation",
        choices=("sdpa", "bmm"),
        default=None,
        help="Override the attention kernel for column attention only.",
    )
    model.add_argument(
        "--column-kv-implementation",
        choices=(
            "separate",
            "fused",
            "structural_fused",
            "structural_all",
            "cross_layer_fused",
            "cross_layer_fused_4",
        ),
        default="separate",
        help=(
            "Project column-attention keys and values separately, fuse each "
            "layer's pair, structurally pack each pair or all local Q/K/V for "
            "fresh training, or "
            "fuse existing K/V parameters across all layers or "
            "consecutive four-layer groups."
        ),
    )
    model.add_argument(
        "--row-qk-implementation",
        choices=("separate", "fused", "structural_fused", "structural_all"),
        default="separate",
        help=(
            "Project row-attention queries and keys separately, functionally "
            "fuse them, structurally pack them, or pack all local Q/K/V for "
            "fresh training."
        ),
    )

    train = parser.add_argument_group("optimization")
    train.add_argument("--output-dir", required=True)
    train.add_argument("--max-steps", type=int, default=50_000)
    train.add_argument("--batch-size", type=int, default=16)
    # Keep the generic proven static B=16 default. The VGP r64 parity recipe
    # overrides this to B=2 so each eight-rank logical group reconstructs the
    # published per-GPU evaluation batch of 16.
    train.add_argument("--eval-batch-size", type=int, default=16)
    train.add_argument("--gradient-accumulation-steps", type=int, default=4)
    train.add_argument(
        "--loss-normalization-replicas",
        type=int,
        default=1,
        help=(
            "Number of equal-weight logical replicas used by weighted-loss "
            "normalization. Set to 8 to reproduce the published eight-GPU "
            "objective; distributed ranks are partitioned into interleaved groups."
        ),
    )
    train.add_argument(
        "--loss-normalization-implementation",
        choices=("synchronous", "prefetched"),
        default="synchronous",
        help=(
            "Reduce each accumulation group's weighted-loss denominator on the "
            "main thread, or overlap the unchanged CPU/Gloo reduction inside the "
            "existing one-update host prefetch worker. Prefetched mode requires "
            "--prefetch-train-updates."
        ),
    )
    train.add_argument("--learning-rate", type=float, default=1e-4)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--warmup-steps", type=int, default=2_500)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument(
        "--gradient-clipping-implementation",
        choices=("scalar", "foreach", "flat_bucket"),
        default="scalar",
        help=(
            "Use scalar or foreach per-gradient norm kernels, or compute the "
            "norm directly from validated flat DDP bucket roots."
        ),
    )
    train.add_argument(
        "--gradient-clipping-scaling",
        choices=("parameters", "bucket_auto", "bucket_required"),
        default="parameters",
        help=(
            "Scale every parameter gradient, or validate DDP bucket views and "
            "scale each complete bucket once. Required mode fails immediately "
            "when distributed DDP bucket views are incomplete."
        ),
    )
    train.add_argument(
        "--loss-materialization-implementation",
        choices=("per_update", "deferred", "deferred_batched"),
        default="per_update",
        help=(
            "Synchronize and validate losses before every optimizer update, or "
            "enqueue scalar or per-update-batched nonblocking host copies and "
            "validate them at bounded logging, evaluation, checkpoint, and final "
            "fences. Deferred modes delay NaN detection but never write an "
            "unchecked checkpoint."
        ),
    )
    train.add_argument("--precision", choices=("fp32", "bf16"), default="bf16")
    train.add_argument("--device", choices=("auto", "neuron", "cpu"), default="auto")
    train.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile one static full training graph with the native Neuron backend.",
    )
    train.add_argument(
        "--neuron-one-thread-per-core",
        action="store_true",
        help=(
            "Ask the guarded launcher to reserve and validate dedicated Trn2 "
            "application/proxy CPU sets before enabling the one-thread-per-core "
            "Neuron collective runtime mode."
        ),
    )
    train.add_argument(
        "--fast-dropout-rng",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use AWS's all-lane Trainium2 RNG lowering for compiled dropout. "
            "This preserves Bernoulli dropout statistics but changes its seeded bitstream."
        ),
    )
    train.add_argument(
        "--fused-adamw",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the native fused AdamW kernel (recommended on Trainium).",
    )
    train.add_argument(
        "--ddp-bucket-cap-mb",
        type=float,
        default=128.0,
        help=(
            "DDP gradient bucket cap. GPN-Star's 97.8 MiB active gradient "
            "payload fits in one bucket at the 128 MiB default."
        ),
    )
    train.add_argument(
        "--ddp-gradient-as-bucket-view",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Expose DDP gradients as bucket views to avoid gradient copies.",
    )
    train.add_argument(
        "--ddp-static-graph",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable DDP's static-graph fast path.",
    )
    train.add_argument(
        "--ddp-reduce-dtype",
        choices=("fp32", "bf16"),
        default="fp32",
        help="Compress DDP gradient collectives to BF16 or retain FP32 reduction.",
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--data-seed", type=int, default=42)

    cadence = parser.add_argument_group("evaluation and checkpoints")
    cadence.add_argument("--log-steps", type=int, default=1_000)
    cadence.add_argument("--eval-steps", type=int, default=5_000)
    cadence.add_argument("--save-steps", type=int, default=5_000)
    cadence.add_argument("--max-eval-batches", type=int)
    cadence.add_argument("--save-total-limit", type=int, default=1)
    cadence.add_argument(
        "--resume-from-checkpoint",
        default="auto",
        help="'auto', 'none', or a checkpoint directory.",
    )
    cadence.add_argument(
        "--load-best-at-end",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    resources = parser.add_argument_group("host resource safety")
    resources.add_argument("--resource-log")
    resources.add_argument("--min-available-memory-gib", type=float, default=0.0)
    resources.add_argument("--min-free-disk-gib", type=float, default=0.0)
    resources.add_argument("--resource-check-seconds", type=float, default=2.0)

    args = parser.parse_args(argv)
    validate_args(args, parser)
    return args


def validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser | None = None) -> None:
    def fail(message: str) -> None:
        if parser is None:
            raise ValueError(message)
        parser.error(message)

    positive = (
        "sequence_length",
        "num_targets",
        "max_steps",
        "batch_size",
        "eval_batch_size",
        "gradient_accumulation_steps",
        "loss_normalization_replicas",
        "log_steps",
        "save_steps",
    )
    for name in positive:
        if getattr(args, name) < 1:
            fail(f"--{name.replace('_', '-')} must be positive")
    if args.eval_steps < 0:
        fail("--eval-steps must be non-negative")
    if args.warmup_steps < 0 or args.warmup_steps > args.max_steps:
        fail("--warmup-steps must be between zero and --max-steps")
    if not 0.0 <= args.mlm_probability <= 1.0:
        fail("--mlm-probability must be in [0, 1]")
    if not 0.0 <= args.flip_nonconserved <= 1.0:
        fail("--flip-nonconserved must be in [0, 1]")
    if args.max_grad_norm < 0:
        fail("--max-grad-norm cannot be negative")
    if args.ddp_bucket_cap_mb <= 0:
        fail("--ddp-bucket-cap-mb must be positive")
    if args.num_workers < 0:
        fail("--num-workers cannot be negative")
    if args.prefetch_train_updates and args.num_workers != 0:
        fail("--prefetch-train-updates requires --num-workers 0")
    if args.loss_normalization_implementation == "prefetched" and not args.prefetch_train_updates:
        fail("--loss-normalization-implementation prefetched requires --prefetch-train-updates")
    if args.fast_dropout_rng and not args.torch_compile:
        fail("--fast-dropout-rng requires --torch-compile")
    if args.layer_no_decay_implementation == "structural_fused" and (
        args.layer_bias_implementation != "structural_fused"
        or args.layer_norm_implementation != "structural_fused"
    ):
        fail(
            "--layer-no-decay-implementation structural_fused requires "
            "--layer-bias-implementation structural_fused and "
            "--layer-norm-implementation structural_fused"
        )
    if (
        args.encoder_bank_implementation == "fire_fused"
        and args.fire_parameter_implementation != "structural_fused"
    ):
        fail(
            "--encoder-bank-implementation fire_fused requires "
            "--fire-parameter-implementation structural_fused"
        )
    if args.gradient_clipping_scaling != "parameters":
        if not args.ddp_gradient_as_bucket_view:
            fail("bucket gradient clipping scaling requires --ddp-gradient-as-bucket-view")
        if args.gradient_clipping_implementation not in {"foreach", "flat_bucket"}:
            fail("bucket gradient clipping scaling requires foreach or flat-bucket clipping")
    if (
        args.gradient_clipping_implementation == "flat_bucket"
        and args.gradient_clipping_scaling == "parameters"
    ):
        fail("flat-bucket clipping requires bucket gradient clipping scaling")
    if not math.isfinite(args.clade_threshold) or args.clade_threshold < 0:
        fail("--clade-threshold must be finite and non-negative")
    if args.expected_clades < 1:
        fail("--expected-clades must be positive")
    for name in ("min_available_memory_gib", "min_free_disk_gib"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0:
            fail(f"--{name.replace('_', '-')} must be finite and non-negative")
    if not math.isfinite(args.resource_check_seconds) or args.resource_check_seconds <= 0:
        fail("--resource-check-seconds must be finite and positive")
    args.dataset_metadata_sha256 = None
    dataset_metadata = getattr(args, "dataset_metadata_path", None)
    if dataset_metadata is not None:
        try:
            resolved, digest = validate_dataset_metadata(Path(dataset_metadata))
        except (OSError, ValueError) as exc:
            fail(str(exc))
        else:
            args.dataset_metadata_path = str(resolved)
            args.dataset_metadata_sha256 = digest
    if args.validation_parquet is None and args.eval_steps:
        # A missing validation set intentionally disables periodic evaluation.
        args.eval_steps = 0
        args.load_best_at_end = False


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def validate_dataset_metadata(path: Path) -> tuple[Path, str]:
    """Validate and strongly identify a prepared-dataset manifest."""
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"dataset metadata does not exist: {resolved}")
    try:
        metadata = json.loads(resolved.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"dataset metadata is not valid JSON: {resolved}") from exc
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(f"dataset metadata must be a nonempty JSON object: {resolved}")
    return resolved, sha256_file(resolved)


def load_species_order(path: Path) -> list[str]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle, delimiter="\t")
        if reader.fieldnames != ["index", "accession"]:
            raise ValueError(f"{path} must have exactly the columns index and accession")
        species: list[str] = []
        for expected_index, row in enumerate(reader):
            try:
                observed_index = int(row["index"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"invalid species index at row {expected_index}") from exc
            if observed_index != expected_index:
                raise ValueError("species indices are not contiguous and ordered")
            accession = row["accession"]
            if not accession:
                raise ValueError(f"empty species accession at row {expected_index}")
            species.append(accession)
    if not species or len(species) != len(set(species)):
        raise ValueError("species list is empty or contains duplicates")
    return species


def count_phylo_clades(pairwise: np.ndarray, threshold: float) -> int:
    """Count components exactly as GPN-Star threshold clustering does."""
    n_species = int(pairwise.shape[0])
    parent = list(range(n_species))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(n_species):
        for right in range(left + 1, n_species):
            if pairwise[left, right] <= threshold:
                left_root, right_root = find(left), find(right)
                if left_root != right_root:
                    parent[right_root] = left_root
    return len({find(index) for index in range(n_species)})


def resolve_species_tsv(
    phylo_dist_path: Path, requested: str | None, metadata: dict[str, Any]
) -> Path:
    if requested is not None:
        candidate = Path(requested).expanduser().resolve()
        if not candidate.is_file():
            raise FileNotFoundError(f"phylogeny species TSV does not exist: {candidate}")
        return candidate
    candidates = [phylo_dist_path / "species.tsv", phylo_dist_path.parent / "species.tsv"]
    recorded = metadata.get("species_tsv")
    if isinstance(recorded, str) and recorded:
        recorded_path = Path(recorded).expanduser()
        candidates.append(
            recorded_path.resolve()
            if recorded_path.is_absolute()
            else (Path.cwd() / recorded_path).resolve()
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FileNotFoundError("cannot find species.tsv; pass --phylo-species-tsv explicitly")


def validate_phylogeny_bundle(
    phylo_dist_path: Path,
    *,
    species_tsv: str | None,
    clade_threshold: float,
    expected_clades: int,
) -> dict[str, Any]:
    phylo_dist_path = phylo_dist_path.expanduser().resolve()
    metadata_path = phylo_dist_path / "metadata.json"
    pairwise_path = phylo_dist_path / "pairwise.npy"
    in_clade_path = phylo_dist_path / "in_clade.npy"
    for path in (metadata_path, pairwise_path, in_clade_path):
        if not path.is_file():
            raise FileNotFoundError(f"required phylogeny file does not exist: {path}")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid phylogeny metadata JSON: {metadata_path}") from exc
    if not isinstance(metadata, dict):
        raise ValueError("phylogeny metadata must be a JSON object")
    try:
        metadata_threshold = float(metadata["clade_threshold"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("phylogeny metadata has no valid clade_threshold") from exc
    if not math.isclose(metadata_threshold, clade_threshold, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(
            f"phylogeny metadata threshold {metadata_threshold} does not match "
            f"--clade-threshold {clade_threshold}"
        )

    resolved_species = resolve_species_tsv(phylo_dist_path, species_tsv, metadata)
    species = load_species_order(resolved_species)
    pairwise = np.load(pairwise_path, allow_pickle=False)
    in_clade = np.load(in_clade_path, allow_pickle=False)
    n_species = len(species)
    if pairwise.shape != (n_species, n_species):
        raise ValueError(f"pairwise array has unexpected shape {pairwise.shape}")
    if in_clade.shape != (n_species,):
        raise ValueError(f"in-clade array has unexpected shape {in_clade.shape}")
    if metadata.get("species_count") != n_species:
        raise ValueError("phylogeny metadata species count differs from species TSV")
    if metadata.get("terminal_order") != species:
        raise ValueError("phylogeny metadata order differs from species TSV")
    if metadata.get("reference_accession") != species[0]:
        raise ValueError("phylogeny reference is not species column zero")
    if not np.isfinite(pairwise).all() or not np.isfinite(in_clade).all():
        raise ValueError("phylogenetic distances contain non-finite values")
    if (pairwise < 0).any() or (in_clade < 0).any():
        raise ValueError("phylogenetic distances contain negative values")
    if not np.allclose(pairwise, pairwise.T, rtol=0, atol=1e-12):
        raise ValueError("pairwise phylogenetic distances are not symmetric")
    if not np.allclose(np.diag(pairwise), 0, rtol=0, atol=1e-12):
        raise ValueError("pairwise phylogenetic distance diagonal is nonzero")
    clade_count = count_phylo_clades(pairwise, clade_threshold)
    if clade_count != expected_clades:
        raise ValueError(
            f"phylogeny has {clade_count} clades at threshold {clade_threshold}, "
            f"expected {expected_clades}"
        )
    metadata_clade_count = metadata.get("clade_count")
    if metadata_clade_count != clade_count:
        raise ValueError(
            f"phylogeny metadata clade count {metadata_clade_count!r} "
            f"does not match computed count {clade_count}"
        )
    return {
        "phylo_dist_path": str(phylo_dist_path),
        "phylo_metadata_path": str(metadata_path),
        "phylo_metadata_sha256": sha256_file(metadata_path),
        "phylo_pairwise_sha256": sha256_file(pairwise_path),
        "phylo_in_clade_sha256": sha256_file(in_clade_path),
        "phylo_species_tsv": str(resolved_species),
        "phylo_species_sha256": sha256_file(resolved_species),
        "phylo_species_count": n_species,
        "phylo_clade_count": clade_count,
    }


def validate_alignment_bundle(msa_path: Path, species: list[str]) -> dict[str, Any]:
    """Validate every alignment array column order before model construction."""
    msa_path = msa_path.expanduser().resolve()
    if not msa_path.is_dir():
        raise FileNotFoundError(f"alignment Zarr does not exist: {msa_path}")
    group = zarr.open_group(str(msa_path), mode="r")
    chromosomes = sorted(str(name) for name in group.keys())
    if not chromosomes:
        raise ValueError("alignment Zarr has no chromosome arrays")
    expected_species = list(species)
    records: dict[str, Any] = {}
    layouts: set[tuple[int, str, tuple[int, ...] | None, str | None]] = set()
    for chromosome in chromosomes:
        array = group[chromosome]
        if len(array.shape) != 2 or int(array.shape[1]) != len(expected_species):
            raise ValueError(
                f"alignment chromosome {chromosome} has shape {array.shape}; "
                f"expected a {len(expected_species)}-species second axis"
            )
        dtype = np.dtype(array.dtype)
        if dtype == np.dtype("S1"):
            storage_dtype = "S1"
            base_encoding = array.attrs.get("base_encoding")
            if base_encoding not in (None, "ascii"):
                raise ValueError(
                    f"alignment chromosome {chromosome} has unsupported "
                    f"base_encoding {base_encoding!r}"
                )
            if bytes(array.fill_value) != b"-":
                raise ValueError(
                    f"alignment chromosome {chromosome} must use b'-' as its fill value"
                )
        elif dtype == np.dtype("uint8"):
            storage_dtype = "uint8"
            base_encoding = array.attrs.get("base_encoding")
            if base_encoding != "ascii":
                raise ValueError(
                    f"alignment chromosome {chromosome} uses uint8 storage but is not "
                    "marked base_encoding='ascii'"
                )
            if int(array.fill_value) != ord("-"):
                raise ValueError(
                    f"alignment chromosome {chromosome} must use ASCII '-' as its fill value"
                )
        else:
            raise ValueError(
                f"alignment chromosome {chromosome} has dtype {array.dtype}; "
                "expected S1 or ASCII-encoded uint8"
            )
        if array.chunks is None or int(array.chunks[1]) != len(expected_species):
            raise ValueError(f"alignment chromosome {chromosome} splits the species axis")
        zarr_format = int(array.metadata.zarr_format)
        shard_shape = getattr(array, "shards", None)
        normalized_shards = (
            tuple(int(value) for value in shard_shape) if shard_shape is not None else None
        )
        layouts.add((zarr_format, storage_dtype, normalized_shards, base_encoding))
        if array.attrs.get("complete") is not True:
            raise ValueError(f"alignment chromosome {chromosome} is not complete")
        if array.attrs.get("species") != expected_species:
            raise ValueError(
                f"alignment chromosome {chromosome} species order differs from phylogeny"
            )
        if array.attrs.get("n_species") != len(expected_species):
            raise ValueError(f"alignment chromosome {chromosome} species count metadata differs")
        records[chromosome] = {
            "shape": [int(value) for value in array.shape],
            "chunks": [int(value) for value in array.chunks],
            "dtype": str(np.dtype(array.dtype)),
            "reference_length": array.attrs.get("reference_length"),
            "reference_maf_name": array.attrs.get("reference_maf_name"),
        }
    if len(layouts) != 1:
        raise ValueError("alignment chromosomes use inconsistent storage layouts")
    zarr_format, storage_dtype, shard_shape, base_encoding = layouts.pop()
    payload = {"species": expected_species, "chromosomes": records}
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "msa_metadata_sha256": hashlib.sha256(encoded).hexdigest(),
        "msa_zarr_format": zarr_format,
        "msa_storage_dtype": storage_dtype,
        "msa_shard_shape": list(shard_shape) if shard_shape is not None else None,
        "msa_base_encoding": base_encoding,
        "msa_species_count": len(expected_species),
        "msa_chromosome_count": len(chromosomes),
    }


def prepare_model_configuration(
    args: argparse.Namespace,
) -> tuple[Any, dict[str, Any]]:
    """Resolve and validate all shape-defining inputs before model construction."""
    config, resolved_model_path = G._config(args.model_name)
    model_config_path = Path(resolved_model_path).resolve() / "config.json"
    if not model_config_path.is_file():
        raise FileNotFoundError(f"model config does not exist: {model_config_path}")
    recorded_phylo = args.phylo_dist_path or config.phylo_dist_path
    if not recorded_phylo:
        raise ValueError("--phylo-dist-path is required when the model has no phylogeny")
    bundle = validate_phylogeny_bundle(
        Path(recorded_phylo),
        species_tsv=args.phylo_species_tsv,
        clade_threshold=args.clade_threshold,
        expected_clades=args.expected_clades,
    )
    alignment_bundle = validate_alignment_bundle(
        Path(args.msa_zarr),
        load_species_order(Path(bundle["phylo_species_tsv"])),
    )
    combined_bundle = {**bundle, **alignment_bundle}
    args.model_config_path = str(model_config_path)
    args.model_config_sha256 = sha256_file(model_config_path)
    for name, value in combined_bundle.items():
        setattr(args, name, value)

    config.phylo_dist_path = bundle["phylo_dist_path"]
    config.clade_thres = float(args.clade_threshold)
    config.phylo_metadata_path = bundle["phylo_metadata_path"]
    config.phylo_species_tsv = bundle["phylo_species_tsv"]
    config.phylogeny_implementation = getattr(args, "phylogeny_implementation", "dynamic")
    config.source_pooling_implementation = getattr(args, "source_pooling_implementation", "loop")
    config.attention_pool_embedding_implementation = getattr(
        args, "attention_pool_embedding_implementation", "separate"
    )
    config.layer_norm_implementation = getattr(args, "layer_norm_implementation", "separate")
    config.fire_parameter_implementation = getattr(
        args, "fire_parameter_implementation", "separate"
    )
    config.layer_bias_implementation = getattr(
        args, "layer_bias_implementation", "separate"
    )
    config.layer_no_decay_implementation = getattr(
        args, "layer_no_decay_implementation", "separate"
    )
    config.encoder_bank_implementation = getattr(
        args, "encoder_bank_implementation", "separate"
    )
    config.attention_implementation = getattr(args, "attention_implementation", "sdpa")
    args.row_attention_implementation = (
        getattr(args, "row_attention_implementation", None) or config.attention_implementation
    )
    args.column_attention_implementation = (
        getattr(args, "column_attention_implementation", None) or config.attention_implementation
    )
    config.row_attention_implementation = args.row_attention_implementation
    config.column_attention_implementation = args.column_attention_implementation
    config.column_kv_implementation = getattr(args, "column_kv_implementation", "separate")
    config.row_qk_implementation = getattr(args, "row_qk_implementation", "separate")
    if not math.isclose(float(config.clade_thres), args.clade_threshold, rel_tol=0.0, abs_tol=0.0):
        raise AssertionError("clade threshold override was not applied")
    return config, combined_bundle


def initialize_random_model(config: Any, seed: int) -> G.GPNStarForMaskedLM:
    """Construct random weights only after the config and phylogeny are validated."""
    torch.manual_seed(seed)
    model = G.GPNStarForMaskedLM(config)
    model.cls.predictions.decoder.bias = model.cls.predictions.bias
    return model


class AlignmentDataset(Dataset):
    """Memory-mapped coordinate rows joined lazily to an alignment Zarr."""

    def __init__(
        self,
        parquet_path: str | os.PathLike[str],
        zarr_path: str | os.PathLike[str],
        *,
        sequence_length: int = 256,
        use_aux_features: bool = True,
        limit: int | None = None,
        cache_dir: str | None = None,
    ) -> None:
        self.parquet_path = str(Path(parquet_path).resolve())
        self.zarr_path = str(Path(zarr_path).resolve())
        self.sequence_length = int(sequence_length)
        self.use_aux_features = bool(use_aux_features)
        columns = ["chrom", "start", "end", "strand"]
        if use_aux_features:
            columns.extend(("lowercase", "phyloP", "phastCons"))
        self.rows = ArrowDataset.from_parquet(
            self.parquet_path,
            cache_dir=cache_dir,
            keep_in_memory=False,
            columns=columns,
        )
        missing = set(columns) - set(self.rows.column_names)
        if missing:
            raise ValueError(
                f"{self.parquet_path} is missing columns: {', '.join(sorted(missing))}"
            )
        if limit is not None:
            if limit < 1:
                raise ValueError("dataset sample limit must be positive")
            self.rows = self.rows.select(range(min(limit, len(self.rows))))
        self._zarr: Any = None

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_zarr"] = None
        return state

    @property
    def zarr_root(self):
        if self._zarr is None:
            self._zarr = zarr.open(self.zarr_path, mode="r")
        return self._zarr

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_chrom(self, chrom: Any) -> str:
        if isinstance(chrom, bytes):
            chrom = chrom.decode("utf-8")
        chrom = str(chrom)
        if chrom in self.zarr_root:
            return chrom
        alternate = chrom[3:] if chrom.startswith("chr") else "chr" + chrom
        if alternate in self.zarr_root:
            return alternate
        raise KeyError(f"chromosome {chrom!r} is absent from {self.zarr_path}")

    def _read_tokens(self, chrom: str, start: int, end: int, strand: str) -> np.ndarray:
        if end - start != self.sequence_length:
            raise ValueError(
                f"expected a {self.sequence_length}-base window, got {chrom}:{start}-{end}"
            )
        array = self.zarr_root[self._resolve_chrom(chrom)]
        n_species = int(array.shape[1])
        clipped_start = max(start, 0)
        clipped_end = min(end, int(array.shape[0]))
        ids = np.zeros((self.sequence_length, n_species), dtype=np.uint8)
        if clipped_end > clipped_start:
            raw = np.asarray(array[clipped_start:clipped_end])
            if raw.dtype == np.dtype("uint8"):
                raw_bytes = raw
            elif raw.dtype == np.dtype("S1"):
                raw_bytes = raw.view(np.uint8).reshape(raw.shape)
            else:
                raise TypeError(
                    f"unsupported alignment dtype {raw.dtype}; expected S1 or ASCII-encoded uint8"
                )
            offset = clipped_start - start
            ids[offset : offset + len(raw)] = TOKEN_TABLE[raw_bytes]
        if strand == "-":
            ids = COMPLEMENT_IDS[ids[::-1]].copy()
        elif strand != "+":
            raise ValueError(f"unsupported strand {strand!r}")
        return ids

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[int(index)]
        start, end = int(row["start"]), int(row["end"])
        result = {
            "source_ids": torch.from_numpy(
                self._read_tokens(row["chrom"], start, end, str(row["strand"]))
            ),
            "row_index": torch.tensor(int(index), dtype=torch.int64),
        }
        if self.use_aux_features:
            for key, numpy_dtype, torch_dtype in (
                ("lowercase", np.bool_, torch.bool),
                ("phyloP", np.float32, torch.float32),
                ("phastCons", np.float32, torch.float32),
            ):
                # Hugging Face Datasets exposes nullable Arrow list elements
                # as ``None``. NumPy's float conversion restores the original
                # BigWig NaN semantics expected by build_auxiliary_features.
                values = torch.from_numpy(np.asarray(row[key], dtype=numpy_dtype)).to(
                    dtype=torch_dtype
                )
                if values.shape != (self.sequence_length,):
                    raise ValueError(
                        f"{key} at row {index} has shape {tuple(values.shape)}, "
                        f"expected ({self.sequence_length},)"
                    )
                result[key] = values
        return result


# Import compatibility for scripts written against the original TAIR10 name.
TairAlignmentDataset = AlignmentDataset


def collate_alignment_rows(rows: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    return {key: torch.stack([row[key] for row in rows]) for key in rows[0]}


def max_smooth(values: torch.Tensor, window_size: int = 7) -> torch.Tensor:
    """Centered maximum smoothing, matching ``gpn.star.utils.max_smooth``."""
    if window_size % 2 != 1:
        raise ValueError("maximum-smoothing window must be odd")
    values = torch.nan_to_num(values.float(), nan=0.0)
    padded = torch.nn.functional.pad(values[:, None, :], (window_size // 2,) * 2)
    return torch.nn.functional.max_pool1d(padded, kernel_size=window_size, stride=1)[:, 0]


def build_auxiliary_features(
    raw_batch: dict[str, torch.Tensor],
    *,
    num_targets: int,
    use_aux_features: bool,
    soft_masked_weight: float,
    weight_conserved: str,
    flip_nonconserved: float,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    batch_size, sequence_length = raw_batch["source_ids"].shape[:2]
    loss_weight = torch.ones((batch_size, sequence_length), dtype=torch.float32)
    flip_p = None
    if use_aux_features:
        phast_cons = max_smooth(raw_batch["phastCons"], 7)
        phylo_p = raw_batch["phyloP"].float()
        loss_weight[raw_batch["lowercase"].bool()] *= soft_masked_weight
        mode = weight_conserved.lower()
        if mode == "true":
            # np.fmax(phyloP, 1.0): NaN is replaced by the non-NaN operand.
            phylo_factor = torch.where(
                torch.isnan(phylo_p),
                torch.ones_like(phylo_p),
                torch.maximum(phylo_p, torch.ones_like(phylo_p)),
            )
            loss_weight *= phylo_factor
            loss_weight *= 0.1 + phast_cons
        elif mode == "neutral":
            phylo_factor = torch.maximum(
                1.0 + 5.0 * (1.0 - torch.abs(phylo_p)),
                torch.ones_like(phylo_p),
            )
            phylo_factor = torch.where(
                torch.isnan(phylo_factor), torch.ones_like(phylo_factor), phylo_factor
            )
            loss_weight *= phylo_factor
            loss_weight *= 1.1 - phast_cons
        elif mode != "false":
            raise ValueError(f"unknown conservation-weighting mode: {weight_conserved!r}")
        if flip_nonconserved > 0:
            flip_p = 0.5 * (phast_cons < flip_nonconserved).float()
    return loss_weight[:, :, None].expand(-1, -1, num_targets).clone(), flip_p


def stream_seed(base_seed: int, stream: int, step: int, rank: int) -> int:
    # Stateless streams make data augmentation exactly resumable, including
    # when DataLoader workers prefetch ahead of the training loop.
    modulus = 2**63 - 1
    return int((base_seed + 1_000_003 * stream + 9_999_991 * step + 104_729 * rank) % modulus)


def sample_and_mask_batch(
    raw_batch: dict[str, torch.Tensor],
    *,
    clade_dict: dict[int, set[int]],
    clade_labels: torch.Tensor,
    num_targets: int,
    mlm_probability: float,
    use_aux_features: bool,
    soft_masked_weight: float,
    weight_conserved: str,
    flip_nonconserved: float,
    seed: int,
    host_batch_implementation: str = "legacy",
) -> dict[str, torch.Tensor]:
    if host_batch_implementation == "legacy":
        source_ids = raw_batch["source_ids"].to(torch.int64)
    elif host_batch_implementation == "compact":
        source_ids = raw_batch["source_ids"].to(torch.uint8)
    else:
        raise ValueError(f"unknown host batch implementation: {host_batch_implementation}")
    batch_size, sequence_length, n_species = source_ids.shape
    if len(clade_labels) != n_species:
        raise ValueError(f"alignment has {n_species} species but phylogeny has {len(clade_labels)}")
    first_clade = set(clade_dict[0])
    all_clades = (
        np.arange(1, len(clade_dict), dtype=np.int64)
        if first_clade == {0}
        else np.arange(len(clade_dict), dtype=np.int64)
    )
    if len(all_clades) == 0:
        raise ValueError("phylogeny has no non-reference clades to sample")
    rng = np.random.default_rng(seed)
    target_species_np = np.zeros((batch_size, num_targets), dtype=np.int64)
    replace = len(all_clades) < num_targets - 1
    for batch_index in range(batch_size):
        target_clades = rng.choice(all_clades, size=num_targets - 1, replace=replace)
        for target_index, clade_id in enumerate(target_clades, start=1):
            candidates = sorted(set(clade_dict[int(clade_id)]) - {0})
            if not candidates:
                raise ValueError(f"clade {clade_id} contains no non-reference species")
            target_species_np[batch_index, target_index] = int(rng.choice(candidates))
    target_species = torch.from_numpy(target_species_np)
    gather_index = target_species[:, None, :].expand(-1, sequence_length, -1)
    input_ids = torch.gather(source_ids, 2, gather_index)

    loss_weight, flip_p = build_auxiliary_features(
        raw_batch,
        num_targets=num_targets,
        use_aux_features=use_aux_features,
        soft_masked_weight=soft_masked_weight,
        weight_conserved=weight_conserved,
        flip_nonconserved=flip_nonconserved,
    )
    generator = torch.Generator().manual_seed(seed)
    num_clades = int(clade_labels.unique().numel())
    masked_clades = (
        torch.rand((batch_size, sequence_length, num_clades), generator=generator) < mlm_probability
    )
    target_clades = clade_labels[target_species]
    masked_targets = torch.gather(
        masked_clades,
        2,
        target_clades[:, None, :].expand(-1, sequence_length, -1),
    )
    masked_targets &= input_ids.ne(0)

    # Labels need the negative ignore index; model inputs remain compact bytes
    # until the embedding module's existing int32 cast.
    labels = input_ids.to(torch.int64)
    masked_inputs = input_ids.clone()
    replace_mask = (torch.rand(masked_inputs.shape, generator=generator) < 0.9) & masked_targets
    masked_inputs[replace_mask] = 5

    if flip_p is not None:
        flip_mask = (torch.rand(flip_p.shape, generator=generator) < flip_p)[
            :, :, None
        ] & masked_targets
        random_labels = torch.randint(1, 5, labels.shape, dtype=labels.dtype, generator=generator)
        labels[flip_mask] = random_labels[flip_mask]

    if host_batch_implementation == "compact":
        clade_ids = torch.arange(num_clades, dtype=target_clades.dtype)
        target_clade_match = target_clades[:, :, None] == clade_ids[None, None, :]
        masked_source_clades = (
            masked_targets[:, :, :, None] & target_clade_match[:, None, :, :]
        ).any(dim=2)
        masked_sources_bool = torch.gather(
            masked_source_clades,
            2,
            clade_labels[None, None, :].expand(batch_size, sequence_length, -1),
        )
    else:
        source_clade_match = target_clades[:, :, None] == clade_labels[None, None, :]
        masked_sources_bool = (
            masked_targets[:, :, :, None] & source_clade_match[:, None, :, :]
        ).any(dim=2)
    masked_sources = source_ids.clone()
    masked_sources[masked_sources_bool] = 5
    labels[~masked_targets] = -100
    loss_weight_sum = loss_weight.masked_fill(~masked_targets, 0).sum()
    return {
        "input_ids": masked_inputs,
        "source_ids": masked_sources,
        "target_species": target_species,
        "labels": labels,
        "loss_weight": loss_weight,
        # This host scalar lets the trainer normalize a buffered accumulation
        # group as one weighted batch without retaining multiple device graphs.
        "loss_weight_sum": loss_weight_sum,
        "masked_tokens": masked_targets.sum(),
    }


def build_optimizer(
    model: nn.Module,
    *,
    learning_rate: float,
    weight_decay: float,
    fused: bool = False,
) -> torch.optim.AdamW:
    no_decay_ids: set[int] = set()
    decay_ids: set[int] = set()
    for module in model.modules():
        if isinstance(
            module,
            (nn.LayerNorm, G.GPNStarPackedLayerNoDecay),
        ):
            no_decay_ids.update(id(parameter) for parameter in module.parameters(recurse=False))
        if isinstance(module, G.GPNStarPackedEncoderFIRE):
            decay_ids.update(id(parameter) for parameter in module.parameters(recurse=False))
    if no_decay_ids & decay_ids:
        raise AssertionError("a packed encoder bank cannot be both decay and no-decay")
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in no_decay_ids or name.endswith(".bias"):
            no_decay.append(parameter)
        elif id(parameter) in decay_ids:
            decay.append(parameter)
        else:
            decay.append(parameter)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False if fused else None,
        fused=fused,
    )


def validated_gradient_bucket_roots(
    gradients: Iterable[torch.Tensor],
) -> tuple[list[torch.Tensor] | None, str | None]:
    """Prove that dense gradient views exactly partition their bucket roots."""
    gradients = list(gradients)
    if not gradients:
        return None, "there are no gradients to scale"
    groups: dict[int, tuple[torch.Tensor, list[tuple[int, int]]]] = {}
    for gradient in gradients:
        if gradient.layout != torch.strided or not gradient.is_contiguous():
            return None, "a gradient is sparse or noncontiguous"
        root = gradient._base
        if root is None:
            return None, "a gradient has no bucket-view base"
        if (
            root.ndim != 1
            or root.layout != torch.strided
            or not root.is_contiguous()
            or root.dtype != gradient.dtype
            or root.device != gradient.device
            or not torch._C._is_alias_of(gradient, root)
        ):
            return None, "a gradient base is not a compatible flat bucket"
        relative_offset = gradient.storage_offset() - root.storage_offset()
        end = relative_offset + gradient.numel()
        if relative_offset < 0 or end > root.numel():
            return None, "a gradient view lies outside its bucket"
        key = int(root._cdata)
        if key not in groups:
            groups[key] = (root, [])
        groups[key][1].append((relative_offset, end))

    roots = []
    for root, spans in groups.values():
        cursor = 0
        for start, end in sorted(spans):
            if start != cursor or end <= start:
                return None, "gradient views leave a gap or overlap in a bucket"
            cursor = end
        if cursor != root.numel():
            return None, "gradient views do not cover their complete bucket"
        roots.append(root)
    for index, root in enumerate(roots):
        for other in roots[index + 1 :]:
            if torch._C._is_alias_of(root, other):
                return None, "distinct bucket roots alias each other"
    return roots, None


def scale_gradient_bucket_roots(roots: Iterable[torch.Tensor], coefficient: torch.Tensor) -> None:
    """Use the same foreach kernel as parameter scaling on fewer flat roots."""
    grouped: dict[tuple[torch.device, torch.dtype], list[torch.Tensor]] = {}
    for root in roots:
        grouped.setdefault((root.device, root.dtype), []).append(root)
    for (device, _), device_roots in grouped.items():
        torch._foreach_mul_(device_roots, coefficient.to(device))


@torch.no_grad()
def clip_gradients(
    parameters: Iterable[torch.Tensor],
    max_norm: float,
    *,
    implementation: str,
    device_type: str,
    scaling: str = "parameters",
    bucket_state: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Clip a gradient norm with the selected tensor-kernel implementation."""
    flat_bucket_norm = implementation == "flat_bucket"
    if implementation in {"foreach", "flat_bucket"}:
        foreach: bool | None = True
    elif implementation == "scalar":
        # Preserve the established CPU auto-selection while keeping Neuron on
        # its proven scalar path unless the foreach candidate is explicit.
        foreach = False if device_type == "neuron" else None
    else:
        raise ValueError(f"unknown gradient clipping implementation: {implementation}")
    parameters = list(parameters)
    if scaling == "parameters":
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm, foreach=foreach)
    if scaling not in {"bucket_auto", "bucket_required"}:
        raise ValueError(f"unknown gradient clipping scaling: {scaling}")
    if bucket_state is None:
        raise ValueError("bucket clipping scaling requires process-local state")

    gradients = [parameter.grad for parameter in parameters if parameter.grad is not None]
    roots, reason = validated_gradient_bucket_roots(gradients)
    if roots is None and scaling == "bucket_required" and bool(bucket_state.get("ddp_active")):
        raise RuntimeError(f"required DDP gradient-bucket scaling is unavailable: {reason}")
    norm_tensors = roots if flat_bucket_norm and roots is not None else gradients
    total_norm = torch.nn.utils.get_total_norm(norm_tensors, foreach=foreach)
    coefficient = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
    updates_seen = int(bucket_state.get("updates_seen", 0))
    if roots is not None:
        scale_gradient_bucket_roots(roots, coefficient)
        bucket_state.update(
            {
                "active": True,
                "reason": None,
                "root_count": len(roots),
                "gradient_count": len(gradients),
                "element_count": sum(root.numel() for root in roots),
            }
        )
    else:
        torch.nn.utils.clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=foreach)
        bucket_state.update(
            {
                "active": False,
                "reason": reason,
                "root_count": 0,
                "gradient_count": len(gradients),
                "element_count": sum(gradient.numel() for gradient in gradients),
            }
        )
    bucket_state["updates_seen"] = updates_seen + 1
    return total_norm


def freeze_inactive_singleton_modules(model: G.GPNStarForMaskedLM) -> bool:
    if not all(len(species) == 1 for species in model.model.phylo_info.clade_dict.values()):
        return False
    for module in (
        model.model.source_embedding.attn_pool,
        model.model.source_embedding.embed_positions,
    ):
        for parameter in module.parameters():
            parameter.requires_grad_(False)
    return True


def choose_device(requested: str, local_rank: int) -> tuple[torch.device, str]:
    if requested == "auto":
        requested = "neuron" if hasattr(torch, "neuron") else "cpu"
    if requested == "neuron":
        if not hasattr(torch, "neuron"):
            raise RuntimeError("native torch-neuronx is not installed")
        torch.neuron.set_device(local_rank)
        return torch.device(f"neuron:{local_rank}"), "neuron"
    return torch.device("cpu"), "cpu"


def one_thread_application_affinity(local_rank: int) -> tuple[str, frozenset[int]]:
    """Return the application CPUs local to a Trn2 LNC2 rank's Neuron device."""
    if not 0 <= local_rank < 64:
        raise ValueError("--neuron-one-thread-per-core requires Trn2 LNC2 local ranks 0-63")
    if local_rank < 16 or local_rank >= 48:
        return (
            ONE_THREAD_NODE1_APPLICATION_CPU_MASK,
            ONE_THREAD_NODE1_APPLICATION_CPUS,
        )
    return ONE_THREAD_NODE0_APPLICATION_CPU_MASK, ONE_THREAD_NODE0_APPLICATION_CPUS


def configure_neuron_process_affinity(args: argparse.Namespace) -> None:
    """Pin all existing application threads before the Neuron runtime starts."""
    if not bool(getattr(args, "neuron_one_thread_per_core", False)):
        return
    if not args.torch_compile:
        raise ValueError("--neuron-one-thread-per-core requires --torch-compile")
    requested_device = args.device
    if requested_device == "auto":
        requested_device = "neuron" if hasattr(torch, "neuron") else "cpu"
    if requested_device != "neuron":
        raise ValueError("--neuron-one-thread-per-core requires --device neuron")

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    local_mask, local_cpus = one_thread_application_affinity(local_rank)
    inherited_affinity = frozenset(os.sched_getaffinity(0))
    if inherited_affinity != ONE_THREAD_APPLICATION_CPUS:
        raise ValueError(
            "process CPU affinity does not match the guarded one-thread-per-core "
            f"application mask {ONE_THREAD_APPLICATION_CPU_MASK} before rank pinning"
        )

    # torchrun imports PyTorch before executing this file. Pin every thread that
    # already exists, then the main thread's mask is inherited by future data,
    # compiler, Gloo, and runtime application threads. The runtime proxy override
    # remains disjoint and is applied independently by libnrt.
    os.sched_setaffinity(0, local_cpus)
    for _attempt in range(4):
        task_ids = sorted(
            int(raw_task_id)
            for raw_task_id in os.listdir("/proc/self/task")
            if raw_task_id.isdigit()
        )
        for task_id in task_ids:
            try:
                os.sched_setaffinity(task_id, local_cpus)
            except (FileNotFoundError, ProcessLookupError):
                # A transient import helper can exit while tasks are listed.
                continue
        mismatched_task_ids = []
        for raw_task_id in os.listdir("/proc/self/task"):
            if not raw_task_id.isdigit():
                continue
            task_id = int(raw_task_id)
            try:
                if frozenset(os.sched_getaffinity(task_id)) != local_cpus:
                    mismatched_task_ids.append(task_id)
            except (FileNotFoundError, ProcessLookupError):
                continue
        if not mismatched_task_ids:
            break
    else:
        raise ValueError(
            "failed to install the guarded one-thread-per-core rank-local "
            f"application mask {local_mask} on tasks {mismatched_task_ids}"
        )
    actual_affinity = frozenset(os.sched_getaffinity(0))
    if actual_affinity != local_cpus:
        raise ValueError(
            "failed to install the guarded one-thread-per-core rank-local "
            f"application mask {local_mask}"
        )
    os.environ["GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK"] = local_mask


def validate_neuron_runtime_contract(args: argparse.Namespace) -> None:
    """Require the complete guarded-launcher contract before runtime startup."""
    requested_runtime_mode = bool(getattr(args, "neuron_one_thread_per_core", False))
    expected_runtime_value = "1" if requested_runtime_mode else None
    actual_runtime_value = os.environ.get("NEURON_RT_ONE_THREAD_PER_CORE")
    if actual_runtime_value != expected_runtime_value:
        raise ValueError(
            "NEURON_RT_ONE_THREAD_PER_CORE does not match "
            "--neuron-one-thread-per-core; use the guarded launcher"
        )
    if not requested_runtime_mode:
        return

    mismatches = {
        name: (os.environ.get(name), expected)
        for name, expected in ONE_THREAD_RUNTIME_ENV.items()
        if os.environ.get(name) != expected
    }
    if mismatches:
        details = ", ".join(
            f"{name}={actual!r} (expected {expected!r})"
            for name, (actual, expected) in sorted(mismatches.items())
        )
        raise ValueError(f"invalid one-thread-per-core runtime contract: {details}")
    unexpected = {
        name: os.environ[name]
        for name in ONE_THREAD_RUNTIME_ENV_MUST_BE_UNSET
        if name in os.environ
    }
    if unexpected:
        details = ", ".join(f"{name}={value!r}" for name, value in sorted(unexpected.items()))
        raise ValueError(f"invalid one-thread-per-core runtime contract: {details}")
    actual_affinity = frozenset(os.sched_getaffinity(0))
    if actual_affinity != ONE_THREAD_APPLICATION_CPUS:
        raise ValueError(
            "process CPU affinity does not match the guarded one-thread-per-core "
            f"application mask {ONE_THREAD_APPLICATION_CPU_MASK}"
        )


def prepare_neuron_compiler(args: argparse.Namespace) -> str | None:
    """Validate native compilation before distributed setup creates run state."""
    validate_neuron_runtime_contract(args)
    if not args.torch_compile:
        return None
    requested_device = args.device
    if requested_device == "auto":
        requested_device = "neuron" if hasattr(torch, "neuron") else "cpu"
    if requested_device != "neuron":
        raise ValueError("--torch-compile requires --device neuron (or Neuron auto-detection)")

    # Launchers often invoke the environment's Python by absolute path without
    # activating that environment.  The backend uses execvp("neuronx-cc"), so
    # prefer the compiler installed beside the active interpreter explicitly.
    environment_bin = str(Path(sys.executable).resolve().parent)
    path_entries = os.environ.get("PATH", "").split(os.pathsep)
    os.environ["PATH"] = os.pathsep.join(
        [environment_bin, *(entry for entry in path_entries if entry != environment_bin)]
    )
    compiler = shutil.which("neuronx-cc")
    if compiler is None:
        raise RuntimeError(
            "--torch-compile requires neuronx-cc on PATH; expected it beside "
            f"the active Python in {environment_bin}"
        )
    # The in-process service forks after PyTorch has created worker threads;
    # local compilation avoids that deadlock-prone path and uses the same cache.
    os.environ["NEURON_COMPILE_SERVICE"] = "0"
    os.environ["TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION"] = "1"
    return compiler


def configure_neuron_host_threads(args: argparse.Namespace) -> None:
    """Constrain host pools for one-process-per-NeuronCore launches."""
    requested_device = args.device
    if requested_device == "auto":
        requested_device = "neuron" if hasattr(torch, "neuron") else "cpu"
    if not args.torch_compile or requested_device != "neuron":
        return

    if torch.get_num_threads() != 1:
        torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def compile_neuron_forward(model: nn.Module) -> nn.Module:
    """Compile in place without changing module or checkpoint key structure."""
    model.forward = torch.compile(
        model.forward,
        backend="neuron",
        fullgraph=True,
        dynamic=False,
    )
    return model


def setup_distributed(
    requested_device: str,
) -> tuple[int, int, int, torch.device, str, dist.ProcessGroup | None]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device, device_type = choose_device(requested_device, local_rank)
    metric_group = None
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="neuron" if device_type == "neuron" else "gloo")
    if world_size > 1 and device_type == "neuron":
        # DDP gradients use the native Neuron backend. Tiny ad-hoc Neuron
        # all-reduces compile a separate HLO collective and can stall in native
        # eager mode, so scalar monitoring uses a CPU/Gloo side group.
        metric_group = dist.new_group(backend="gloo")
    return rank, local_rank, world_size, device, device_type, metric_group


def neuron_bf16_compress_hook(process_group, bucket):
    """Use PyTorch's BF16 DDP compression on the Neuron process group.

    DDP's registration guard recognizes only CUDA/NCCL and XPU/XCCL, while
    Neuron exposes its collectives through PrivateUse1.  The underlying hook is
    backend-generic; this distinct name avoids the device-family-only guard so
    a bounded distributed probe can validate Neuron's BF16 all-reduce support.
    """
    from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import (
        bf16_compress_hook,
    )

    return bf16_compress_hook(process_group, bucket)


def loss_normalization_rank_groups(world_size: int, replicas: int) -> tuple[tuple[int, ...], ...]:
    """Partition ranks so each group reconstructs one original DDP replica."""
    if replicas < 1:
        raise ValueError("loss-normalization replicas must be positive")
    if world_size < replicas or world_size % replicas:
        raise ValueError(
            f"world_size={world_size} must be divisible by and at least "
            f"loss_normalization_replicas={replicas}"
        )
    return tuple(tuple(range(group, world_size, replicas)) for group in range(replicas))


def setup_loss_normalization_group(
    *, world_size: int, rank: int, replicas: int
) -> tuple[int, int, dist.ProcessGroup | None]:
    """Create this rank's interleaved CPU group for denominator reductions."""
    # A one-rank compile gate cannot reproduce the distributed objective, but
    # still needs to compile the exact full-run argument set. Emulate one
    # effective replica there; every distributed launch is validated strictly.
    if world_size == 1:
        return 1, 1, None
    groups = loss_normalization_rank_groups(world_size, replicas)
    group_size = len(groups[0])
    if group_size == 1:
        return replicas, group_size, None
    active_group = None
    for group_index, ranks in enumerate(groups):
        process_group = dist.new_group(ranks=list(ranks), backend="gloo")
        if group_index == rank % replicas:
            active_group = process_group
    if active_group is None:
        raise AssertionError(f"rank {rank} was not assigned a loss-normalization group")
    return replicas, group_size, active_group


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def synchronize(device_type: str) -> None:
    if device_type == "neuron":
        import torch_neuronx

        torch_neuronx.synchronize()


def schedule_host_scalars(
    values: Iterable[torch.Tensor], *, device_type: str
) -> list[torch.Tensor]:
    """Enqueue scalar D2H copies without draining the device."""
    non_blocking = device_type == "neuron"
    return [value.detach().float().to("cpu", non_blocking=non_blocking) for value in values]


def materialize_scheduled_host_scalars(
    pending: Iterable[torch.Tensor], *, device_type: str, synchronize_first: bool = True
) -> list[float]:
    """Fence pending D2H copies once, then read their host storage."""
    pending = list(pending)
    if synchronize_first:
        synchronize(device_type)
    return [float(value) for value in pending]


def materialize_host_scalars(values: Iterable[torch.Tensor], *, device_type: str) -> list[float]:
    """Copy device scalars together, then pay one host synchronization."""
    pending = schedule_host_scalars(values, device_type=device_type)
    # TorchNeuron's nonblocking D2H path owns pinned host storage. Do not read
    # any pending value until every stream on this rank's device has completed.
    return materialize_scheduled_host_scalars(pending, device_type=device_type)


def schedule_update_losses(
    step_losses: list[tuple[int, torch.Tensor]],
    *,
    device_type: str,
    batch_transfer: bool = False,
) -> list[tuple[int, torch.Tensor]]:
    """Enqueue ordered loss copies whose pinned host storage remains owned here."""
    if not step_losses:
        return []
    if batch_transfer:
        data_steps, device_losses = zip(*step_losses, strict=True)
        device_batch = torch.stack(tuple(loss.detach().float() for loss in device_losses), dim=0)
        host_batch = device_batch.to("cpu", non_blocking=device_type == "neuron")
        return list(zip(data_steps, host_batch.unbind(0), strict=True))

    pending = schedule_host_scalars((loss for _, loss in step_losses), device_type=device_type)
    return [
        (data_step, host_loss)
        for (data_step, _), host_loss in zip(step_losses, pending, strict=True)
    ]


def materialize_scheduled_update_losses(
    step_losses: list[tuple[int, torch.Tensor]],
    *,
    device_type: str,
    synchronize_first: bool = True,
) -> list[float]:
    """Fence, materialize, and validate scheduled losses in data-step order."""
    values = materialize_scheduled_host_scalars(
        (loss for _, loss in step_losses),
        device_type=device_type,
        synchronize_first=synchronize_first,
    )
    for (data_step, _), value in zip(step_losses, values, strict=True):
        if not math.isfinite(value):
            raise RuntimeError(f"non-finite loss at data step {data_step}: {value}")
    return values


def materialize_update_losses(
    step_losses: list[tuple[int, torch.Tensor]], *, device_type: str
) -> list[float]:
    """Materialize and validate microbatch losses in original data-step order."""
    return materialize_scheduled_update_losses(
        schedule_update_losses(step_losses, device_type=device_type),
        device_type=device_type,
    )


def reduce_host_metrics(
    values: Iterable[float],
    *,
    world_size: int,
    metric_group: dist.ProcessGroup | None,
) -> torch.Tensor:
    totals = torch.tensor(list(values), dtype=torch.float64)
    if world_size > 1:
        dist.all_reduce(totals, op=dist.ReduceOp.SUM, group=metric_group)
    return totals


def autocast_context(device_type: str, precision: str):
    if precision != "bf16":
        return contextlib.nullcontext()
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16)


def unwrap_model(model: nn.Module) -> nn.Module:
    return model.module if isinstance(model, DistributedDataParallel) else model


def move_to_cpu(value: Any) -> Any:
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: move_to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [move_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(move_to_cpu(item) for item in value)
    return value


def atomic_torch_save(value: Any, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    torch.save(value, temporary)
    os.replace(temporary, path)


def capture_rng_state(
    device_type: str,
    device: torch.device,
    *,
    fast_dropout_rng: bool = False,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if device_type == "neuron":
        state["neuron"] = torch.neuron.get_rng_state(device)
        if fast_dropout_rng:
            fast_state = G.capture_fast_dropout_rng_state(device)
            # Exercise the restore-side kernel during every checkpoint, including
            # the cold compile gate, instead of discovering a restart-only
            # lowering problem after a long production run is interrupted.
            G.restore_fast_dropout_rng_state(fast_state, device)
            state["fast_dropout_gpsimd"] = fast_state
    return move_to_cpu(state)


def restore_rng_state(
    state: dict[str, Any],
    device_type: str,
    device: torch.device,
    *,
    fast_dropout_rng: bool = False,
) -> None:
    # TorchNeuron's default device-state setter also resets the process's CPU
    # Torch generator. Restore accelerator state first, then make the saved host
    # generators authoritative so a new process has the same complete RNG state
    # as an uninterrupted process.
    if device_type == "neuron" and "neuron" in state:
        torch.neuron.set_rng_state(state["neuron"], device)
    if device_type == "neuron" and fast_dropout_rng:
        fast_state = state.get("fast_dropout_gpsimd")
        if fast_state is None:
            raise RuntimeError("checkpoint lacks full fast-dropout GPSIMD state")
        G.restore_fast_dropout_rng_state(fast_state, device)
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def checkpoint_step(path: Path) -> int | None:
    match = CHECKPOINT_RE.match(path.name)
    if match and (path / "COMPLETE").is_file():
        return int(match.group(1))
    return None


def list_checkpoints(output_dir: Path) -> list[tuple[int, Path]]:
    checkpoints = []
    if output_dir.is_dir():
        for path in output_dir.iterdir():
            step = checkpoint_step(path)
            if step is not None:
                checkpoints.append((step, path))
    return sorted(checkpoints)


def resolve_resume_checkpoint(output_dir: Path, requested: str) -> Path | None:
    if requested.lower() in {"none", "false", "no"}:
        return None
    if requested == "auto":
        checkpoints = list_checkpoints(output_dir)
        return checkpoints[-1][1] if checkpoints else None
    path = Path(requested).resolve()
    if checkpoint_step(path) is None:
        raise ValueError(f"not a complete checkpoint: {path}")
    if path.parent != output_dir.resolve():
        raise ValueError(
            "cross-directory resume is not supported because retained best-checkpoint "
            f"state belongs to the original run: checkpoint={path}, output={output_dir}"
        )
    return path


def validate_output_directory(output_dir: Path, resume: Path | None) -> None:
    """Reject a scratch run that could collide with stale run artifacts."""
    if resume is None and output_dir.is_dir() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"output directory is not empty and no checkpoint was selected: {output_dir}. "
            "Use --resume-from-checkpoint auto for the same run or choose a new directory."
        )


def build_run_identity(args: argparse.Namespace, world_size: int) -> dict[str, Any]:
    identity: dict[str, Any] = {"world_size": int(world_size)}
    for name in RUN_IDENTITY_FIELDS:
        value = getattr(args, name, None)
        if name in RUN_IDENTITY_PATH_FIELDS and value is not None:
            value = str(Path(value).resolve())
        identity[name] = value
    identity["loss_normalization_layout"] = LOSS_NORMALIZATION_LAYOUT
    if args.torch_compile:
        # These settings can change generated code or its numerical trajectory;
        # cache location and service plumbing deliberately are not identity-bound.
        identity.update(
            neuron_cc_flags=os.environ.get("NEURON_CC_FLAGS", ""),
            neuron_compiler_opt_level=os.environ.get("NEURON_COMPILER_OPT_LEVEL", ""),
            neuron_logical_nc_config=os.environ.get("NEURON_LOGICAL_NC_CONFIG", ""),
        )
    if args.fast_dropout_rng:
        identity["fast_dropout_rng_version"] = G.FAST_DROPOUT_RNG_VERSION
    return identity


def run_identity_fingerprint(identity: dict[str, Any]) -> str:
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_model_bundle(model: nn.Module, directory: Path) -> None:
    raw_model = unwrap_model(model)
    config = raw_model.config.to_dict()
    metadata_value = getattr(raw_model.config, "phylo_metadata_path", None)
    species_value = getattr(raw_model.config, "phylo_species_tsv", None)
    metadata_source = Path(metadata_value) if metadata_value else None
    species_source = Path(species_value) if species_value else None
    config["phylo_dist_path"] = "phylo_dist"
    if metadata_source is not None and metadata_source.is_file():
        config["phylo_metadata_path"] = "phylo_dist/metadata.json"
    if species_source is not None and species_source.is_file():
        config["phylo_species_tsv"] = "phylo_dist/species.tsv"
    (directory / "config.json").write_text(
        json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    # Match the released/Hugging Face checkpoint layout. The current
    # transformers RoFormer head exposes decoder.bias and predictions.bias as
    # one tied parameter after our compatibility shim; the released checkpoint
    # stores only predictions.bias, so omit the alias before safetensors writes.
    from safetensors.torch import save_file

    model_state = move_to_cpu(raw_model.state_dict())
    model_state.pop("cls.predictions.decoder.bias", None)
    save_file(
        model_state,
        str(directory / "model.safetensors"),
        metadata={"format": "pt"},
    )
    phylo_output = directory / "phylo_dist"
    phylo_output.mkdir(exist_ok=True)
    # These arrays are intentionally plain (non-state-dict) phylogeny metadata
    # in upstream GPN-Star. Serialize them from the live model rather than from
    # config.phylo_dist_path: an auto-resumed model may point at an older
    # checkpoint that checkpoint rotation is about to remove.
    np.save(
        phylo_output / "pairwise.npy",
        raw_model.model.phylo_info.phylo_dist_pairwise.detach().cpu().numpy(),
    )
    np.save(
        phylo_output / "in_clade.npy",
        raw_model.model.phylo_info.in_clade_phylo_dist.detach().cpu().numpy(),
    )
    if metadata_source is not None and metadata_source.is_file():
        shutil.copy2(metadata_source, phylo_output / "metadata.json")
    if species_source is not None and species_source.is_file():
        shutil.copy2(species_source, phylo_output / "species.tsv")
    (directory / "gpn_tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "Tokenizer", "vocab": "-ACGT?"}, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def rotate_checkpoints(output_dir: Path, total_limit: int, best_step: int | None) -> None:
    if total_limit < 1:
        return
    checkpoints = list_checkpoints(output_dir)
    if len(checkpoints) <= total_limit:
        return
    keep = {step for step, _ in checkpoints[-total_limit:]}
    if best_step is not None:
        keep.add(best_step)
    for step, path in checkpoints:
        if step not in keep:
            shutil.rmtree(path)


def save_checkpoint(
    *,
    output_dir: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    progress: dict[str, Any],
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device_type: str,
    device: torch.device,
) -> Path:
    step = int(progress["global_step"])
    final_path = output_dir / f"checkpoint-{step}"
    if checkpoint_step(final_path) == step:
        return final_path
    staging = output_dir / f".checkpoint-{step}.incomplete"
    if rank == 0:
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
    barrier(world_size)
    atomic_torch_save(
        capture_rng_state(
            device_type,
            device,
            fast_dropout_rng=args.fast_dropout_rng,
        ),
        staging / f"rng-rank-{rank}.pt",
    )
    barrier(world_size)
    if rank == 0:
        write_model_bundle(model, staging)
        state = {
            "optimizer": move_to_cpu(optimizer.state_dict()),
            "scheduler": scheduler.state_dict(),
            "progress": progress,
            "args": vars(args),
            "run_identity": build_run_identity(args, world_size),
        }
        state["run_identity_sha256"] = run_identity_fingerprint(state["run_identity"])
        atomic_torch_save(state, staging / "training_state.pt")
        (staging / "trainer_state.json").write_text(
            json.dumps(progress, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (staging / "COMPLETE").write_text("ok\n", encoding="utf-8")
        os.replace(staging, final_path)
        rotate_checkpoints(output_dir, args.save_total_limit, progress.get("best_step"))
    barrier(world_size)
    return final_path


def load_training_state(checkpoint: Path) -> dict[str, Any]:
    return torch.load(checkpoint / "training_state.pt", map_location="cpu", weights_only=False)


def load_model_state(model: nn.Module, checkpoint: Path) -> None:
    safe_path = checkpoint / "model.safetensors"
    if safe_path.is_file():
        from safetensors.torch import load_file

        state = load_file(str(safe_path), device="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        allowed_missing = {"cls.predictions.decoder.bias"}
    else:
        # Compatibility for any checkpoint made by an early development copy
        # of this trainer before standard HF serialization was enabled.
        state = torch.load(checkpoint / "model.pt", map_location="cpu", weights_only=True)
        missing, unexpected = model.load_state_dict(state, strict=True)
        allowed_missing = set()
    if set(missing) != allowed_missing or unexpected:
        raise RuntimeError(f"checkpoint model mismatch: missing={missing}, unexpected={unexpected}")


def validate_resume_compatibility(
    state: dict[str, Any], args: argparse.Namespace, world_size: int
) -> None:
    saved_identity = state.get("run_identity")
    if saved_identity is None:
        # Development checkpoints made before run identities were added still
        # receive the same strict field-by-field validation when their args are
        # available.
        saved_args = argparse.Namespace(**state.get("args", {}))
        saved_identity = build_run_identity(saved_args, state["progress"].get("world_size"))
    saved_fingerprint = state.get("run_identity_sha256")
    if saved_fingerprint is not None and saved_fingerprint != run_identity_fingerprint(
        saved_identity
    ):
        raise ValueError("checkpoint run identity fingerprint is invalid")
    # Fingerprint the original payload first.  Checkpoints written before the
    # optimized RNG flag existed implicitly used the native lane-zero path.
    saved_identity = dict(saved_identity)
    if saved_identity.get("fast_dropout_rng") is None:
        saved_identity["fast_dropout_rng"] = False
    if saved_identity.get("fused_adamw") is None:
        saved_identity["fused_adamw"] = False
    if saved_identity.get("ddp_bucket_cap_mb") is None:
        saved_identity["ddp_bucket_cap_mb"] = 25.0
    if saved_identity.get("gradient_clipping_scaling") is None:
        saved_identity["gradient_clipping_scaling"] = "parameters"
    if saved_identity.get("loss_normalization_implementation") is None:
        saved_identity["loss_normalization_implementation"] = "synchronous"
    if saved_identity.get("loss_materialization_implementation") is None:
        saved_identity["loss_materialization_implementation"] = "per_update"
    if saved_identity.get("host_batch_implementation") is None:
        saved_identity["host_batch_implementation"] = "legacy"
    if saved_identity.get("column_kv_implementation") is None:
        saved_identity["column_kv_implementation"] = "separate"
    if saved_identity.get("row_qk_implementation") is None:
        saved_identity["row_qk_implementation"] = "separate"
    if saved_identity.get("attention_pool_embedding_implementation") is None:
        saved_identity["attention_pool_embedding_implementation"] = "separate"
    if saved_identity.get("layer_norm_implementation") is None:
        saved_identity["layer_norm_implementation"] = "separate"
    if saved_identity.get("fire_parameter_implementation") is None:
        saved_identity["fire_parameter_implementation"] = "separate"
    if saved_identity.get("layer_bias_implementation") is None:
        saved_identity["layer_bias_implementation"] = "separate"
    if saved_identity.get("layer_no_decay_implementation") is None:
        saved_identity["layer_no_decay_implementation"] = "separate"
    if saved_identity.get("encoder_bank_implementation") is None:
        saved_identity["encoder_bank_implementation"] = "separate"
    if saved_identity.get("neuron_one_thread_per_core") is None:
        saved_identity["neuron_one_thread_per_core"] = False
    # Checkpoints created before Zarr v3 support came from the canonical
    # format-2, S1, unsharded alignment. Preserve their exact resume behavior
    # while ensuring that a v3 or differently sharded store is a new identity.
    if "msa_zarr_format" not in saved_identity:
        saved_identity["msa_zarr_format"] = 2
    if "msa_storage_dtype" not in saved_identity:
        saved_identity["msa_storage_dtype"] = "S1"
    if "msa_shard_shape" not in saved_identity:
        saved_identity["msa_shard_shape"] = None
    if "msa_base_encoding" not in saved_identity:
        saved_identity["msa_base_encoding"] = None
    current_identity = build_run_identity(args, world_size)
    required = {
        name: (saved_identity.get(name), current_identity.get(name)) for name in current_identity
    }
    mismatches = [
        f"{name}: checkpoint={old!r}, current={new!r}"
        for name, (old, new) in required.items()
        if old != new
    ]
    if mismatches:
        raise ValueError("incompatible resume configuration: " + "; ".join(mismatches))


def make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    rank: int,
    world_size: int,
    seed: int,
    shuffle: bool,
    drop_last: bool,
    num_workers: int,
) -> tuple[DataLoader, DistributedSampler]:
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle,
        seed=seed,
        drop_last=drop_last,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        sampler=sampler,
        drop_last=drop_last,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
        collate_fn=collate_alignment_rows,
        # DataLoader iterator construction otherwise consumes the global CPU
        # RNG even with zero workers, perturbing CPU-model dropout after a
        # mid-epoch resume. Dataset reads themselves are deterministic.
        generator=torch.Generator().manual_seed(seed + rank),
    )
    if len(loader) == 0:
        raise ValueError(
            f"dataset has too few rows ({len(dataset)}) for batch={batch_size}, "
            f"world_size={world_size}, drop_last={drop_last}"
        )
    return loader, sampler


def make_resumable_train_batch_iterator(
    dataset: Dataset,
    sampler: DistributedSampler,
    *,
    batch_size: int,
    start_batch: int,
) -> Iterator[dict[str, torch.Tensor]]:
    """Iterate from a batch cursor without rereading discarded dataset rows."""
    batch_sampler = BatchSampler(
        sampler,
        batch_size=batch_size,
        drop_last=True,
    )
    if start_batch < 0 or start_batch > len(batch_sampler):
        raise ValueError(
            f"invalid training batch cursor {start_batch}; loader has {len(batch_sampler)} batches"
        )
    remaining_indices = itertools.islice(batch_sampler, start_batch, None)
    return (
        collate_alignment_rows([dataset[int(index)] for index in batch_indices])
        for batch_indices in remaining_indices
    )


def prepare_train_update(
    raw_batches: Iterator[dict[str, torch.Tensor]],
    *,
    first_batch_index: int,
    first_data_step: int,
    accumulation_steps: int,
    usable_train_batches: int,
    base_seed: int,
    rank: int,
    masking_kwargs: dict[str, Any],
) -> list[PreparedTrainBatch] | None:
    """Load and mask one complete accumulation group with stateless seeds."""
    if first_batch_index >= usable_train_batches:
        return None
    if first_batch_index < 0:
        raise ValueError("first training batch index cannot be negative")
    if first_batch_index + accumulation_steps > usable_train_batches:
        raise AssertionError(
            "incomplete accumulation group: "
            f"first_batch={first_batch_index}, "
            f"accumulation_steps={accumulation_steps}, "
            f"usable_batches={usable_train_batches}"
        )

    group: list[PreparedTrainBatch] = []
    for offset in range(accumulation_steps):
        batch_index = first_batch_index + offset
        data_step = first_data_step + offset
        try:
            raw_batch = next(raw_batches)
        except StopIteration as exc:
            raise RuntimeError(
                f"training loader ended unexpectedly before batch {batch_index}"
            ) from exc
        masked = sample_and_mask_batch(
            raw_batch,
            seed=stream_seed(base_seed, 1, data_step, rank),
            **masking_kwargs,
        )
        group.append((batch_index, data_step, masked))
    return group


def reduce_update_loss_denominator(
    accumulation_group: list[PreparedTrainBatch],
    *,
    loss_group_size: int,
    loss_group: dist.ProcessGroup | None,
) -> float | None:
    """Reconstruct one logical replica's exact weighted-loss denominator."""
    if len(accumulation_group) == 1 and loss_group_size == 1:
        return None
    if loss_group_size < 1:
        raise ValueError("loss normalization group size must be positive")
    if loss_group_size > 1 and loss_group is None:
        raise ValueError("multi-rank loss normalization requires a process group")

    local_denominator = math.fsum(float(item[2]["loss_weight_sum"]) for item in accumulation_group)
    denominator_total = reduce_host_metrics(
        [local_denominator], world_size=loss_group_size, metric_group=loss_group
    )[0].item()
    if not math.isfinite(denominator_total) or denominator_total <= 0:
        raise RuntimeError(
            "accumulation loss-normalization group has a non-positive or non-finite "
            f"loss-weight sum: {denominator_total}"
        )
    return denominator_total / loss_group_size


def iter_prepared_train_updates(
    raw_batches: Iterator[dict[str, torch.Tensor]],
    *,
    first_batch_index: int,
    first_data_step: int,
    first_global_step: int,
    accumulation_steps: int,
    usable_train_batches: int,
    max_steps: int,
    eval_steps: int,
    save_steps: int,
    has_validation: bool,
    base_seed: int,
    rank: int,
    masking_kwargs: dict[str, Any],
    prefetch: bool,
    loss_normalization_implementation: str = "synchronous",
    loss_group_size: int = 1,
    loss_group: dist.ProcessGroup | None = None,
) -> Iterator[PreparedTrainUpdate]:
    """Yield updates sequentially while optionally preparing N+1 on a thread."""
    if loss_normalization_implementation not in {"synchronous", "prefetched"}:
        raise ValueError(
            f"unknown loss normalization implementation: {loss_normalization_implementation}"
        )
    if loss_normalization_implementation == "prefetched" and not prefetch:
        raise ValueError("prefetched loss normalization requires one-update host prefetch")

    executor = (
        ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpn-train-prefetch")
        if prefetch
        else None
    )
    pending: Future[PreparedTrainUpdate | None] | None = None

    def prepare(batch_index: int, data_step: int) -> PreparedTrainUpdate | None:
        group = prepare_train_update(
            raw_batches,
            first_batch_index=batch_index,
            first_data_step=data_step,
            accumulation_steps=accumulation_steps,
            usable_train_batches=usable_train_batches,
            base_seed=base_seed,
            rank=rank,
            masking_kwargs=masking_kwargs,
        )
        if group is None:
            return None
        denominator = None
        if loss_normalization_implementation == "prefetched":
            denominator = reduce_update_loss_denominator(
                group,
                loss_group_size=loss_group_size,
                loss_group=loss_group,
            )
        return group, denominator

    try:
        if executor is None:
            current = prepare(first_batch_index, first_data_step)
        else:
            current = executor.submit(prepare, first_batch_index, first_data_step).result()
        update_offset = 0
        while current is not None:
            current_group, _ = current
            end_batch = current_group[-1][0] + 1
            end_data_step = current_group[-1][1] + 1
            completed_global_step = first_global_step + update_offset + 1
            epoch_tail = end_batch >= usable_train_batches
            final_update = completed_global_step >= max_steps
            eval_due = (
                bool(eval_steps) and has_validation and completed_global_step % eval_steps == 0
            )
            save_due = completed_global_step % save_steps == 0
            checkpoint_fence = eval_due or save_due or final_update

            if executor is not None and not checkpoint_fence and not epoch_tail:
                pending = executor.submit(prepare, end_batch, end_data_step)
            try:
                yield current
            except BaseException:
                if pending is not None:
                    pending.cancel()
                raise

            update_offset += 1
            if final_update or epoch_tail:
                current = None
            elif pending is not None:
                completed = pending
                pending = None
                current = completed.result()
            elif executor is None:
                current = prepare(end_batch, end_data_step)
            else:
                # A checkpoint/evaluation fence completed while no host work
                # was outstanding. Start the next preparation only afterward.
                current = executor.submit(prepare, end_batch, end_data_step).result()
    finally:
        if pending is not None:
            pending.cancel()
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)


def move_model_batch(
    batch: dict[str, torch.Tensor], device: torch.device
) -> dict[str, torch.Tensor]:
    # The installed TorchNeuron runtime copies ordinary CPU sources into an
    # owned bounce buffer before returning from a nonblocking transfer. This
    # keeps DataLoader/masking tensors safe while allowing input writes to
    # overlap the preceding microbatch's device execution.
    non_blocking = device.type == "neuron"
    return {
        key: value.to(device, non_blocking=non_blocking)
        for key, value in batch.items()
        if key
        in {
            "input_ids",
            "source_ids",
            "target_species",
            "labels",
            "loss_weight",
            "loss_denominator",
        }
    }


@torch.no_grad()
def evaluate(
    *,
    model: nn.Module,
    loader: DataLoader,
    sampler: DistributedSampler,
    args: argparse.Namespace,
    rank: int,
    world_size: int,
    device: torch.device,
    device_type: str,
    global_step: int,
    clade_dict: dict[int, set[int]],
    clade_labels: torch.Tensor,
    metric_group: dist.ProcessGroup | None,
    loss_group_size: int,
    loss_group: dist.ProcessGroup | None,
) -> float:
    model.eval()
    sampler.set_epoch(global_step)
    loss_sum = 0.0
    examples = 0
    for batch_index, raw_batch in enumerate(loader):
        if args.max_eval_batches is not None and batch_index >= args.max_eval_batches:
            break
        masked = sample_and_mask_batch(
            raw_batch,
            clade_dict=clade_dict,
            clade_labels=clade_labels,
            num_targets=args.num_targets,
            mlm_probability=args.mlm_probability,
            use_aux_features=args.use_aux_features,
            soft_masked_weight=args.soft_masked_loss_weight_eval,
            weight_conserved=args.weight_conserved,
            flip_nonconserved=args.flip_nonconserved,
            host_batch_implementation=args.host_batch_implementation,
            seed=stream_seed(args.seed, 2, global_step * len(loader) + batch_index, rank),
        )
        if loss_group_size > 1:
            denominator_total = reduce_host_metrics(
                [float(masked["loss_weight_sum"])],
                world_size=loss_group_size,
                metric_group=loss_group,
            )[0].item()
            if not math.isfinite(denominator_total) or denominator_total <= 0:
                raise RuntimeError(
                    "evaluation loss-normalization group has a non-positive or "
                    f"non-finite loss-weight sum: {denominator_total}"
                )
            masked["loss_denominator"] = torch.tensor(
                denominator_total / loss_group_size, dtype=torch.float32
            )
        model_batch = move_model_batch(masked, device)
        with autocast_context(device_type, args.precision):
            loss = model(**model_batch).loss
        batch_examples = int(raw_batch["source_ids"].shape[0])
        loss_sum += float(loss.detach().float().cpu()) * batch_examples
        examples += batch_examples
    totals = reduce_host_metrics(
        [loss_sum, float(examples)],
        world_size=world_size,
        metric_group=metric_group,
    )
    if totals[1].item() == 0:
        raise RuntimeError("validation loader produced no batches")
    result = float(totals[0] / totals[1])
    model.train()
    return result


def append_metric(output_dir: Path, record: dict[str, Any], rank: int) -> None:
    if rank != 0:
        return
    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, sort_keys=True) + "\n")
    print(json.dumps(record, sort_keys=True), flush=True)


def save_final_model(
    model: nn.Module,
    output_dir: Path,
    summary: dict[str, Any],
    rank: int,
    world_size: int,
) -> None:
    barrier(world_size)
    if rank == 0:
        staging = output_dir / ".final.incomplete"
        final = output_dir / "final"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        write_model_bundle(model, staging)
        (staging / "training_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if final.exists():
            shutil.rmtree(final)
        os.replace(staging, final)
    barrier(world_size)


def start_resource_monitor(
    args: argparse.Namespace,
    *,
    rank: int,
    device_type: str,
    output_dir: Path,
) -> tuple[MemoryWatchdog, Path | None, dict[str, Path]]:
    """Validate launcher containment and start the rank-zero watchdog."""
    guarded_neuron = device_type == "neuron" and args.torch_compile
    cache_value = os.environ.get("TORCH_NEURONX_NEFF_CACHE_DIR")
    dataset_cache_value = getattr(args, "dataset_cache_dir", None)
    paths = {"output": output_dir}
    if cache_value:
        paths["compile_cache"] = Path(cache_value).expanduser().resolve()
    if dataset_cache_value:
        paths["dataset_cache"] = Path(dataset_cache_value).expanduser().resolve()
    resource_log = (
        Path(args.resource_log).expanduser().resolve() if args.resource_log is not None else None
    )
    monitoring_requested = bool(
        guarded_neuron
        or resource_log is not None
        or args.min_available_memory_gib > 0
        or args.min_free_disk_gib > 0
    )
    if guarded_neuron:
        missing = []
        if resource_log is None:
            missing.append("--resource-log")
        if args.min_available_memory_gib <= 0:
            missing.append("--min-available-memory-gib")
        if args.min_free_disk_gib <= 0:
            missing.append("--min-free-disk-gib")
        if not cache_value:
            missing.append("TORCH_NEURONX_NEFF_CACHE_DIR")
        if missing:
            raise RuntimeError(
                "compiled Neuron training requires the safe launcher settings: "
                + ", ".join(missing)
            )
        if rank == 0:
            require_guarded_cgroup(
                guard_token=os.environ.get("GPN_TRAINIUM_GUARD_TOKEN"),
                min_host_reserve_gib=args.min_available_memory_gib,
                rank=rank,
            )
    if rank == 0 and monitoring_requested:
        require_resources(
            min_available_memory_gib=args.min_available_memory_gib,
            min_free_disk_gib=args.min_free_disk_gib,
            paths=paths,
            rank=rank,
            event="training_resource_preflight",
        )
        if resource_log is not None:
            append_snapshot(
                resource_log,
                "training_resource_monitor_start",
                rank=rank,
                paths=paths,
            )
    watchdog = MemoryWatchdog(
        min_available_memory_gib=args.min_available_memory_gib,
        interval_seconds=args.resource_check_seconds,
        rank=rank,
        enabled=monitoring_requested,
        paths=paths,
        log_path=resource_log,
    )
    watchdog.start()
    return watchdog, resource_log, paths


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_neuron_host_threads(args)
    neuron_compiler = prepare_neuron_compiler(args)
    configure_neuron_process_affinity(args)
    # Native distributed initialization can initialize the Neuron runtime and
    # seed GPSIMD before it returns.  Install the LNC-matched RNG kernels first;
    # doing this after setup_distributed would leave multi-rank LNC2 launches
    # calling the installed LNC1-only seed kernel.
    fast_rng_source = G.enable_fast_dropout_rng() if args.fast_dropout_rng else None
    rank, local_rank, world_size, device, device_type, metric_group = setup_distributed(args.device)
    effective_loss_replicas, loss_group_size, loss_group = setup_loss_normalization_group(
        world_size=world_size,
        rank=rank,
        replicas=args.loss_normalization_replicas,
    )
    output_dir = Path(args.output_dir).resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    barrier(world_size)
    watchdog, resource_log, resource_paths = start_resource_monitor(
        args,
        rank=rank,
        device_type=device_type,
        output_dir=output_dir,
    )
    barrier(world_size)
    model_config, phylo_bundle = prepare_model_configuration(args)

    resume = resolve_resume_checkpoint(output_dir, args.resume_from_checkpoint)
    validate_output_directory(output_dir, resume)
    resume_state = load_training_state(resume) if resume is not None else None
    if resume_state is not None:
        validate_resume_compatibility(resume_state, args, world_size)

    # The CPU initialization must be identical on every rank because native DDP
    # uses init_sync=False. Device RNGs are made rank-specific after the move.
    model = initialize_random_model(model_config, args.seed)
    if resume is not None:
        load_model_state(model, resume)
    inactive_frozen = freeze_inactive_singleton_modules(model)
    clade_dict = model.model.phylo_info.clade_dict
    clade_labels = model.model.phylo_info.clade_labels.cpu()
    model.to(device).train()
    if device_type == "neuron":
        torch.neuron.manual_seed(args.seed + rank)
    else:
        torch.manual_seed(args.seed + rank)
    if args.torch_compile:
        # Compile the bound method rather than wrapping the module so state-dict
        # keys and checkpoint/model-bundle compatibility remain unchanged.
        compile_neuron_forward(model)
    if world_size > 1:
        model = DistributedDataParallel(
            model,
            device_ids=[local_rank] if device_type == "neuron" else None,
            init_sync=False,
            bucket_cap_mb=args.ddp_bucket_cap_mb,
            broadcast_buffers=False,
            gradient_as_bucket_view=args.ddp_gradient_as_bucket_view,
            static_graph=args.ddp_static_graph,
        )
        if args.ddp_reduce_dtype == "bf16":
            model.register_comm_hook(None, neuron_bf16_compress_hook)

    optimizer = build_optimizer(
        unwrap_model(model),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        fused=args.fused_adamw,
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=args.warmup_steps,
        num_training_steps=args.max_steps,
    )
    if resume_state is not None:
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])

    train_dataset = AlignmentDataset(
        args.train_parquet,
        args.msa_zarr,
        sequence_length=args.sequence_length,
        use_aux_features=args.use_aux_features,
        limit=args.limit_train_samples,
        cache_dir=args.dataset_cache_dir,
    )
    train_loader, train_sampler = make_loader(
        train_dataset,
        batch_size=args.batch_size,
        rank=rank,
        world_size=world_size,
        seed=args.data_seed,
        shuffle=True,
        drop_last=True,
        num_workers=args.num_workers,
    )
    validation_loader = validation_sampler = None
    if args.validation_parquet is not None:
        validation_dataset = AlignmentDataset(
            args.validation_parquet,
            args.msa_zarr,
            sequence_length=args.sequence_length,
            use_aux_features=args.use_aux_features,
            limit=args.limit_eval_samples,
            cache_dir=args.dataset_cache_dir,
        )
        validation_loader, validation_sampler = make_loader(
            validation_dataset,
            batch_size=args.eval_batch_size,
            rank=rank,
            world_size=world_size,
            seed=args.data_seed,
            shuffle=False,
            drop_last=args.eval_drop_last,
            num_workers=args.num_workers,
        )

    if resume_state is None:
        progress: dict[str, Any] = {
            "global_step": 0,
            "data_step": 0,
            "epoch": 0,
            "batch_in_epoch": 0,
            "best_metric": None,
            "best_step": None,
            "world_size": world_size,
        }
    else:
        progress = dict(resume_state["progress"])
        rng_path = resume / f"rng-rank-{rank}.pt"
        if not rng_path.is_file():
            raise FileNotFoundError(f"checkpoint lacks rank RNG state: {rng_path}")
        restore_rng_state(
            torch.load(rng_path, map_location="cpu", weights_only=False),
            device_type,
            device,
            fast_dropout_rng=args.fast_dropout_rng,
        )

    # Normalize checkpoints taken on the final batch of an epoch.
    if progress["batch_in_epoch"] >= len(train_loader):
        progress["epoch"] += progress["batch_in_epoch"] // len(train_loader)
        progress["batch_in_epoch"] %= len(train_loader)

    if rank == 0:
        run_info = {
            "event": "start",
            "device": str(device),
            "world_size": world_size,
            "global_batch_size": args.batch_size * world_size * args.gradient_accumulation_steps,
            "loss_normalization_replicas": args.loss_normalization_replicas,
            "effective_loss_normalization_replicas": effective_loss_replicas,
            "loss_normalization_group_size": loss_group_size,
            "loss_normalization_layout": LOSS_NORMALIZATION_LAYOUT,
            "logical_replica_train_batch_size": (
                args.batch_size * args.gradient_accumulation_steps * loss_group_size
            ),
            "logical_replica_eval_batch_size": (args.eval_batch_size * loss_group_size),
            "train_rows": len(train_dataset),
            "dataset_metadata_path": args.dataset_metadata_path,
            "dataset_metadata_sha256": args.dataset_metadata_sha256,
            "msa_metadata_sha256": phylo_bundle["msa_metadata_sha256"],
            "msa_species_count": phylo_bundle["msa_species_count"],
            "msa_chromosome_count": phylo_bundle["msa_chromosome_count"],
            "resume": str(resume) if resume else None,
            "clade_threshold": args.clade_threshold,
            "phylo_species_count": phylo_bundle["phylo_species_count"],
            "phylo_clade_count": phylo_bundle["phylo_clade_count"],
            "phylo_metadata_sha256": phylo_bundle["phylo_metadata_sha256"],
            "torch_compile": args.torch_compile,
            "fast_dropout_rng": args.fast_dropout_rng,
            "fast_dropout_rng_source": fast_rng_source,
            "fused_adamw": args.fused_adamw,
            "ddp_bucket_cap_mb": args.ddp_bucket_cap_mb,
            "phylogeny_implementation": args.phylogeny_implementation,
            "source_pooling_implementation": args.source_pooling_implementation,
            "attention_pool_embedding_implementation": (
                args.attention_pool_embedding_implementation
            ),
            "layer_norm_implementation": args.layer_norm_implementation,
            "fire_parameter_implementation": args.fire_parameter_implementation,
            "layer_bias_implementation": args.layer_bias_implementation,
            "layer_no_decay_implementation": args.layer_no_decay_implementation,
            "encoder_bank_implementation": args.encoder_bank_implementation,
            "attention_implementation": args.attention_implementation,
            "row_attention_implementation": args.row_attention_implementation,
            "column_attention_implementation": args.column_attention_implementation,
            "column_kv_implementation": args.column_kv_implementation,
            "row_qk_implementation": args.row_qk_implementation,
            "gradient_clipping_implementation": args.gradient_clipping_implementation,
            "gradient_clipping_scaling": args.gradient_clipping_scaling,
            "loss_normalization_implementation": args.loss_normalization_implementation,
            "loss_materialization_implementation": args.loss_materialization_implementation,
            "host_batch_implementation": args.host_batch_implementation,
            "neuron_one_thread_per_core": args.neuron_one_thread_per_core,
            "neuron_rt_one_thread_per_core": os.environ.get("NEURON_RT_ONE_THREAD_PER_CORE"),
            "neuron_rt_low_latency_tasks_cpu_affinity": os.environ.get(
                "NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY"
            ),
            "neuron_rt_ranks_per_network_proxy": os.environ.get(
                "NEURON_RT_RANKS_PER_NETWORK_PROXY"
            ),
            "neuron_rt_enable_hw_execution_barrier": os.environ.get(
                "NEURON_RT_ENABLE_HW_EXECUTION_BARRIER"
            ),
            "neuron_rt_disable_execution_barrier": os.environ.get(
                "NEURON_RT_DISABLE_EXECUTION_BARRIER"
            ),
            "neuron_numa_pin": os.environ.get("NEURON_NUMA_PIN"),
            "torch_neuronx_host_cc": os.environ.get("TORCH_NEURONX_ENABLE_HOST_CC"),
            "train_application_cpu_mask": os.environ.get("GPN_TRAIN_APPLICATION_CPU_MASK"),
            "train_local_application_cpu_mask": os.environ.get(
                "GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK"
            ),
            "train_proxy_cpu_mask": os.environ.get("GPN_TRAIN_PROXY_CPU_MASK"),
            "process_cpu_affinity": sorted(os.sched_getaffinity(0)),
            "process_cpu_affinity_count": len(os.sched_getaffinity(0)),
            "ddp_gradient_as_bucket_view": args.ddp_gradient_as_bucket_view,
            "ddp_static_graph": args.ddp_static_graph,
            "ddp_reduce_dtype": args.ddp_reduce_dtype,
            "prefetch_train_updates": args.prefetch_train_updates,
            "neuron_compiler": neuron_compiler,
            "neuron_cc_flags": os.environ.get("NEURON_CC_FLAGS"),
            "neuron_compile_service": os.environ.get("NEURON_COMPILE_SERVICE"),
            "torch_num_threads": torch.get_num_threads(),
            "torch_num_interop_threads": torch.get_num_interop_threads(),
            "strict_neuron_fallback": os.environ.get("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION"),
            "inactive_singleton_modules_frozen": inactive_frozen,
            "trainable_parameter_tensors": sum(
                parameter.requires_grad for parameter in unwrap_model(model).parameters()
            ),
            "trainable_parameters": sum(
                parameter.numel()
                for parameter in unwrap_model(model).parameters()
                if parameter.requires_grad
            ),
        }
        append_metric(output_dir, run_info, rank)

    optimizer.zero_grad(set_to_none=True)
    log_loss = 0.0
    log_updates = 0
    log_started = time.perf_counter()
    last_grad_norm: torch.Tensor | None = None
    pending_update_losses: list[tuple[int, torch.Tensor]] = []
    pending_loss_updates = 0
    gradient_bucket_state: dict[str, Any] = {
        "ddp_active": world_size > 1,
        "updates_seen": 0,
        "active": False,
        "reason": None,
        "root_count": 0,
        "gradient_count": 0,
        "element_count": 0,
    }

    def drain_pending_update_losses(*, synchronize_first: bool = True) -> None:
        nonlocal log_loss, pending_loss_updates
        for loss_value in materialize_scheduled_update_losses(
            pending_update_losses,
            device_type=device_type,
            synchronize_first=synchronize_first,
        ):
            log_loss += loss_value
        pending_update_losses.clear()
        pending_loss_updates = 0

    accumulation_steps = args.gradient_accumulation_steps
    usable_train_batches = (len(train_loader) // accumulation_steps) * accumulation_steps
    if usable_train_batches == 0:
        raise ValueError(
            "training loader has fewer batches per rank than "
            f"gradient_accumulation_steps={accumulation_steps}"
        )
    train_masking_kwargs: dict[str, Any] = {
        "clade_dict": clade_dict,
        "clade_labels": clade_labels,
        "num_targets": args.num_targets,
        "mlm_probability": args.mlm_probability,
        "use_aux_features": args.use_aux_features,
        "soft_masked_weight": args.soft_masked_loss_weight_train,
        "weight_conserved": args.weight_conserved,
        "flip_nonconserved": args.flip_nonconserved,
        "host_batch_implementation": args.host_batch_implementation,
    }

    while progress["global_step"] < args.max_steps:
        epoch = int(progress["epoch"])
        start_batch = int(progress["batch_in_epoch"])
        if start_batch > usable_train_batches or start_batch % accumulation_steps:
            raise RuntimeError(
                "checkpoint data cursor is not on an accumulation boundary: "
                f"batch={start_batch}, usable_batches={usable_train_batches}, "
                f"accumulation_steps={accumulation_steps}"
            )
        train_sampler.set_epoch(epoch)
        if args.prefetch_train_updates:
            raw_train_batches = make_resumable_train_batch_iterator(
                train_dataset,
                train_sampler,
                batch_size=args.batch_size,
                start_batch=start_batch,
            )
        else:
            raw_train_batches = iter(train_loader)
            for skipped_batch in range(start_batch):
                try:
                    next(raw_train_batches)
                except StopIteration as exc:
                    raise RuntimeError(
                        "training loader ended while restoring batch cursor "
                        f"{skipped_batch + 1}/{start_batch}"
                    ) from exc

        prepared_updates = iter_prepared_train_updates(
            raw_train_batches,
            first_batch_index=start_batch,
            first_data_step=int(progress["data_step"]),
            first_global_step=int(progress["global_step"]),
            accumulation_steps=accumulation_steps,
            usable_train_batches=usable_train_batches,
            max_steps=args.max_steps,
            eval_steps=args.eval_steps,
            save_steps=args.save_steps,
            has_validation=validation_loader is not None,
            base_seed=args.seed,
            rank=rank,
            masking_kwargs=train_masking_kwargs,
            prefetch=args.prefetch_train_updates,
            loss_normalization_implementation=args.loss_normalization_implementation,
            loss_group_size=loss_group_size,
            loss_group=loss_group,
        )
        accumulation_group: list[PreparedTrainBatch] = []
        try:
            for accumulation_group, prefetched_loss_denominator in prepared_updates:
                # The model's weighted CE is a ratio. Averaging already-normalized
                # microbatch losses is therefore not equivalent to one large batch
                # when masked counts or conservation weights differ. Interleaved rank
                # groups reconstruct each published GPU batch; within each group,
                # divide every microbatch numerator by D_group/group_size. The global
                # DDP average is then the equal mean of the logical-replica weighted
                # losses, matching the published eight-GPU objective when replicas=8.
                loss_denominator_value = prefetched_loss_denominator
                if args.loss_normalization_implementation == "synchronous":
                    loss_denominator_value = reduce_update_loss_denominator(
                        accumulation_group,
                        loss_group_size=loss_group_size,
                        loss_group=loss_group,
                    )
                loss_denominator = None
                if loss_denominator_value is not None:
                    # Keep this as a runtime tensor input so the compiled graph does
                    # not specialize on a stochastic Python denominator value.
                    loss_denominator = torch.tensor(loss_denominator_value, dtype=torch.float32).to(
                        device, non_blocking=device_type == "neuron"
                    )

                update_losses: list[tuple[int, torch.Tensor]] = []
                for accumulation_index, (batch_index, data_step, masked) in enumerate(
                    accumulation_group
                ):
                    model_batch = move_model_batch(masked, device)
                    if loss_denominator is not None:
                        # Reuse one device scalar for every microbatch in the
                        # accumulation group rather than copying it repeatedly.
                        model_batch["loss_denominator"] = loss_denominator
                    update_boundary = accumulation_index + 1 == accumulation_steps
                    sync_context = (
                        contextlib.nullcontext()
                        if world_size == 1 or update_boundary
                        else model.no_sync()
                    )
                    with sync_context:
                        with autocast_context(device_type, args.precision):
                            loss = model(**model_batch).loss
                        loss.backward()
                    # Retaining a detached scalar does not retain the autograd
                    # graph. Delay D2H copies until all backwards have been queued
                    # so no host read fragments the microbatch execution sequence.
                    update_losses.append((data_step, loss.detach()))
                    progress["data_step"] = data_step + 1
                    progress["batch_in_epoch"] = batch_index + 1
                if args.loss_materialization_implementation == "per_update":
                    # Preserve ordered non-finite detection before gradient clipping
                    # or optimizer mutation, with one synchronization per update.
                    for loss_value in materialize_update_losses(
                        update_losses, device_type=device_type
                    ):
                        log_loss += loss_value
                else:
                    pending_update_losses.extend(
                        schedule_update_losses(
                            update_losses,
                            device_type=device_type,
                            batch_transfer=(
                                args.loss_materialization_implementation == "deferred_batched"
                            ),
                        )
                    )
                    pending_loss_updates += 1
                accumulation_group.clear()

                completed_step = int(progress["global_step"]) + 1
                log_boundary = completed_step % args.log_steps == 0 or completed_step == 1
                eval_boundary = (
                    bool(args.eval_steps)
                    and validation_loader is not None
                    and completed_step % args.eval_steps == 0
                )
                save_boundary = completed_step % args.save_steps == 0
                final_boundary = completed_step >= args.max_steps

                # Validate the current boundary update before clipping or optimizer
                # mutation. Intervening deferred updates may already be committed,
                # but no unchecked boundary can reach evaluation or durable state.
                if pending_update_losses and (
                    log_boundary
                    or eval_boundary
                    or save_boundary
                    or final_boundary
                    or pending_loss_updates >= 64
                ):
                    drain_pending_update_losses()

                if args.max_grad_norm > 0:
                    grad_norm = clip_gradients(
                        unwrap_model(model).parameters(),
                        args.max_grad_norm,
                        implementation=args.gradient_clipping_implementation,
                        device_type=device_type,
                        scaling=args.gradient_clipping_scaling,
                        bucket_state=gradient_bucket_state,
                    )
                    # This value is observational only. Retain it on device and
                    # materialize the most recent norm at the next logging boundary.
                    last_grad_norm = grad_norm.detach()
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                progress["global_step"] += 1
                global_step = int(progress["global_step"])
                if global_step != completed_step:
                    raise AssertionError("optimizer-step accounting changed unexpectedly")
                log_updates += 1
                new_best = False

                if log_boundary:
                    if last_grad_norm is None:
                        synchronize(device_type)
                        grad_norm_value = None
                    else:
                        [grad_norm_value] = materialize_host_scalars(
                            (last_grad_norm,), device_type=device_type
                        )
                    # Match distributed Trainer-style monitoring: report the mean
                    # globally normalized objective across ranks and updates.
                    log_totals = reduce_host_metrics(
                        [log_loss, float(log_updates)],
                        world_size=world_size,
                        metric_group=metric_group,
                    )
                    elapsed = time.perf_counter() - log_started
                    append_metric(
                        output_dir,
                        {
                            "event": "train",
                            "step": global_step,
                            "loss": float(log_totals[0] / torch.clamp_min(log_totals[1], 1.0)),
                            "learning_rate": scheduler.get_last_lr()[0],
                            "grad_norm": grad_norm_value,
                            "gradient_bucket_scaling_active": bool(gradient_bucket_state["active"]),
                            "gradient_bucket_scaling_reason": gradient_bucket_state["reason"],
                            "gradient_bucket_roots": int(gradient_bucket_state["root_count"]),
                            "gradient_bucket_gradients": int(
                                gradient_bucket_state["gradient_count"]
                            ),
                            "gradient_bucket_elements": int(gradient_bucket_state["element_count"]),
                            "seconds": elapsed,
                            "updates_per_second": (log_updates / elapsed if elapsed else None),
                        },
                        rank,
                    )
                    log_loss = 0.0
                    log_updates = 0
                    log_started = time.perf_counter()

                if eval_boundary:
                    eval_loss = evaluate(
                        model=model,
                        loader=validation_loader,
                        sampler=validation_sampler,
                        args=args,
                        rank=rank,
                        world_size=world_size,
                        device=device,
                        device_type=device_type,
                        global_step=global_step,
                        clade_dict=clade_dict,
                        clade_labels=clade_labels,
                        metric_group=metric_group,
                        loss_group_size=loss_group_size,
                        loss_group=loss_group,
                    )
                    append_metric(
                        output_dir,
                        {"event": "eval", "step": global_step, "eval_loss": eval_loss},
                        rank,
                    )
                    if progress["best_metric"] is None or eval_loss < progress["best_metric"]:
                        progress["best_metric"] = eval_loss
                        progress["best_step"] = global_step
                        new_best = True

                # A best evaluation must have a corresponding retained checkpoint
                # even when smoke-test save/eval cadences are intentionally different.
                if save_boundary or new_best:
                    synchronize(device_type)
                    save_checkpoint(
                        output_dir=output_dir,
                        model=model,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        progress=progress,
                        args=args,
                        rank=rank,
                        world_size=world_size,
                        device_type=device_type,
                        device=device,
                    )

                if global_step >= args.max_steps:
                    break

        finally:
            prepared_updates.close()
        if progress["global_step"] >= args.max_steps:
            break
        if accumulation_group:
            raise AssertionError("incomplete accumulation group before loader tail")
        progress["epoch"] = epoch + 1
        progress["batch_in_epoch"] = 0

    if pending_update_losses:
        drain_pending_update_losses()
    synchronize(device_type)
    last_checkpoint = save_checkpoint(
        output_dir=output_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        progress=progress,
        args=args,
        rank=rank,
        world_size=world_size,
        device_type=device_type,
        device=device,
    )

    selected_step = int(progress["global_step"])
    if (
        args.load_best_at_end
        and progress.get("best_step") is not None
        and progress["best_step"] != progress["global_step"]
    ):
        best_checkpoint = output_dir / f"checkpoint-{progress['best_step']}"
        if checkpoint_step(best_checkpoint) is None:
            raise FileNotFoundError(f"best checkpoint was not retained: {best_checkpoint}")
        load_model_state(unwrap_model(model), best_checkpoint)
        selected_step = int(progress["best_step"])
    summary = {
        **progress,
        "dataset_metadata_path": args.dataset_metadata_path,
        "dataset_metadata_sha256": args.dataset_metadata_sha256,
        "selected_step": selected_step,
        "last_checkpoint": str(last_checkpoint),
        "status": "complete",
    }
    save_final_model(model, output_dir, summary, rank, world_size)
    append_metric(output_dir, {"event": "complete", **summary}, rank)
    watchdog.stop()
    if rank == 0 and resource_log is not None:
        append_snapshot(
            resource_log,
            "training_resource_monitor_complete",
            rank=rank,
            paths=resource_paths,
            extra={"global_step": int(progress["global_step"]), "status": "complete"},
        )
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
