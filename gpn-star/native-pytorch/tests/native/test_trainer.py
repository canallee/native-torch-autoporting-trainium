"""Focused CPU tests for the resumable native GPN-Star trainer."""

import argparse
import importlib.util
import json
import random
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import zarr
from datasets import Dataset as ArrowDataset
from gpn_star_neuron.modeling import (
    GPNStarPackedEncoderFIRE,
    GPNStarPackedFIRETimeBias,
    GPNStarPackedLayerBias,
    GPNStarPackedLayerNoDecay,
    GPNStarPackedLayerNorm,
)


TRAINER_PATH = Path(__file__).parents[2] / "train" / "train_gpn_star.py"
SPEC = importlib.util.spec_from_file_location("train_gpn_star", TRAINER_PATH)
trainer = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(trainer)


def make_phylogeny_bundle(tmp_path, clade_threshold=0.2):
    phylo = tmp_path / "phylo_dist"
    phylo.mkdir()
    species = ["REF.1", "NEAR.1", "FAR.1"]
    species_tsv = tmp_path / "species.tsv"
    species_tsv.write_text(
        "index\taccession\n0\tREF.1\n1\tNEAR.1\n2\tFAR.1\n",
        encoding="utf-8",
    )
    pairwise = np.asarray(
        [[0.0, 0.1, 0.5], [0.1, 0.0, 0.5], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    np.save(phylo / "pairwise.npy", pairwise)
    np.save(phylo / "in_clade.npy", np.asarray([0.05, 0.05, 0.0]))
    (phylo / "metadata.json").write_text(
        json.dumps(
            {
                "terminal_order": species,
                "reference_accession": species[0],
                "species_count": len(species),
                "clade_threshold": clade_threshold,
                "clade_count": 2,
            }
        ),
        encoding="utf-8",
    )
    return phylo, species_tsv


def test_phylogeny_bundle_binds_order_shapes_clades_and_hashes(tmp_path):
    phylo, species_tsv = make_phylogeny_bundle(tmp_path)
    bundle = trainer.validate_phylogeny_bundle(
        phylo, species_tsv=str(species_tsv), clade_threshold=0.2, expected_clades=2
    )
    assert bundle["phylo_species_count"] == 3
    assert bundle["phylo_clade_count"] == 2
    assert all(
        len(bundle[name]) == 64
        for name in (
            "phylo_metadata_sha256",
            "phylo_pairwise_sha256",
            "phylo_in_clade_sha256",
            "phylo_species_sha256",
        )
    )
    with pytest.raises(ValueError, match="threshold"):
        trainer.validate_phylogeny_bundle(
            phylo, species_tsv=str(species_tsv), clade_threshold=0.1, expected_clades=2
        )

    metadata_path = phylo / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["clade_count"] = 1
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="clade count"):
        trainer.validate_phylogeny_bundle(
            phylo, species_tsv=str(species_tsv), clade_threshold=0.2, expected_clades=2
        )


def test_threshold_override_is_applied_before_model_construction(tmp_path, monkeypatch):
    phylo, species_tsv = make_phylogeny_bundle(tmp_path)
    model_dir = tmp_path / "model_config"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}\n", encoding="utf-8")
    config = SimpleNamespace(phylo_dist_path=None)
    args = SimpleNamespace(
        model_name=str(model_dir),
        phylo_dist_path=str(phylo),
        phylo_species_tsv=str(species_tsv),
        clade_threshold=0.2,
        expected_clades=2,
        msa_zarr=str(tmp_path / "msa.zarr"),
    )
    monkeypatch.setattr(trainer.G, "_config", lambda _: (config, str(model_dir)))
    monkeypatch.setattr(
        trainer,
        "validate_alignment_bundle",
        lambda _path, species: {
            "msa_metadata_sha256": "a" * 64,
            "msa_species_count": len(species),
            "msa_chromosome_count": 1,
        },
    )
    mismatch = SimpleNamespace(**vars(args))
    mismatch.expected_clades = 1
    with pytest.raises(ValueError, match="expected 1"):
        trainer.prepare_model_configuration(mismatch)
    assert not hasattr(config, "clade_thres")

    prepared, bundle = trainer.prepare_model_configuration(args)
    assert prepared.clade_thres == pytest.approx(0.2)
    assert prepared.phylo_dist_path == bundle["phylo_dist_path"]
    assert prepared.fire_parameter_implementation == "separate"
    assert prepared.layer_bias_implementation == "separate"
    assert prepared.layer_no_decay_implementation == "separate"
    assert prepared.encoder_bank_implementation == "separate"
    assert args.model_config_sha256 == trainer.sha256_file(model_dir / "config.json")

    observed = {}
    public_config = SimpleNamespace(phylo_dist_path=None)

    class FakeModel:
        def __init__(self, supplied_config):
            observed["clade_threshold"] = supplied_config.clade_thres
            bias = object()
            self.cls = SimpleNamespace(
                predictions=SimpleNamespace(
                    decoder=SimpleNamespace(bias=None),
                    bias=bias,
                )
            )

        def to(self, *_args, **_kwargs):
            return self

    monkeypatch.setattr(trainer.G, "_config", lambda _: (public_config, str(model_dir)))
    monkeypatch.setattr(trainer.G, "GPNStarForMaskedLM", FakeModel)
    trainer.G.init_random_model(
        "fixture",
        phylo_dist_path=str(phylo),
        clade_threshold=0.2,
        device="cpu",
    )
    assert observed["clade_threshold"] == pytest.approx(0.2)


def test_alignment_bundle_binds_species_order_and_shapes(tmp_path):
    species = ["REF.1", "NEAR.1", "FAR.1"]
    msa = tmp_path / "all.zarr"
    zarr_kwargs = {"zarr_format": 2} if int(zarr.__version__.split(".", 1)[0]) >= 3 else {}
    group = zarr.open_group(str(msa), mode="w", **zarr_kwargs)
    create_array = getattr(group, "create_array", None)
    for chromosome in ("1", "2"):
        if create_array is None:
            array = group.create_dataset(
                chromosome,
                shape=(8, 3),
                chunks=(4, 3),
                dtype="S1",
                fill_value=b"-",
            )
        else:
            array = create_array(
                chromosome,
                shape=(8, 3),
                chunks=(4, 3),
                dtype="S1",
                fill_value=b"-",
            )
        array.attrs.update(
            {
                "complete": True,
                "species": species,
                "n_species": 3,
                "reference_length": 8,
                "reference_maf_name": f"REF.1.chr{chromosome}",
            }
        )
    bundle = trainer.validate_alignment_bundle(msa, species)
    assert bundle["msa_species_count"] == 3
    assert bundle["msa_chromosome_count"] == 2
    assert len(bundle["msa_metadata_sha256"]) == 64

    group["2"].attrs["species"] = list(reversed(species))
    with pytest.raises(ValueError, match="species order"):
        trainer.validate_alignment_bundle(msa, species)


def test_alignment_bundle_and_dataset_accept_sharded_v3_ascii_uint8(tmp_path):
    species = ["REF.1", "NEAR.1", "FAR.1"]
    msa = tmp_path / "all-v3.zarr"
    group = zarr.open_group(str(msa), mode="w", zarr_format=3)
    data = np.frombuffer(
        b"ACGCGTGT-T-A-ACACGCGTGT-",
        dtype=np.uint8,
    ).reshape(8, 3)
    array = group.create_array(
        "1",
        shape=data.shape,
        chunks=(2, 3),
        shards=(4, 3),
        dtype="uint8",
        fill_value=ord("-"),
        chunk_key_encoding={"name": "v2", "separator": "."},
    )
    array[:] = data
    array.attrs.update(
        {
            "base_encoding": "ascii",
            "complete": True,
            "species": species,
            "n_species": 3,
            "reference_length": 8,
            "reference_maf_name": "REF.1.chr1",
        }
    )

    bundle = trainer.validate_alignment_bundle(msa, species)
    assert bundle["msa_zarr_format"] == 3
    assert bundle["msa_storage_dtype"] == "uint8"
    assert bundle["msa_shard_shape"] == [4, 3]
    assert bundle["msa_base_encoding"] == "ascii"

    parquet = tmp_path / "coordinates-v3.parquet"
    ArrowDataset.from_dict(
        {
            "chrom": ["1"],
            "start": [1],
            "end": [5],
            "strand": ["+"],
        }
    ).to_parquet(str(parquet))
    dataset = trainer.AlignmentDataset(parquet, msa, sequence_length=4, use_aux_features=False)
    assert torch.equal(
        dataset[0]["source_ids"][:, 0],
        torch.tensor([2, 3, 4, 0], dtype=torch.uint8),
    )

    array.attrs["base_encoding"] = "token_ids"
    with pytest.raises(ValueError, match="base_encoding='ascii'"):
        trainer.validate_alignment_bundle(msa, species)


def test_max_smooth_matches_upstream_numpy_semantics():
    values = torch.tensor(
        [[0.0, float("nan"), 0.2, 0.9, 0.1, 0.0, 0.4, 0.3]],
        dtype=torch.float32,
    )
    actual = trainer.max_smooth(values, 7).numpy()
    clean = np.nan_to_num(values.numpy(), nan=0.0)
    padded = np.pad(clean, ((0, 0), (3, 3)), constant_values=0)
    expected = np.stack([padded[:, offset : offset + values.shape[1]] for offset in range(7)]).max(
        axis=0
    )
    np.testing.assert_allclose(actual, expected)


def test_auxiliary_features_match_published_weighting_and_disable_cleanly():
    raw = {
        "source_ids": torch.ones(1, 4, 3, dtype=torch.uint8),
        "lowercase": torch.tensor([[False, True, False, False]]),
        "phyloP": torch.tensor([[float("nan"), 0.5, 2.0, -3.0]]),
        "phastCons": torch.tensor([[0.0, 0.2, 0.8, 0.0]]),
    }
    weights, flip_p = trainer.build_auxiliary_features(
        raw,
        num_targets=2,
        use_aux_features=True,
        soft_masked_weight=0.1,
        weight_conserved="True",
        flip_nonconserved=0.1,
    )
    smoothed = trainer.max_smooth(raw["phastCons"], 7)
    phylo_factor = torch.tensor([[1.0, 1.0, 2.0, 1.0]])
    expected = phylo_factor * (0.1 + smoothed)
    expected[:, 1] *= 0.1
    torch.testing.assert_close(weights[..., 0], expected)
    torch.testing.assert_close(weights[..., 0], weights[..., 1])
    torch.testing.assert_close(flip_p, 0.5 * (smoothed < 0.1).float())

    unweighted, no_flip = trainer.build_auxiliary_features(
        {"source_ids": raw["source_ids"]},
        num_targets=2,
        use_aux_features=False,
        soft_masked_weight=0.1,
        weight_conserved="True",
        flip_nonconserved=0.1,
    )
    assert torch.equal(unweighted, torch.ones(1, 4, 2))
    assert no_flip is None


def test_sample_and_mask_is_deterministic_and_clade_aware():
    source = (torch.arange(2 * 12 * 18, dtype=torch.int64).reshape(2, 12, 18) % 4 + 1).to(
        torch.uint8
    )
    source[:, 0, :] = 0
    raw = {"source_ids": source, "row_index": torch.arange(2)}
    clade_dict = {index: {index} for index in range(18)}
    clade_labels = torch.arange(18)
    kwargs = dict(
        clade_dict=clade_dict,
        clade_labels=clade_labels,
        num_targets=20,
        mlm_probability=1.0,
        use_aux_features=False,
        soft_masked_weight=0.1,
        weight_conserved="True",
        flip_nonconserved=0.0,
        seed=123,
    )
    first = trainer.sample_and_mask_batch(raw, **kwargs)
    second = trainer.sample_and_mask_batch(raw, **kwargs)
    for key in first:
        assert torch.equal(first[key], second[key]), key
    torch.testing.assert_close(
        first["loss_weight_sum"], first["loss_weight"][first["labels"] != -100].sum()
    )
    assert first["target_species"].shape == (2, 20)
    assert torch.equal(first["target_species"][:, 0], torch.zeros(2, dtype=torch.long))
    assert (first["target_species"][:, 1:] > 0).all()
    assert (first["labels"][:, 0, :] == -100).all()  # gaps are never targets
    assert (first["labels"][:, 1:, :] != -100).all()

    # Every selected singleton clade is hidden from the source at target positions.
    for batch_index in range(2):
        selected = first["target_species"][batch_index].unique()
        assert (first["source_ids"][batch_index, 1:, selected] == 5).all()


def test_compact_host_batch_matches_legacy_values_and_rng():
    source = (torch.arange(2 * 12 * 12, dtype=torch.int64).reshape(2, 12, 12) % 5).to(torch.uint8)
    raw = {
        "source_ids": source,
        "lowercase": torch.zeros(2, 12, dtype=torch.bool),
        "phyloP": torch.linspace(-1.0, 2.0, 24).reshape(2, 12),
        "phastCons": torch.linspace(0.0, 1.0, 24).reshape(2, 12),
    }
    clade_dict = {
        0: {0, 1, 2},
        1: {3},
        2: {4, 5},
        3: {6, 7, 8, 9},
        4: {10, 11},
    }
    clade_labels = torch.tensor([0, 0, 0, 1, 2, 2, 3, 3, 3, 3, 4, 4])
    kwargs = dict(
        clade_dict=clade_dict,
        clade_labels=clade_labels,
        num_targets=8,
        mlm_probability=0.6,
        use_aux_features=True,
        soft_masked_weight=0.1,
        weight_conserved="True",
        flip_nonconserved=0.2,
        seed=917,
    )

    legacy = trainer.sample_and_mask_batch(raw, **kwargs, host_batch_implementation="legacy")
    compact = trainer.sample_and_mask_batch(raw, **kwargs, host_batch_implementation="compact")

    assert compact["input_ids"].dtype == torch.uint8
    assert compact["source_ids"].dtype == torch.uint8
    assert compact["labels"].dtype == torch.int64
    for key in legacy:
        torch.testing.assert_close(compact[key].to(legacy[key].dtype), legacy[key])


def test_alignment_dataset_reads_forward_and_reverse_complement(tmp_path):
    zarr_path = tmp_path / "msa.zarr"
    zarr_kwargs = {"zarr_format": 2} if int(zarr.__version__.split(".", 1)[0]) >= 3 else {}
    root = zarr.open_group(str(zarr_path), mode="w", **zarr_kwargs)
    data = np.asarray(
        [
            [b"A", b"C", b"G"],
            [b"C", b"G", b"T"],
            [b"G", b"T", b"A"],
            [b"T", b"A", b"C"],
            [b"A", b"A", b"A"],
            [b"C", b"C", b"C"],
        ],
        dtype="S1",
    )
    create_array = getattr(root, "create_array", None)
    if create_array is None:
        array = root.create_dataset("1", shape=data.shape, chunks=(3, 3), dtype=data.dtype)
    else:
        array = create_array("1", shape=data.shape, chunks=(3, 3), dtype=data.dtype)
    array[:] = data
    parquet = tmp_path / "coordinates.parquet"
    ArrowDataset.from_dict(
        {
            "chrom": ["1", "chr1"],
            "start": [0, 1],
            "end": [4, 5],
            "strand": ["+", "-"],
            "lowercase": [[False] * 4, [True] * 4],
            "phyloP": [[0.0] * 4, [1.0, None, 1.0, 1.0]],
            "phastCons": [[0.0] * 4, [0.5] * 4],
        }
    ).to_parquet(str(parquet))
    assert trainer.TairAlignmentDataset is trainer.AlignmentDataset
    dataset = trainer.AlignmentDataset(parquet, zarr_path, sequence_length=4, use_aux_features=True)
    forward = dataset[0]
    reverse = dataset[1]
    assert torch.equal(forward["source_ids"][:, 0], torch.tensor([1, 2, 3, 4], dtype=torch.uint8))
    # C,G,T,A reverse-complements to T,A,C,G.
    assert torch.equal(reverse["source_ids"][:, 0], torch.tensor([4, 1, 2, 3], dtype=torch.uint8))
    assert reverse["lowercase"].all()
    assert torch.isnan(reverse["phyloP"][1])


def test_optimizer_excludes_bias_and_layernorm_from_weight_decay():
    encoder_fire = GPNStarPackedEncoderFIRE(
        (
            GPNStarPackedFIRETimeBias(max_dist=1.0, fire_hidden_size=4),
            GPNStarPackedFIRETimeBias(max_dist=1.0, fire_hidden_size=4),
        )
    )
    model = nn.Sequential(
        nn.Linear(4, 4),
        nn.LayerNorm(4),
        GPNStarPackedLayerNorm(4),
        GPNStarPackedFIRETimeBias(max_dist=1.0, fire_hidden_size=4),
        GPNStarPackedLayerBias(
            tuple(
                nn.Parameter(torch.zeros(size))
                for size in (4, 2, 4, 2, 4, 4, 8, 4)
            )
        ),
        GPNStarPackedLayerNoDecay(
            GPNStarPackedLayerBias(
                tuple(
                    nn.Parameter(torch.zeros(size))
                    for size in (4, 2, 4, 2, 4, 4, 8, 4)
                )
            ),
            tuple(GPNStarPackedLayerNorm(4) for _ in range(3)),
        ),
        nn.Linear(4, 2, bias=False),
        encoder_fire,
    )
    optimizer = trainer.build_optimizer(model, learning_rate=1e-4, weight_decay=0.01, fused=True)
    decay_ids = {id(parameter) for parameter in optimizer.param_groups[0]["params"]}
    no_decay_ids = {id(parameter) for parameter in optimizer.param_groups[1]["params"]}
    assert id(model[0].weight) in decay_ids
    assert id(model[3].fire_parameters) in decay_ids
    assert id(model[6].weight) in decay_ids
    assert id(encoder_fire.bank) in decay_ids
    assert id(model[0].bias) in no_decay_ids
    assert id(model[1].weight) in no_decay_ids
    assert id(model[1].bias) in no_decay_ids
    assert id(model[2].weight_bias) in no_decay_ids
    assert id(model[3].fire_parameters) not in no_decay_ids
    assert id(model[4].bias) in no_decay_ids
    assert id(model[4].bias) not in decay_ids
    assert id(model[5].bank) in no_decay_ids
    assert id(model[5].bank) not in decay_ids
    assert id(encoder_fire.bank) not in no_decay_ids
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.01)
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    assert optimizer.defaults["fused"] is True
    assert optimizer.defaults["foreach"] is False


def test_rng_round_trip_and_checkpoint_discovery(tmp_path):
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    state = trainer.capture_rng_state("cpu", torch.device("cpu"))
    expected = (random.random(), np.random.rand(), torch.rand(3))
    trainer.restore_rng_state(state, "cpu", torch.device("cpu"))
    actual = (random.random(), np.random.rand(), torch.rand(3))
    assert actual[0] == expected[0]
    assert actual[1] == expected[1]
    assert torch.equal(actual[2], expected[2])

    incomplete = tmp_path / "checkpoint-20"
    incomplete.mkdir()
    complete = tmp_path / "checkpoint-10"
    complete.mkdir()
    (complete / "COMPLETE").write_text("ok\n")
    assert trainer.resolve_resume_checkpoint(tmp_path, "auto") == complete
    assert trainer.resolve_resume_checkpoint(tmp_path, "none") is None


def test_neuron_checkpoint_captures_and_restores_full_fast_rng(monkeypatch):
    device = torch.device("cpu")
    default_state = torch.tensor([1, 2], dtype=torch.uint8)
    fast_state = torch.arange(128 * 12, dtype=torch.int32).reshape(128, 12)
    restored: dict[str, torch.Tensor] = {}

    monkeypatch.setattr(torch.neuron, "get_rng_state", lambda _device: default_state)
    monkeypatch.setattr(
        trainer.G,
        "capture_fast_dropout_rng_state",
        lambda _device: fast_state,
    )
    monkeypatch.setattr(
        trainer.G,
        "restore_fast_dropout_rng_state",
        lambda value, _device: restored.setdefault("checkpoint_round_trip", value),
    )
    state = trainer.capture_rng_state("neuron", device, fast_dropout_rng=True)
    assert torch.equal(state["neuron"], default_state)
    assert torch.equal(state["fast_dropout_gpsimd"], fast_state)
    assert torch.equal(restored["checkpoint_round_trip"], fast_state)

    def restore_default_state(value, _device):
        restored["default"] = value
        # Match the TorchNeuron side effect observed in a real new-process
        # LNC2 resume: setting device state also changes the CPU generator.
        torch.manual_seed(9_001)

    monkeypatch.setattr(torch.neuron, "set_rng_state", restore_default_state)
    monkeypatch.setattr(
        trainer.G,
        "restore_fast_dropout_rng_state",
        lambda value, _device: restored.setdefault("fast", value),
    )
    torch.manual_seed(8_001)
    trainer.restore_rng_state(
        state,
        "neuron",
        device,
        fast_dropout_rng=True,
    )
    assert torch.equal(restored["default"], default_state)
    assert torch.equal(restored["fast"], fast_state)
    assert torch.equal(torch.get_rng_state(), state["torch"])

    with pytest.raises(RuntimeError, match="lacks full fast-dropout"):
        trainer.restore_rng_state(
            {
                "python": state["python"],
                "numpy": state["numpy"],
                "torch": state["torch"],
            },
            "neuron",
            device,
            fast_dropout_rng=True,
        )


def test_resume_rejects_cross_directory_and_nonempty_scratch_output(tmp_path):
    output_dir = tmp_path / "run"
    output_dir.mkdir()
    (output_dir / "metrics.jsonl").write_text("{}\n")
    with pytest.raises(FileExistsError, match="not empty"):
        trainer.validate_output_directory(output_dir, None)

    checkpoint = tmp_path / "other" / "checkpoint-10"
    checkpoint.mkdir(parents=True)
    (checkpoint / "COMPLETE").write_text("ok\n")
    with pytest.raises(ValueError, match="cross-directory"):
        trainer.resolve_resume_checkpoint(output_dir, str(checkpoint))


def test_resume_identity_binds_data_objective_optimizer_and_schedule(tmp_path):
    base = trainer.parse_args(
        [
            "--msa-zarr",
            str(tmp_path / "msa.zarr"),
            "--train-parquet",
            str(tmp_path / "train.parquet"),
            "--validation-parquet",
            str(tmp_path / "validation.parquet"),
            "--output-dir",
            str(tmp_path / "out"),
            "--clade-threshold",
            "0.2",
            "--expected-clades",
            "2",
        ]
    )
    identity = trainer.build_run_identity(base, world_size=4)
    state = {
        "args": vars(base),
        "progress": {"world_size": 4},
        "run_identity": identity,
        "run_identity_sha256": trainer.run_identity_fingerprint(identity),
    }
    trainer.validate_resume_compatibility(state, base, world_size=4)

    previous_global_identity = dict(identity)
    previous_global_identity.pop("loss_normalization_layout")
    previous_global_state = {
        "progress": {"world_size": 4},
        "run_identity": previous_global_identity,
        "run_identity_sha256": trainer.run_identity_fingerprint(previous_global_identity),
    }
    with pytest.raises(ValueError, match="loss_normalization_layout"):
        trainer.validate_resume_compatibility(previous_global_state, base, world_size=4)

    changes = {
        "train_parquet": str(tmp_path / "different.parquet"),
        "data_seed": 43,
        "mlm_probability": 0.2,
        "clade_threshold": 0.3,
        "expected_clades": 3,
        "use_aux_features": False,
        "precision": "fp32",
        "torch_compile": True,
        "fast_dropout_rng": True,
        "learning_rate": 2e-4,
        "warmup_steps": 2_000,
        "max_steps": 60_000,
        "loss_normalization_replicas": 8,
        "loss_normalization_implementation": "prefetched",
        "neuron_one_thread_per_core": True,
        "column_kv_implementation": "fused",
        "row_qk_implementation": "fused",
        "attention_pool_embedding_implementation": "structural_fused",
        "layer_norm_implementation": "structural_fused",
        "fire_parameter_implementation": "structural_fused",
        "layer_bias_implementation": "structural_fused",
        "layer_no_decay_implementation": "structural_fused",
        "encoder_bank_implementation": "fire_fused",
    }
    for name, value in changes.items():
        changed = argparse.Namespace(**vars(base))
        setattr(changed, name, value)
        with pytest.raises(ValueError, match=name):
            trainer.validate_resume_compatibility(state, changed, world_size=4)

    corrupted = dict(state)
    corrupted["run_identity_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="fingerprint"):
        trainer.validate_resume_compatibility(corrupted, base, world_size=4)

    legacy_identity = dict(identity)
    legacy_identity.pop("fast_dropout_rng")
    legacy_identity.pop("column_kv_implementation")
    legacy_identity.pop("row_qk_implementation")
    legacy_identity.pop("attention_pool_embedding_implementation")
    legacy_identity.pop("layer_norm_implementation")
    legacy_identity.pop("fire_parameter_implementation")
    legacy_identity.pop("layer_bias_implementation")
    legacy_identity.pop("layer_no_decay_implementation")
    legacy_identity.pop("encoder_bank_implementation")
    legacy_identity.pop("loss_normalization_implementation")
    legacy_state = {
        "progress": {"world_size": 4},
        "run_identity": legacy_identity,
        "run_identity_sha256": trainer.run_identity_fingerprint(legacy_identity),
    }
    trainer.validate_resume_compatibility(legacy_state, base, world_size=4)
    fast = argparse.Namespace(**vars(base))
    fast.fast_dropout_rng = True
    fast.torch_compile = True
    with pytest.raises(ValueError, match="fast_dropout_rng"):
        trainer.validate_resume_compatibility(legacy_state, fast, world_size=4)


def test_compile_preflight_prefers_active_environment_and_disables_fallback(tmp_path, monkeypatch):
    environment_bin = tmp_path / "environment" / "bin"
    environment_bin.mkdir(parents=True)
    compiler = environment_bin / "neuronx-cc"
    compiler.write_text("#!/bin/sh\nexit 0\n")
    compiler.chmod(0o755)
    monkeypatch.setattr(trainer.sys, "executable", str(environment_bin / "python"))
    monkeypatch.setenv("PATH", "/usr/bin")
    monkeypatch.delenv("NEURON_COMPILE_SERVICE", raising=False)
    monkeypatch.delenv("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", raising=False)

    args = argparse.Namespace(torch_compile=True, device="neuron")
    assert trainer.prepare_neuron_compiler(args) == str(compiler)
    assert trainer.os.environ["PATH"].split(trainer.os.pathsep)[0] == str(environment_bin)
    assert trainer.os.environ["NEURON_COMPILE_SERVICE"] == "0"
    assert trainer.os.environ["TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION"] == "1"

    with pytest.raises(ValueError, match="requires --device neuron"):
        trainer.prepare_neuron_compiler(argparse.Namespace(torch_compile=True, device="cpu"))


def _install_one_thread_runtime_contract(monkeypatch):
    for name, value in trainer.ONE_THREAD_RUNTIME_ENV.items():
        monkeypatch.setenv(name, value)
    for name in trainer.ONE_THREAD_RUNTIME_ENV_MUST_BE_UNSET:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(
        trainer.os,
        "sched_getaffinity",
        lambda _task_id: trainer.ONE_THREAD_APPLICATION_CPUS,
    )


def test_compile_preflight_requires_runtime_flag_environment_match(monkeypatch):
    args = argparse.Namespace(neuron_one_thread_per_core=True)
    monkeypatch.delenv("NEURON_RT_ONE_THREAD_PER_CORE", raising=False)
    with pytest.raises(ValueError, match="does not match"):
        trainer.validate_neuron_runtime_contract(args)

    args.neuron_one_thread_per_core = False
    monkeypatch.setenv("NEURON_RT_ONE_THREAD_PER_CORE", "1")
    with pytest.raises(ValueError, match="does not match"):
        trainer.validate_neuron_runtime_contract(args)


def test_compile_preflight_accepts_complete_runtime_contract(monkeypatch):
    _install_one_thread_runtime_contract(monkeypatch)
    trainer.validate_neuron_runtime_contract(argparse.Namespace(neuron_one_thread_per_core=True))


@pytest.mark.parametrize("name", tuple(trainer.ONE_THREAD_RUNTIME_ENV))
def test_runtime_contract_rejects_each_wrong_environment_value(monkeypatch, name):
    _install_one_thread_runtime_contract(monkeypatch)
    monkeypatch.setenv(name, "wrong")
    with pytest.raises(ValueError, match=name):
        trainer.validate_neuron_runtime_contract(
            argparse.Namespace(neuron_one_thread_per_core=True)
        )


@pytest.mark.parametrize("name", trainer.ONE_THREAD_RUNTIME_ENV_MUST_BE_UNSET)
def test_runtime_contract_rejects_forced_environment_value(monkeypatch, name):
    _install_one_thread_runtime_contract(monkeypatch)
    monkeypatch.setenv(name, "1")
    with pytest.raises(ValueError, match=name):
        trainer.validate_neuron_runtime_contract(
            argparse.Namespace(neuron_one_thread_per_core=True)
        )


def test_runtime_contract_rejects_wrong_application_affinity(monkeypatch):
    _install_one_thread_runtime_contract(monkeypatch)
    monkeypatch.setattr(
        trainer.os,
        "sched_getaffinity",
        lambda _task_id: trainer.ONE_THREAD_APPLICATION_CPUS - {0},
    )
    with pytest.raises(ValueError, match="process CPU affinity"):
        trainer.validate_neuron_runtime_contract(
            argparse.Namespace(neuron_one_thread_per_core=True)
        )


@pytest.mark.parametrize(
    ("local_rank", "expected_mask", "expected_cpus"),
    [
        (
            0,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPUS,
        ),
        (
            15,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPUS,
        ),
        (
            16,
            trainer.ONE_THREAD_NODE0_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE0_APPLICATION_CPUS,
        ),
        (
            47,
            trainer.ONE_THREAD_NODE0_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE0_APPLICATION_CPUS,
        ),
        (
            48,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPUS,
        ),
        (
            63,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPU_MASK,
            trainer.ONE_THREAD_NODE1_APPLICATION_CPUS,
        ),
    ],
)
def test_one_thread_application_affinity_mapping(local_rank, expected_mask, expected_cpus):
    assert trainer.one_thread_application_affinity(local_rank) == (
        expected_mask,
        expected_cpus,
    )


@pytest.mark.parametrize("local_rank", [-1, 64])
def test_one_thread_application_affinity_rejects_invalid_rank(local_rank):
    with pytest.raises(ValueError, match="local ranks 0-63"):
        trainer.one_thread_application_affinity(local_rank)


def test_configure_neuron_process_affinity_pins_every_existing_task(monkeypatch):
    args = argparse.Namespace(
        torch_compile=True,
        device="neuron",
        neuron_one_thread_per_core=True,
    )
    monkeypatch.setenv("LOCAL_RANK", "16")
    monkeypatch.delenv("GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK", raising=False)
    current_affinity = set(trainer.ONE_THREAD_APPLICATION_CPUS)
    task_affinities = {
        101: set(trainer.ONE_THREAD_APPLICATION_CPUS),
        102: set(trainer.ONE_THREAD_APPLICATION_CPUS),
    }
    set_calls = []

    def get_affinity(task_id):
        if task_id == 0:
            return current_affinity
        return task_affinities[task_id]

    def set_affinity(task_id, cpus):
        nonlocal current_affinity
        set_calls.append((task_id, frozenset(cpus)))
        if task_id == 0:
            current_affinity = set(cpus)
        else:
            task_affinities[task_id] = set(cpus)

    monkeypatch.setattr(trainer.os, "sched_getaffinity", get_affinity)
    monkeypatch.setattr(trainer.os, "sched_setaffinity", set_affinity)
    monkeypatch.setattr(trainer.os, "listdir", lambda _path: ["101", "102"])
    trainer.configure_neuron_process_affinity(args)

    expected = trainer.ONE_THREAD_NODE0_APPLICATION_CPUS
    assert set_calls[0] == (0, expected)
    assert {task_id for task_id, _cpus in set_calls} == {0, 101, 102}
    assert all(cpus == expected for _task_id, cpus in set_calls)
    assert trainer.os.environ["GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK"] == (
        trainer.ONE_THREAD_NODE0_APPLICATION_CPU_MASK
    )


def test_compiled_neuron_constrains_host_thread_pools(monkeypatch):
    calls = []
    monkeypatch.setattr(trainer.torch, "get_num_threads", lambda: 4)
    monkeypatch.setattr(trainer.torch, "get_num_interop_threads", lambda: 96)
    monkeypatch.setattr(
        trainer.torch,
        "set_num_threads",
        lambda value: calls.append(("intraop", value)),
    )
    monkeypatch.setattr(
        trainer.torch,
        "set_num_interop_threads",
        lambda value: calls.append(("interop", value)),
    )

    trainer.configure_neuron_host_threads(argparse.Namespace(torch_compile=True, device="neuron"))
    assert calls == [("intraop", 1), ("interop", 1)]


def test_uncompiled_cpu_does_not_change_host_thread_pools(monkeypatch):
    monkeypatch.setattr(
        trainer.torch,
        "set_num_threads",
        lambda _value: pytest.fail("unexpected intraop change"),
    )
    monkeypatch.setattr(
        trainer.torch,
        "set_num_interop_threads",
        lambda _value: pytest.fail("unexpected interop change"),
    )
    trainer.configure_neuron_host_threads(argparse.Namespace(torch_compile=False, device="cpu"))


def test_compiled_resume_identity_binds_codegen_flags(tmp_path, monkeypatch):
    args = trainer.parse_args(
        [
            "--msa-zarr",
            str(tmp_path / "msa.zarr"),
            "--train-parquet",
            str(tmp_path / "train.parquet"),
            "--output-dir",
            str(tmp_path / "out"),
            "--clade-threshold",
            "0.2",
            "--expected-clades",
            "2",
            "--device",
            "neuron",
            "--torch-compile",
        ]
    )
    original_flags = "--model-type=transformer --logical-nc-config=1"
    monkeypatch.setenv("NEURON_CC_FLAGS", original_flags)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "1")
    identity = trainer.build_run_identity(args, world_size=4)
    state = {
        "progress": {"world_size": 4},
        "run_identity": identity,
        "run_identity_sha256": trainer.run_identity_fingerprint(identity),
    }
    trainer.validate_resume_compatibility(state, args, world_size=4)
    monkeypatch.setenv("NEURON_CC_FLAGS", original_flags + " -O3")
    with pytest.raises(ValueError, match="neuron_cc_flags"):
        trainer.validate_resume_compatibility(state, args, world_size=4)
    monkeypatch.setenv("NEURON_CC_FLAGS", original_flags)
    monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", "2")
    with pytest.raises(ValueError, match="neuron_logical_nc_config"):
        trainer.validate_resume_compatibility(state, args, world_size=4)


def test_in_place_forward_compile_preserves_state_dict_keys(monkeypatch):
    model = nn.Sequential(nn.Linear(4, 4), nn.LayerNorm(4))
    keys_before = tuple(model.state_dict())
    compile_call = {}

    def fake_compile(forward, **kwargs):
        compile_call.update(kwargs)
        return forward

    monkeypatch.setattr(trainer.torch, "compile", fake_compile)
    assert trainer.compile_neuron_forward(model) is model
    assert tuple(model.state_dict()) == keys_before
    assert compile_call == {
        "backend": "neuron",
        "fullgraph": True,
        "dynamic": False,
    }


def test_model_batch_uses_nonblocking_neuron_transfers_and_filters_metadata():
    calls = []

    class CopyProbe:
        def __init__(self, name):
            self.name = name

        def to(self, device, *, non_blocking=False):
            calls.append((self.name, device.type, non_blocking))
            return f"moved-{self.name}"

    device = SimpleNamespace(type="neuron")
    batch = {
        "input_ids": CopyProbe("input_ids"),
        "source_ids": CopyProbe("source_ids"),
        "target_species": CopyProbe("target_species"),
        "labels": CopyProbe("labels"),
        "loss_weight": CopyProbe("loss_weight"),
        "loss_denominator": CopyProbe("loss_denominator"),
        "loss_weight_sum": CopyProbe("loss_weight_sum"),
        "masked_tokens": CopyProbe("masked_tokens"),
    }

    moved = trainer.move_model_batch(batch, device)

    expected_keys = {
        "input_ids",
        "source_ids",
        "target_species",
        "labels",
        "loss_weight",
        "loss_denominator",
    }
    assert set(moved) == expected_keys
    assert calls == [(key, "neuron", True) for key in batch if key in expected_keys]

    cpu_value = torch.tensor([1, 2, 3])
    cpu_moved = trainer.move_model_batch({"input_ids": cpu_value}, torch.device("cpu"))
    assert cpu_moved["input_ids"] is cpu_value


def test_scalar_materialization_queues_all_copies_before_one_sync(monkeypatch):
    events = []

    class HostScalar:
        def __init__(self, value):
            self.value = value

        def __float__(self):
            events.append(("read", self.value))
            return float(self.value)

    class DeviceScalar:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def float(self):
            return self

        def to(self, device, *, non_blocking=False):
            events.append(("copy", self.value, device, non_blocking))
            return HostScalar(self.value)

    monkeypatch.setattr(
        trainer,
        "synchronize",
        lambda device_type: events.append(("synchronize", device_type)),
    )

    actual = trainer.materialize_host_scalars(
        [DeviceScalar(1.25), DeviceScalar(2.5)], device_type="neuron"
    )

    assert actual == [1.25, 2.5]
    assert events == [
        ("copy", 1.25, "cpu", True),
        ("copy", 2.5, "cpu", True),
        ("synchronize", "neuron"),
        ("read", 1.25),
        ("read", 2.5),
    ]


def test_update_loss_materialization_preserves_values_and_first_failure_step():
    finite = [
        (10, torch.tensor(1.25, requires_grad=True)),
        (11, torch.tensor(2.5, dtype=torch.bfloat16)),
    ]
    assert trainer.materialize_update_losses(finite, device_type="cpu") == [1.25, 2.5]

    nonfinite = [
        (20, torch.tensor(1.0)),
        (21, torch.tensor(float("nan"))),
        (22, torch.tensor(float("inf"))),
    ]
    with pytest.raises(RuntimeError, match=r"non-finite loss at data step 21: nan"):
        trainer.materialize_update_losses(nonfinite, device_type="cpu")


def test_scheduled_update_losses_preserve_order_and_share_one_fence(monkeypatch):
    events = []
    monkeypatch.setattr(
        trainer,
        "synchronize",
        lambda device_type: events.append(("synchronize", device_type)),
    )
    scheduled = trainer.schedule_update_losses(
        [
            (30, torch.tensor(1.25, requires_grad=True)),
            (31, torch.tensor(2.5, dtype=torch.bfloat16)),
        ],
        device_type="neuron",
    )
    assert [data_step for data_step, _ in scheduled] == [30, 31]
    assert events == []
    assert trainer.materialize_scheduled_update_losses(scheduled, device_type="neuron") == [
        1.25,
        2.5,
    ]
    assert events == [("synchronize", "neuron")]

    scheduled[0] = (30, torch.tensor(float("inf")))
    with pytest.raises(RuntimeError, match=r"non-finite loss at data step 30: inf"):
        trainer.materialize_scheduled_update_losses(
            scheduled, device_type="neuron", synchronize_first=False
        )


def test_batched_scheduled_losses_use_one_copy_and_one_fence(monkeypatch):
    events = []

    class HostScalar:
        def __init__(self, value):
            self.value = value

        def __float__(self):
            events.append(("read", self.value))
            return float(self.value)

    class HostBatch:
        def __init__(self, values):
            self.values = values

        def unbind(self, dim):
            events.append(("unbind", dim))
            return tuple(HostScalar(value) for value in self.values)

    class DeviceBatch:
        def __init__(self, values):
            self.values = values

        def to(self, device, *, non_blocking=False):
            events.append(("copy_batch", self.values, device, non_blocking))
            return HostBatch(self.values)

    class DeviceScalar:
        def __init__(self, value):
            self.value = value

        def detach(self):
            return self

        def float(self):
            return self

    def fake_stack(values, *, dim):
        values = tuple(value.value for value in values)
        events.append(("stack", values, dim))
        return DeviceBatch(values)

    monkeypatch.setattr(torch, "stack", fake_stack)
    monkeypatch.setattr(
        trainer,
        "synchronize",
        lambda device_type: events.append(("synchronize", device_type)),
    )

    scheduled = trainer.schedule_update_losses(
        [(40, DeviceScalar(1.25)), (41, DeviceScalar(2.5))],
        device_type="neuron",
        batch_transfer=True,
    )
    assert [data_step for data_step, _ in scheduled] == [40, 41]
    assert events == [
        ("stack", (1.25, 2.5), 0),
        ("copy_batch", (1.25, 2.5), "cpu", True),
        ("unbind", 0),
    ]
    assert trainer.materialize_scheduled_update_losses(scheduled, device_type="neuron") == [
        1.25,
        2.5,
    ]
    assert events[-3:] == [
        ("synchronize", "neuron"),
        ("read", 1.25),
        ("read", 2.5),
    ]


def test_batched_scheduled_losses_preserve_first_nonfinite_step():
    scheduled = trainer.schedule_update_losses(
        [(50, torch.tensor(1.0)), (51, torch.tensor(float("nan")))],
        device_type="cpu",
        batch_transfer=True,
    )
    scheduled.extend(
        trainer.schedule_update_losses(
            [(52, torch.tensor(float("inf")))],
            device_type="cpu",
            batch_transfer=True,
        )
    )
    assert scheduled[0][1]._base is scheduled[1][1]._base
    with pytest.raises(RuntimeError, match=r"non-finite loss at data step 51: nan"):
        trainer.materialize_scheduled_update_losses(scheduled, device_type="cpu")


def make_bucket_view_parameters(values, spans, *, dtype=torch.float32):
    base = torch.tensor(values, dtype=dtype)
    parameters = []
    for start, end in spans:
        parameter = nn.Parameter(torch.zeros(end - start, dtype=dtype))
        parameter.grad = base[start:end]
        parameters.append(parameter)
    return parameters, base


def test_gradient_bucket_validation_requires_exact_nonaliasing_coverage():
    parameters, base = make_bucket_view_parameters([1.0, 2.0, 3.0, 4.0], [(0, 2), (2, 4)])
    roots, reason = trainer.validated_gradient_bucket_roots(
        parameter.grad for parameter in parameters
    )
    assert reason is None
    assert roots is not None and len(roots) == 1
    assert roots[0] is base

    other_parameters, other_base = make_bucket_view_parameters([5.0, 6.0], [(0, 1), (1, 2)])
    roots, reason = trainer.validated_gradient_bucket_roots(
        [
            *(parameter.grad for parameter in parameters),
            *(parameter.grad for parameter in other_parameters),
        ]
    )
    assert reason is None
    assert roots is not None
    assert {root.data_ptr() for root in roots} == {
        base.data_ptr(),
        other_base.data_ptr(),
    }

    gap_parameters, _ = make_bucket_view_parameters([1.0, 2.0, 3.0, 4.0, 5.0], [(0, 2), (3, 5)])
    roots, reason = trainer.validated_gradient_bucket_roots(
        parameter.grad for parameter in gap_parameters
    )
    assert roots is None
    assert "gap or overlap" in reason

    overlap_parameters, _ = make_bucket_view_parameters([1.0, 2.0, 3.0, 4.0], [(0, 3), (2, 4)])
    roots, reason = trainer.validated_gradient_bucket_roots(
        parameter.grad for parameter in overlap_parameters
    )
    assert roots is None
    assert "gap or overlap" in reason

    standalone = nn.Parameter(torch.zeros(2))
    standalone.grad = torch.ones(2)
    roots, reason = trainer.validated_gradient_bucket_roots([standalone.grad])
    assert roots is None
    assert "no bucket-view base" in reason

    noncontiguous = nn.Parameter(torch.zeros(2))
    noncontiguous.grad = torch.arange(4.0)[::2]
    roots, reason = trainer.validated_gradient_bucket_roots([noncontiguous.grad])
    assert roots is None
    assert "noncontiguous" in reason

    roots, reason = trainer.validated_gradient_bucket_roots([])
    assert roots is None
    assert reason == "there are no gradients to scale"


@pytest.mark.parametrize(
    ("values", "max_norm"),
    [
        ([3.0, 4.0, 5.0, 12.0], 1.0),
        ([0.03, 0.04, 0.05, 0.12], 1.0),
        ([3.0, float("inf"), 5.0, 12.0], 1.0),
        ([3.0, float("nan"), 5.0, 12.0], 1.0),
    ],
)
def test_bucket_scaling_exactly_matches_parameter_foreach(values, max_norm):
    reference, _ = make_bucket_view_parameters(values, [(0, 2), (2, 4)])
    candidate, candidate_base = make_bucket_view_parameters(values, [(0, 2), (2, 4)])

    expected_norm = trainer.clip_gradients(
        reference,
        max_norm,
        implementation="foreach",
        device_type="cpu",
    )
    state = {"ddp_active": True, "updates_seen": 0}
    actual_norm = trainer.clip_gradients(
        candidate,
        max_norm,
        implementation="foreach",
        device_type="cpu",
        scaling="bucket_required",
        bucket_state=state,
    )

    torch.testing.assert_close(actual_norm, expected_norm, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(
        candidate_base,
        torch.cat([parameter.grad for parameter in reference]),
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    assert state == {
        "ddp_active": True,
        "updates_seen": 1,
        "active": True,
        "reason": None,
        "root_count": 1,
        "gradient_count": 2,
        "element_count": 4,
    }


def test_flat_bucket_norm_matches_parameter_norm_and_scales_complete_root():
    values = [3.0, 4.0, 5.0, 12.0]
    reference, _ = make_bucket_view_parameters(values, [(0, 2), (2, 4)])
    candidate, candidate_base = make_bucket_view_parameters(values, [(0, 2), (2, 4)])

    expected_norm = trainer.clip_gradients(
        reference,
        1.0,
        implementation="foreach",
        device_type="cpu",
    )
    state = {"ddp_active": True, "updates_seen": 0}
    actual_norm = trainer.clip_gradients(
        candidate,
        1.0,
        implementation="flat_bucket",
        device_type="cpu",
        scaling="bucket_required",
        bucket_state=state,
    )

    torch.testing.assert_close(actual_norm, expected_norm, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(
        candidate_base,
        torch.cat([parameter.grad for parameter in reference]),
        rtol=1e-6,
        atol=1e-6,
    )
    assert state["active"] is True
    assert state["root_count"] == 1


def test_bucket_scaling_auto_falls_back_but_distributed_required_fails():
    auto = nn.Parameter(torch.zeros(2))
    auto.grad = torch.tensor([3.0, 4.0])
    state = {"ddp_active": True, "updates_seen": 0}
    norm = trainer.clip_gradients(
        [auto],
        1.0,
        implementation="foreach",
        device_type="cpu",
        scaling="bucket_auto",
        bucket_state=state,
    )
    assert norm == 5
    torch.testing.assert_close(auto.grad, torch.tensor([0.6, 0.8]))
    assert state["active"] is False
    assert "no bucket-view base" in state["reason"]

    required = nn.Parameter(torch.zeros(2))
    required.grad = torch.tensor([3.0, 4.0])
    with pytest.raises(RuntimeError, match="required DDP gradient-bucket scaling"):
        trainer.clip_gradients(
            [required],
            1.0,
            implementation="foreach",
            device_type="cpu",
            scaling="bucket_required",
            bucket_state={"ddp_active": True, "updates_seen": 0},
        )

    world1 = nn.Parameter(torch.zeros(2))
    world1.grad = torch.tensor([3.0, 4.0])
    trainer.clip_gradients(
        [world1],
        1.0,
        implementation="foreach",
        device_type="cpu",
        scaling="bucket_required",
        bucket_state={"ddp_active": False, "updates_seen": 0},
    )
    torch.testing.assert_close(world1.grad, torch.tensor([0.6, 0.8]))


def test_loss_normalization_groups_are_interleaved_and_reconstruct_world8_batches(
    monkeypatch,
):
    groups = trainer.loss_normalization_rank_groups(64, 8)
    assert len(groups) == 8
    assert all(len(group) == 8 for group in groups)
    assert groups[3] == (3, 11, 19, 27, 35, 43, 51, 59)
    assert sorted(rank for group in groups for rank in group) == list(range(64))

    # DistributedSampler position r + 64*a, across the eight ranks and eight
    # microsteps in logical group g, exactly reconstructs original world8 rank
    # g's contiguous 64-example local batch positions g + 8*k.
    for optimizer_step in range(2):
        for group_index, ranks in enumerate(groups):
            positions = sorted(
                rank + 64 * (optimizer_step * 8 + microstep)
                for rank in ranks
                for microstep in range(8)
            )
            expected = [
                group_index + 8 * k for k in range(optimizer_step * 64, (optimizer_step + 1) * 64)
            ]
            assert positions == expected

    with pytest.raises(ValueError, match="world_size=4"):
        trainer.loss_normalization_rank_groups(4, 8)
    with pytest.raises(ValueError, match="world_size=10"):
        trainer.loss_normalization_rank_groups(10, 8)
    assert trainer.setup_loss_normalization_group(world_size=1, rank=0, replicas=8) == (
        1,
        1,
        None,
    )

    created = []

    def fake_new_group(*, ranks, backend):
        assert backend == "gloo"
        created.append(tuple(ranks))
        return tuple(ranks)

    monkeypatch.setattr(trainer.dist, "new_group", fake_new_group)
    effective_replicas, group_size, active = trainer.setup_loss_normalization_group(
        world_size=64, rank=19, replicas=8
    )
    assert effective_replicas == 8
    assert group_size == 8
    assert active == groups[3]
    assert tuple(created) == groups


def test_grouped_eval_reporting_matches_mean_of_eight_replica_ratios():
    group_size = 8
    batch_examples = 2
    denominators = (
        torch.arange(1, 9, dtype=torch.float64)[None, :]
        * torch.arange(1, 9, dtype=torch.float64)[:, None] ** 2
    )
    numerators = denominators * torch.arange(1, 9, dtype=torch.float64)[:, None]
    group_denominators = denominators.sum(dim=1)
    local_losses = group_size * numerators / group_denominators[:, None]
    reported = (local_losses * batch_examples).sum() / (64 * batch_examples)
    expected = (numerators.sum(dim=1) / group_denominators).mean()
    global_ratio = numerators.sum() / denominators.sum()

    torch.testing.assert_close(reported, expected)
    assert abs(float(reported - global_ratio)) > 0.1


def test_loader_iterator_does_not_advance_global_cpu_rng():
    dataset = [
        {
            "source_ids": torch.ones(4, 3, dtype=torch.uint8),
            "row_index": torch.tensor(i),
        }
        for i in range(4)
    ]
    loader, _ = trainer.make_loader(
        dataset,
        batch_size=2,
        rank=0,
        world_size=1,
        seed=42,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    torch.manual_seed(123)
    before = torch.get_rng_state().clone()
    next(iter(loader))
    assert torch.equal(torch.get_rng_state(), before)


def test_resumable_train_iterator_skips_indices_without_reading_rows():
    class CountingDataset(torch.utils.data.Dataset):
        def __init__(self):
            self.calls = []

        def __len__(self):
            return 12

        def __getitem__(self, index):
            self.calls.append(int(index))
            return {"source_ids": torch.tensor([index], dtype=torch.int64)}

    dataset = CountingDataset()
    loader, sampler = trainer.make_loader(
        dataset,
        batch_size=2,
        rank=0,
        world_size=1,
        seed=17,
        shuffle=True,
        drop_last=True,
        num_workers=0,
    )
    sampler.set_epoch(3)
    expected = [batch["source_ids"].clone() for batch in loader]
    assert len(dataset.calls) == 12

    dataset.calls.clear()
    sampler.set_epoch(3)
    actual = list(
        trainer.make_resumable_train_batch_iterator(dataset, sampler, batch_size=2, start_batch=2)
    )
    assert len(dataset.calls) == 8
    assert len(actual) == len(expected[2:])
    for observed, wanted in zip(actual, expected[2:], strict=True):
        assert torch.equal(observed["source_ids"], wanted)


def test_update_loss_denominator_uses_fsum_float64_subgroup_sum(monkeypatch):
    values = [1e16, 1.0, 1.0]
    real_fsum = trainer.math.fsum
    fsum_calls = []

    def tracking_fsum(items):
        observed = list(items)
        fsum_calls.append(observed)
        return real_fsum(observed)

    monkeypatch.setattr(trainer.math, "fsum", tracking_fsum)
    expected_local = real_fsum(values)
    remote_denominator = 32.0
    process_group = object()
    calls = []

    def fake_all_reduce(totals, *, op, group):
        calls.append((totals.clone(), op, group, threading.get_ident()))
        assert totals.dtype == torch.float64
        totals.add_(remote_denominator)

    monkeypatch.setattr(trainer.dist, "all_reduce", fake_all_reduce)
    accumulation_group = [
        (index, index, {"loss_weight_sum": value}) for index, value in enumerate(values)
    ]
    actual = trainer.reduce_update_loss_denominator(
        accumulation_group,
        loss_group_size=2,
        loss_group=process_group,
    )

    assert actual == (expected_local + remote_denominator) / 2
    assert len(calls) == 1
    local_total, op, observed_group, _ = calls[0]
    assert local_total.item() == expected_local
    assert fsum_calls == [values]
    assert op == trainer.dist.ReduceOp.SUM
    assert observed_group is process_group
    assert (
        trainer.reduce_update_loss_denominator(
            [(0, 0, {"loss_weight_sum": 7.0})],
            loss_group_size=1,
            loss_group=None,
        )
        is None
    )
    assert len(calls) == 1


def test_prefetched_denominator_matches_sync_and_reduces_on_worker(monkeypatch):
    main_thread = threading.get_ident()
    process_group = object()
    collective_calls = []

    def fake_prepare(
        _raw_batches,
        *,
        first_batch_index,
        first_data_step,
        **_kwargs,
    ):
        return [
            (
                first_batch_index,
                first_data_step,
                {"loss_weight_sum": float(first_batch_index + 1)},
            )
        ]

    def fake_all_reduce(totals, *, op, group):
        collective_calls.append((threading.get_ident(), totals.dtype, op, group))
        totals.mul_(2)

    monkeypatch.setattr(trainer, "prepare_train_update", fake_prepare)
    monkeypatch.setattr(trainer.dist, "all_reduce", fake_all_reduce)

    def collect(implementation, *, prefetch):
        collective_calls.clear()
        updates = trainer.iter_prepared_train_updates(
            iter(()),
            first_batch_index=0,
            first_data_step=10,
            first_global_step=0,
            accumulation_steps=1,
            usable_train_batches=3,
            max_steps=3,
            eval_steps=0,
            save_steps=100,
            has_validation=False,
            base_seed=1,
            rank=0,
            masking_kwargs={},
            prefetch=prefetch,
            loss_normalization_implementation=implementation,
            loss_group_size=2,
            loss_group=process_group,
        )
        denominators = []
        for group, denominator in updates:
            if implementation == "synchronous":
                assert denominator is None
                denominator = trainer.reduce_update_loss_denominator(
                    group,
                    loss_group_size=2,
                    loss_group=process_group,
                )
            denominators.append(denominator)
        return denominators, list(collective_calls)

    synchronous, synchronous_calls = collect("synchronous", prefetch=False)
    prefetched, prefetched_calls = collect("prefetched", prefetch=True)

    assert prefetched == synchronous == [1.0, 2.0, 3.0]
    assert len(synchronous_calls) == len(prefetched_calls) == 3
    assert {call[0] for call in synchronous_calls} == {main_thread}
    assert all(call[0] != main_thread for call in prefetched_calls)
    assert len({call[0] for call in prefetched_calls}) == 1
    for _, dtype, op, observed_group in [
        *synchronous_calls,
        *prefetched_calls,
    ]:
        assert dtype == torch.float64
        assert op == trainer.dist.ReduceOp.SUM
        assert observed_group is process_group


def test_prefetched_update_groups_match_synchronous_order_and_seeds(monkeypatch):
    def fake_mask(raw_batch, *, seed, marker):
        assert marker == "exact"
        return {
            "row": raw_batch["row"].clone(),
            "seed": torch.tensor(seed, dtype=torch.int64),
        }

    monkeypatch.setattr(trainer, "sample_and_mask_batch", fake_mask)

    def collect(prefetch):
        raw_batches = iter({"row": torch.tensor(i)} for i in range(6))
        updates = trainer.iter_prepared_train_updates(
            raw_batches,
            first_batch_index=4,
            first_data_step=20,
            first_global_step=7,
            accumulation_steps=2,
            usable_train_batches=10,
            max_steps=10,
            eval_steps=0,
            save_steps=100,
            has_validation=False,
            base_seed=123,
            rank=3,
            masking_kwargs={"marker": "exact"},
            prefetch=prefetch,
        )
        return [
            [
                (
                    batch_index,
                    data_step,
                    int(masked["row"]),
                    int(masked["seed"]),
                )
                for batch_index, data_step, masked in group
            ]
            for group, _ in updates
        ]

    synchronous = collect(False)
    prefetched = collect(True)
    assert prefetched == synchronous
    assert [item[0] for group in prefetched for item in group] == list(range(4, 10))
    assert [item[1] for group in prefetched for item in group] == list(range(20, 26))
    assert [item[2] for group in prefetched for item in group] == list(range(6))
    assert [item[3] for group in prefetched for item in group] == [
        trainer.stream_seed(123, 1, data_step, 3) for data_step in range(20, 26)
    ]


@pytest.mark.parametrize(
    ("eval_steps", "save_steps", "has_validation"),
    [(0, 2, False), (2, 99, True)],
)
def test_prefetch_does_not_cross_checkpoint_or_evaluation_fence(
    monkeypatch, eval_steps, save_steps, has_validation
):
    prepared = []
    reduced = []
    process_group = object()

    def fake_prepare(
        _raw_batches,
        *,
        first_batch_index,
        first_data_step,
        **_kwargs,
    ):
        prepared.append(first_batch_index)
        return [(first_batch_index, first_data_step, {})]

    def fake_reduce(group, *, loss_group_size, loss_group):
        assert loss_group_size == 2
        assert loss_group is process_group
        batch_index = group[0][0]
        reduced.append(batch_index)
        return float(batch_index + 1)

    monkeypatch.setattr(trainer, "prepare_train_update", fake_prepare)
    monkeypatch.setattr(trainer, "reduce_update_loss_denominator", fake_reduce)
    updates = trainer.iter_prepared_train_updates(
        iter(()),
        first_batch_index=0,
        first_data_step=0,
        first_global_step=0,
        accumulation_steps=1,
        usable_train_batches=4,
        max_steps=4,
        eval_steps=eval_steps,
        save_steps=save_steps,
        has_validation=has_validation,
        base_seed=1,
        rank=0,
        masking_kwargs={},
        prefetch=True,
        loss_normalization_implementation="prefetched",
        loss_group_size=2,
        loss_group=process_group,
    )
    assert next(updates)[0][0][0] == 0
    assert next(updates)[0][0][0] == 1
    # Step 2 is a fence: update 2 has not even been submitted while the
    # main loop is performing evaluation/checkpoint work for update 1.
    assert 2 not in prepared and 2 not in reduced
    assert next(updates)[0][0][0] == 2
    assert 2 in prepared and 2 in reduced
    updates.close()


def test_prefetch_surfaces_next_update_error_only_after_current_commit(monkeypatch):
    def fake_prepare(
        _raw_batches,
        *,
        first_batch_index,
        first_data_step,
        **_kwargs,
    ):
        if first_batch_index == 1:
            raise RuntimeError("injected next-update read failure")
        return [(first_batch_index, first_data_step, {})]

    monkeypatch.setattr(trainer, "prepare_train_update", fake_prepare)
    updates = trainer.iter_prepared_train_updates(
        iter(()),
        first_batch_index=0,
        first_data_step=10,
        first_global_step=0,
        accumulation_steps=1,
        usable_train_batches=3,
        max_steps=3,
        eval_steps=0,
        save_steps=100,
        has_validation=False,
        base_seed=1,
        rank=0,
        masking_kwargs={},
        prefetch=True,
    )
    committed = []
    current = next(updates)
    committed.append(current[0][0][0])
    with pytest.raises(RuntimeError, match="injected next-update read failure"):
        next(updates)
    assert committed == [0]


def test_prefetch_close_joins_running_worker_after_current_failure(monkeypatch):
    started = threading.Event()
    release = threading.Event()

    def fake_prepare(
        _raw_batches,
        *,
        first_batch_index,
        first_data_step,
        **_kwargs,
    ):
        if first_batch_index == 1:
            started.set()
            assert release.wait(timeout=5)
        return [(first_batch_index, first_data_step, {})]

    monkeypatch.setattr(trainer, "prepare_train_update", fake_prepare)
    updates = trainer.iter_prepared_train_updates(
        iter(()),
        first_batch_index=0,
        first_data_step=0,
        first_global_step=0,
        accumulation_steps=1,
        usable_train_batches=3,
        max_steps=3,
        eval_steps=0,
        save_steps=100,
        has_validation=False,
        base_seed=1,
        rank=0,
        masking_kwargs={},
        prefetch=True,
    )
    assert next(updates)[0][0][0] == 0
    assert started.wait(timeout=5)

    closer = threading.Thread(target=updates.close)
    closer.start()
    try:
        closer.join(timeout=0.05)
        assert closer.is_alive()
    finally:
        release.set()
        closer.join(timeout=5)
    assert not closer.is_alive()


def test_prefetch_flag_is_operational_and_requires_zero_workers(tmp_path):
    required = [
        "--msa-zarr",
        str(tmp_path / "a.zarr"),
        "--train-parquet",
        str(tmp_path / "train.parquet"),
        "--output-dir",
        str(tmp_path / "out"),
        "--clade-threshold",
        "0.2",
        "--expected-clades",
        "2",
    ]
    base = trainer.parse_args(required)
    assert base.loss_normalization_implementation == "synchronous"
    assert base.loss_materialization_implementation == "per_update"
    assert base.source_pooling_implementation == "loop"
    assert base.row_qk_implementation == "separate"
    assert base.layer_norm_implementation == "separate"
    assert base.fire_parameter_implementation == "separate"
    assert base.layer_bias_implementation == "separate"
    assert base.layer_no_decay_implementation == "separate"
    assert base.encoder_bank_implementation == "separate"
    with pytest.raises(SystemExit):
        trainer.parse_args(required + ["--loss-normalization-implementation", "prefetched"])
    with pytest.raises(SystemExit):
        trainer.parse_args(required + ["--prefetch-train-updates"])
    prefetched = trainer.parse_args(required + ["--prefetch-train-updates", "--num-workers", "0"])
    assert prefetched.prefetch_train_updates is True
    denominator_prefetched = trainer.parse_args(
        required
        + [
            "--prefetch-train-updates",
            "--num-workers",
            "0",
            "--loss-normalization-implementation",
            "prefetched",
        ]
    )
    assert denominator_prefetched.loss_normalization_implementation == "prefetched"
    chunked = trainer.parse_args(required + ["--source-pooling-implementation", "grouped_chunked"])
    assert chunked.source_pooling_implementation == "grouped_chunked"
    structural = trainer.parse_args(
        required
        + [
            "--column-kv-implementation",
            "structural_fused",
            "--row-qk-implementation",
            "structural_fused",
        ]
    )
    assert structural.column_kv_implementation == "structural_fused"
    assert structural.row_qk_implementation == "structural_fused"
    structural_all = trainer.parse_args(
        required
        + [
            "--column-kv-implementation",
            "structural_all",
            "--row-qk-implementation",
            "structural_all",
        ]
    )
    assert structural_all.column_kv_implementation == "structural_all"
    assert structural_all.row_qk_implementation == "structural_all"
    packed_pool = trainer.parse_args(
        required + ["--attention-pool-embedding-implementation", "structural_fused"]
    )
    assert packed_pool.attention_pool_embedding_implementation == "structural_fused"
    packed_layer_norm = trainer.parse_args(
        required + ["--layer-norm-implementation", "structural_fused"]
    )
    assert packed_layer_norm.layer_norm_implementation == "structural_fused"
    packed_fire = trainer.parse_args(
        required + ["--fire-parameter-implementation", "structural_fused"]
    )
    assert packed_fire.fire_parameter_implementation == "structural_fused"
    packed_bias = trainer.parse_args(
        required + ["--layer-bias-implementation", "structural_fused"]
    )
    assert packed_bias.layer_bias_implementation == "structural_fused"
    with pytest.raises(SystemExit):
        trainer.parse_args(required + ["--layer-no-decay-implementation", "structural_fused"])
    packed_no_decay = trainer.parse_args(
        required
        + [
            "--column-kv-implementation",
            "structural_fused",
            "--row-qk-implementation",
            "structural_fused",
            "--layer-norm-implementation",
            "structural_fused",
            "--layer-bias-implementation",
            "structural_fused",
            "--layer-no-decay-implementation",
            "structural_fused",
        ]
    )
    assert packed_no_decay.layer_no_decay_implementation == "structural_fused"
    with pytest.raises(SystemExit):
        trainer.parse_args(
            required + ["--encoder-bank-implementation", "fire_fused"]
        )
    packed_encoder = trainer.parse_args(
        required
        + [
            "--fire-parameter-implementation",
            "structural_fused",
            "--encoder-bank-implementation",
            "fire_fused",
        ]
    )
    assert packed_encoder.encoder_bank_implementation == "fire_fused"
    batched_losses = trainer.parse_args(
        required + ["--loss-materialization-implementation", "deferred_batched"]
    )
    assert batched_losses.loss_materialization_implementation == "deferred_batched"

    identity = trainer.build_run_identity(base, world_size=4)
    state = {
        "progress": {"world_size": 4},
        "run_identity": identity,
        "run_identity_sha256": trainer.run_identity_fingerprint(identity),
    }
    # Host scheduling and worker count do not alter data order, objective, or
    # optimizer trajectory and therefore remain compatible with old checkpoints.
    trainer.validate_resume_compatibility(state, prefetched, world_size=4)
    with pytest.raises(ValueError, match="loss_normalization_implementation"):
        trainer.validate_resume_compatibility(state, denominator_prefetched, world_size=4)
    with pytest.raises(ValueError, match="source_pooling_implementation"):
        trainer.validate_resume_compatibility(state, chunked, world_size=4)
    with pytest.raises(ValueError, match="loss_materialization_implementation"):
        trainer.validate_resume_compatibility(state, batched_losses, world_size=4)


def test_smoke_cli_defaults_and_small_overrides(tmp_path):
    args = trainer.parse_args(
        [
            "--msa-zarr",
            str(tmp_path / "a.zarr"),
            "--train-parquet",
            str(tmp_path / "train.parquet"),
            "--output-dir",
            str(tmp_path / "out"),
            "--clade-threshold",
            "0.2",
            "--expected-clades",
            "2",
            "--device",
            "cpu",
            "--precision",
            "fp32",
            "--batch-size",
            "1",
            "--gradient-accumulation-steps",
            "1",
            "--max-steps",
            "1",
            "--warmup-steps",
            "0",
            "--save-steps",
            "1",
            "--log-steps",
            "1",
            "--no-use-aux-features",
        ]
    )
    assert args.max_steps == 1
    assert args.batch_size == 1
    assert args.eval_batch_size == 16
    assert args.loss_normalization_replicas == 1
    assert args.loss_normalization_implementation == "synchronous"
    assert args.use_aux_features is False
    assert args.eval_steps == 0
    assert args.load_best_at_end is False
    assert args.fast_dropout_rng is False
    assert args.fused_adamw is True
    assert args.ddp_bucket_cap_mb == pytest.approx(128.0)


def test_fast_dropout_rng_requires_compiled_training(tmp_path):
    with pytest.raises(SystemExit):
        trainer.parse_args(
            [
                "--msa-zarr",
                str(tmp_path / "a.zarr"),
                "--train-parquet",
                str(tmp_path / "train.parquet"),
                "--output-dir",
                str(tmp_path / "out"),
                "--clade-threshold",
                "0.2",
                "--expected-clades",
                "2",
                "--fast-dropout-rng",
            ]
        )


def test_random_model_bundle_loads_back_through_vendored_api(tmp_path, monkeypatch):
    """The trainer output uses the same local format accepted by ``G.load``."""
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    model = trainer.G.init_random_model(seed=314, device="cpu")
    expected = model.model.target_embedding.input_embed.weight.detach().clone()
    # Bundling must survive checkpoint rotation removing the model's original
    # phylo_dist directory; metadata is serialized from the live phylo object.
    model.config.phylo_dist_path = str(tmp_path / "already-rotated")
    trainer.write_model_bundle(model, tmp_path)
    assert (tmp_path / "model.safetensors").is_file()
    assert not (tmp_path / "model.pt").exists()
    loaded = trainer.G.load(str(tmp_path), device="cpu")
    torch.testing.assert_close(
        loaded.model.target_embedding.input_embed.weight,
        expected,
        rtol=0,
        atol=0,
    )


def test_compiled_neuron_monitor_requires_safe_launcher_settings(tmp_path, monkeypatch):
    monkeypatch.delenv("TORCH_NEURONX_NEFF_CACHE_DIR", raising=False)
    args = SimpleNamespace(
        torch_compile=True,
        resource_log=None,
        min_available_memory_gib=0.0,
        min_free_disk_gib=0.0,
        resource_check_seconds=2.0,
    )
    with pytest.raises(RuntimeError, match="safe launcher settings"):
        trainer.start_resource_monitor(
            args,
            rank=0,
            device_type="neuron",
            output_dir=tmp_path,
        )
