#!/usr/bin/env python3
"""Create and verify cache-bound Trainium training gate markers.

The marker is intentionally independent of training checkpoints.  It proves
that the exact model/data geometry and compiler stack completed a bounded run
and produced non-empty NEFF artifacts before a larger launch is attempted.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


MARKER_SCHEMA = 1
HASH_CHUNK_BYTES = 8 * 1024 * 1024
PACKAGE_NAMES = (
    "torch",
    "torch-neuronx",
    "neuronx-cc",
    "transformers",
    "numpy",
    "networkx",
    "datasets",
    "pyarrow",
    "zarr",
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_record(path: Path, *, base: Path | None = None) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    if not resolved.is_file() or stat.st_size <= 0:
        raise ValueError(f"required non-empty file is missing: {resolved}")
    if base is None:
        name = str(resolved)
    else:
        name = str(resolved.relative_to(base.resolve()))
    return {
        "path": name,
        "size": stat.st_size,
        "sha256": _sha256_file(resolved),
    }


def _path_after(
    arguments: list[str],
    option: str,
    *,
    default: str | None = None,
) -> str | None:
    result = default
    for index, value in enumerate(arguments):
        if value == option:
            if index + 1 >= len(arguments):
                raise ValueError(f"{option} requires a value")
            result = arguments[index + 1]
        elif value.startswith(option + "="):
            result = value.split("=", 1)[1]
    return result


def _flag_present(arguments: list[str], option: str) -> bool:
    return option in arguments


def _input_record(path_value: str | None) -> dict[str, Any] | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_file():
        stat = path.stat()
        return {
            "path": str(path),
            "kind": "file",
            "size": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }

    metadata_names = {".zarray", ".zattrs", ".zgroup", "zarr.json"}
    metadata = []
    for candidate in sorted(path.rglob("*")):
        if candidate.is_file() and candidate.name in metadata_names:
            metadata.append(_file_record(candidate, base=path))
            if len(metadata) > 2_000:
                raise ValueError(f"too many array metadata files below {path}")
    stat = path.stat()
    return {
        "path": str(path),
        "kind": "directory",
        "mtime_ns": stat.st_mtime_ns,
        "metadata": metadata,
    }


def _dataset_metadata_record(path_value: str | None) -> dict[str, Any] | None:
    if path_value is None:
        return None
    path = Path(path_value).expanduser().resolve()
    record = _file_record(path)
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"dataset metadata is not valid JSON: {path}") from exc
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(f"dataset metadata must be a nonempty JSON object: {path}")
    return record


def _phylogeny_records(path_value: str | None) -> list[dict[str, Any]]:
    if path_value is None:
        raise ValueError("--phylo-dist-path is required for a guarded run")
    directory = Path(path_value).expanduser().resolve()
    required = ("pairwise.npy", "in_clade.npy", "metadata.json")
    records = []
    for name in required:
        records.append(_file_record(directory / name, base=directory))
    for name in ("species.txt", "species.tsv"):
        candidate = directory / name
        if candidate.is_file():
            records.append(_file_record(candidate, base=directory))
    return records


def _model_records(model_name: str | None) -> list[dict[str, Any]]:
    if model_name is None:
        return []
    path = Path(model_name).expanduser()
    if not path.exists():
        # A Hub identifier is represented by its literal argument.  Production
        # instructions use the checked-in local configuration to avoid this.
        return []
    resolved = path.resolve()
    config = resolved / "config.json" if resolved.is_dir() else resolved
    return [_file_record(config, base=resolved if resolved.is_dir() else None)]


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def _source_records(repo_root: Path) -> list[dict[str, Any]]:
    relative_paths = (
        "train/train_gpn_star.py",
        "train/resource_guard.py",
        "train/gate_contract.py",
        "train/run_trainium_training_safe.sh",
        "src/gpn_star_neuron/__init__.py",
        "src/gpn_star_neuron/modeling.py",
        "src/gpn_star_neuron/fast_rng.py",
    )
    return [_file_record(repo_root / relative, base=repo_root) for relative in relative_paths]


def build_identity(
    *,
    repo_root: Path,
    cache_dir: Path,
    trainer_args: list[str],
) -> dict[str, Any]:
    model_name = _path_after(
        trainer_args,
        "--model-name",
        default="songlab/gpn-star-tair10-b18-25m",
    )
    phylo_path = _path_after(trainer_args, "--phylo-dist-path")
    return {
        "schema": MARKER_SCHEMA,
        "trainer_args": trainer_args,
        "source": _source_records(repo_root),
        "model_config": _model_records(model_name),
        "phylogeny": _phylogeny_records(phylo_path),
        "inputs": {
            "dataset_metadata": _dataset_metadata_record(
                _path_after(trainer_args, "--dataset-metadata")
            ),
            "msa_zarr": _input_record(_path_after(trainer_args, "--msa-zarr")),
            "train_parquet": _input_record(_path_after(trainer_args, "--train-parquet")),
            "validation_parquet": _input_record(_path_after(trainer_args, "--validation-parquet")),
        },
        "compiler": {
            "cache_dir": str(cache_dir.expanduser().resolve()),
            "neuron_cc_flags": os.environ.get("NEURON_CC_FLAGS", ""),
            "neuron_compiler_opt_level": os.environ.get("NEURON_COMPILER_OPT_LEVEL", ""),
            "neuron_logical_nc_config": os.environ.get("NEURON_LOGICAL_NC_CONFIG", ""),
            "strict_fallback": os.environ.get("TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION", ""),
            "neuron_one_thread_per_core": _flag_present(
                trainer_args, "--neuron-one-thread-per-core"
            ),
        },
        "runtime": {
            "python": platform.python_version(),
            "implementation": platform.python_implementation(),
            "packages": _package_versions(),
        },
    }


def _cache_inventory(cache_dir: Path) -> list[dict[str, Any]]:
    resolved = cache_dir.expanduser().resolve()
    artifacts = [
        _file_record(path, base=resolved)
        for path in sorted(resolved.rglob("*.neff"))
        if path.is_file() and path.stat().st_size > 0
    ]
    if not artifacts:
        raise ValueError(f"no non-empty .neff artifacts found below {resolved}")
    return artifacts


def _validate_result(result_dir: Path) -> dict[str, Any]:
    resolved = result_dir.expanduser().resolve()
    complete = resolved / "checkpoint-1" / "COMPLETE"
    summary_path = resolved / "final" / "training_summary.json"
    if complete.read_text(encoding="utf-8").strip() != "ok":
        raise ValueError(f"bounded run is not committed: {complete}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete" or summary.get("global_step") != 1:
        raise ValueError(f"bounded run summary is invalid: {summary_path}")
    return {
        "path": str(resolved),
        "checkpoint_complete": _file_record(complete),
        "summary": _file_record(summary_path),
    }


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        if temporary.exists():
            temporary.unlink()


def create_marker(
    *,
    marker: Path,
    phase: str,
    world_size: int,
    result_dir: Path,
    repo_root: Path,
    cache_dir: Path,
    trainer_args: list[str],
) -> dict[str, Any]:
    identity = build_identity(
        repo_root=repo_root,
        cache_dir=cache_dir,
        trainer_args=trainer_args,
    )
    payload = {
        "schema": MARKER_SCHEMA,
        "phase": phase,
        "world_size": world_size,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "identity": identity,
        "identity_sha256": _fingerprint(identity),
        "result": _validate_result(result_dir),
        "cache_artifacts": _cache_inventory(cache_dir),
    }
    _atomic_json(marker, payload)
    return payload


def verify_marker(
    *,
    marker: Path,
    phase: str,
    world_size: int,
    repo_root: Path,
    cache_dir: Path,
    trainer_args: list[str],
) -> dict[str, Any]:
    marker = marker.expanduser().resolve()
    payload = json.loads(marker.read_text(encoding="utf-8"))
    if payload.get("schema") != MARKER_SCHEMA:
        raise ValueError(f"unsupported marker schema in {marker}")
    if payload.get("phase") != phase or payload.get("world_size") != world_size:
        raise ValueError(f"marker phase/topology mismatch: expected {phase}/r{world_size}")
    identity = build_identity(
        repo_root=repo_root,
        cache_dir=cache_dir,
        trainer_args=trainer_args,
    )
    if payload.get("identity") != identity:
        raise ValueError("compile-gate identity does not match this invocation")
    if payload.get("identity_sha256") != _fingerprint(identity):
        raise ValueError("compile-gate identity fingerprint is invalid")

    result = payload.get("result")
    if not isinstance(result, dict):
        raise ValueError("compile-gate marker has no bounded-run result")
    for key in ("checkpoint_complete", "summary"):
        record = result.get(key)
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"compile-gate result record is invalid: {key}")
        current = _file_record(Path(record["path"]))
        if current != record:
            raise ValueError(f"bounded-run result changed: {record['path']}")

    artifacts = payload.get("cache_artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("compile-gate marker has no cache artifact inventory")
    resolved_cache = cache_dir.expanduser().resolve()
    for record in artifacts:
        relative = record.get("path")
        if not isinstance(relative, str):
            raise ValueError("invalid cache artifact path")
        artifact = (resolved_cache / relative).resolve()
        try:
            artifact.relative_to(resolved_cache)
        except ValueError:
            raise ValueError(f"cache artifact escapes cache: {relative}") from None
        current = _file_record(artifact, base=resolved_cache)
        if current != record:
            raise ValueError(f"cache artifact changed: {relative}")
    return payload


def _trainer_args(values: Iterable[str]) -> list[str]:
    result = list(values)
    if result and result[0] == "--":
        result = result[1:]
    if not result:
        raise ValueError("trainer arguments are required after '--'")
    return result


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fingerprint", "create", "verify"))
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--marker", type=Path)
    parser.add_argument("--phase", choices=("gate", "probe"))
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--result-dir", type=Path)
    parser.add_argument("trainer_args", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.action != "fingerprint":
        if args.marker is None or args.phase is None:
            parser.error("--marker and --phase are required for create/verify")
    if args.action == "create" and args.result_dir is None:
        parser.error("--result-dir is required for create")
    if args.world_size < 1:
        parser.error("--world-size must be positive")
    args.trainer_args = _trainer_args(args.trainer_args)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    identity = build_identity(
        repo_root=args.repo_root.resolve(),
        cache_dir=args.cache_dir.resolve(),
        trainer_args=args.trainer_args,
    )
    if args.action == "fingerprint":
        print(_fingerprint(identity))
        return
    if args.action == "create":
        payload = create_marker(
            marker=args.marker,
            phase=args.phase,
            world_size=args.world_size,
            result_dir=args.result_dir,
            repo_root=args.repo_root.resolve(),
            cache_dir=args.cache_dir.resolve(),
            trainer_args=args.trainer_args,
        )
    else:
        payload = verify_marker(
            marker=args.marker,
            phase=args.phase,
            world_size=args.world_size,
            repo_root=args.repo_root.resolve(),
            cache_dir=args.cache_dir.resolve(),
            trainer_args=args.trainer_args,
        )
    print(
        json.dumps(
            {
                "status": "valid",
                "phase": payload["phase"],
                "world_size": payload["world_size"],
                "identity_sha256": payload["identity_sha256"],
                "cache_artifacts": len(payload["cache_artifacts"]),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
