from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER = REPO_ROOT / "train" / "run_trainium_training_safe.sh"
APPLICATION_CPU_MASK = "0-31,48-79,96-127,144-175"
PROXY_CPU_MASK = "32-47,80-95,128-143,176-191"
LAUNCH_ASSIGNMENTS = {
    "NEURON_RT_ONE_THREAD_PER_CORE": "1",
    "NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY": PROXY_CPU_MASK,
    "NEURON_RT_RANKS_PER_NETWORK_PROXY": "1",
    "NEURON_NUMA_PIN": "0",
    "TORCH_NEURONX_ENABLE_HOST_CC": "0",
    "GPN_TRAIN_APPLICATION_CPU_MASK": APPLICATION_CPU_MASK,
    "GPN_TRAIN_PROXY_CPU_MASK": PROXY_CPU_MASK,
}
SCRUBBED_ENV_NAMES = (
    *LAUNCH_ASSIGNMENTS,
    "NEURON_RT_ENABLE_HW_EXECUTION_BARRIER",
    "NEURON_RT_DISABLE_EXECUTION_BARRIER",
    "GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK",
)


def _expand_cpu_mask(mask: str) -> set[int]:
    cpus = set()
    for item in mask.split(","):
        start, separator, end = item.partition("-")
        if separator:
            cpus.update(range(int(start), int(end) + 1))
        else:
            cpus.add(int(start))
    return cpus


def _write_executable(path: Path, contents: str) -> None:
    path.write_text(contents, encoding="utf-8")
    path.chmod(0o755)


def _capture_launcher_command(
    tmp_path: Path,
    *,
    enabled: bool,
    inherited_runtime_value: str | None,
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    commands = tmp_path / "bin"
    commands.mkdir()
    capture = tmp_path / "systemd-run-arguments.txt"
    _write_executable(
        commands / "neuron-ls",
        "#!/bin/sh\n"
        "printf '%s\\n' "
        "'[{\"logical_neuroncore_config\":2,\"nc_count\":1,\"neuroncore_ids\":[0]}]'\n",
    )
    _write_executable(commands / "pgrep", "#!/bin/sh\nexit 1\n")
    _write_executable(
        commands / "systemd-run",
        "#!/bin/sh\n"
        "printf '%s\\n' \"$@\" > \"$GPN_TEST_SYSTEMD_CAPTURE\"\n"
        "exit 86\n",
    )

    phylo = tmp_path / "phylo"
    phylo.mkdir()
    (phylo / "pairwise.npy").write_bytes(b"pairwise")
    (phylo / "in_clade.npy").write_bytes(b"in-clade")
    (phylo / "metadata.json").write_text("{}\n", encoding="utf-8")
    output_dir = tmp_path / "output" / "run"
    trainer_args = [
        "--output-dir",
        str(output_dir),
        "--phylo-dist-path",
        str(phylo),
    ]
    if enabled:
        trainer_args.append("--neuron-one-thread-per-core")

    environment = os.environ.copy()
    environment.update(
        {
            "PATH": f"{commands}:{environment['PATH']}",
            "GPN_PYTHON": sys.executable,
            "GPN_TRAIN_CACHE_DIR": str(tmp_path / "cache"),
            "GPN_TRAINIUM_JOB_LOCK": str(tmp_path / "job.lock"),
            "GPN_MIN_AVAILABLE_GIB": "0",
            "GPN_MIN_FREE_DISK_GIB": "0",
            "GPN_WATCHDOG_FLOOR_GIB": "0",
            "GPN_TEST_SYSTEMD_CAPTURE": str(capture),
            "NEURON_LOGICAL_NC_CONFIG": "2",
            "NEURON_CC_FLAGS": "--model-type=transformer --logical-nc-config=2",
        }
    )
    for name in {
        "NEURON_RT_NUM_CORES",
        "NEURON_RT_VISIBLE_CORES",
        *SCRUBBED_ENV_NAMES,
    }:
        environment.pop(name, None)
    if inherited_runtime_value is not None:
        for name in SCRUBBED_ENV_NAMES:
            environment[name] = "hostile-inherited-value"
        environment["NEURON_RT_ONE_THREAD_PER_CORE"] = inherited_runtime_value

    result = subprocess.run(
        [str(LAUNCHER), "gate", *trainer_args],
        cwd=REPO_ROOT,
        env=environment,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, capture.read_text(encoding="utf-8").splitlines()


@pytest.mark.parametrize(
    ("enabled", "inherited_runtime_value"),
    [(False, None), (False, "1"), (True, None), (True, "hostile")],
)
def test_launcher_runtime_flag_fully_controls_one_thread_per_core(
    tmp_path: Path,
    enabled: bool,
    inherited_runtime_value: str | None,
) -> None:
    if enabled and set(os.sched_getaffinity(0)) != set(range(192)):
        pytest.skip("the one-thread launcher contract is Trn2.48xlarge host-native")

    result, command = _capture_launcher_command(
        tmp_path,
        enabled=enabled,
        inherited_runtime_value=inherited_runtime_value,
    )
    assert result.returncode == 86, result.stderr
    env_index = command.index("/usr/bin/env")
    launched = command[env_index + 1 :]
    for name in SCRUBBED_ENV_NAMES:
        assert any(
            launched[index : index + 2] == ["-u", name]
            for index in range(len(launched) - 1)
        )
    for name, value in LAUNCH_ASSIGNMENTS.items():
        assert (f"{name}={value}" in launched) is enabled
    for name in set(SCRUBBED_ENV_NAMES) - set(LAUNCH_ASSIGNMENTS):
        assert not any(argument.startswith(f"{name}=") for argument in launched)
    assert ("--neuron-one-thread-per-core" in launched) is enabled
    expected_banner = (
        f"Runtime CPU isolation: application={APPLICATION_CPU_MASK}; "
        f"proxy={PROXY_CPU_MASK}."
    )
    assert (expected_banner in result.stdout) is enabled
    taskset_indexes = [
        index
        for index, argument in enumerate(launched)
        if Path(argument).name == "taskset"
    ]
    assert bool(taskset_indexes) is enabled
    if enabled:
        taskset_index = taskset_indexes[0]
        assert launched[taskset_index + 1 : taskset_index + 3] == [
            "--cpu-list",
            APPLICATION_CPU_MASK,
        ]
        assert launched[taskset_index + 3] == str(Path(sys.executable).resolve())

    application_cpus = _expand_cpu_mask(APPLICATION_CPU_MASK)
    proxy_cpus = _expand_cpu_mask(PROXY_CPU_MASK)
    assert len(application_cpus) == 128
    assert len(proxy_cpus) == 64
    assert application_cpus.isdisjoint(proxy_cpus)
    assert application_cpus | proxy_cpus == set(range(192))
