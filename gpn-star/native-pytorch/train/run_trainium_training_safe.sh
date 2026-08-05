#!/usr/bin/env bash
set -Eeuo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "${script_dir}/.." && pwd)"

usage() {
  cat >&2 <<'EOF'
Usage:
  GPN_PYTHON=/path/to/python train/run_trainium_training_safe.sh gate [trainer arguments]
  GPN_PYTHON=/path/to/python GPN_TRAIN_WORLD_SIZE=N \
    train/run_trainium_training_safe.sh probe|full [the same trainer arguments]

The trainer arguments must include --output-dir and --phylo-dist-path.
Run gate, then probe, then full with byte-for-byte identical trainer arguments.
The launcher owns --device, --torch-compile, --num-workers, and resource flags.
EOF
  exit 64
}

[[ $# -ge 2 ]] || usage
mode="$1"
shift
case "$mode" in
  gate|probe|full) ;;
  *) usage ;;
esac

python_exe="${GPN_PYTHON:-}"
if [[ -z "$python_exe" ]]; then
  python_exe="$(command -v python || true)"
fi
[[ -n "$python_exe" && -x "$python_exe" ]] || {
  echo "Set GPN_PYTHON to the executable in the Trainium environment." >&2
  exit 69
}
python_exe="$(realpath -- "$python_exe")"

export NEURON_LOGICAL_NC_CONFIG="${NEURON_LOGICAL_NC_CONFIG:-2}"
case "$NEURON_LOGICAL_NC_CONFIG" in
  1|2) ;;
  *)
    echo "NEURON_LOGICAL_NC_CONFIG must be exactly 1 or 2." >&2
    exit 64
    ;;
esac
export NEURON_CC_FLAGS="${NEURON_CC_FLAGS:---model-type=transformer --logical-nc-config=${NEURON_LOGICAL_NC_CONFIG}}"
if ! compiler_lnc="$(
  "$python_exe" -c '
import shlex
import sys

tokens = shlex.split(sys.argv[1])
values = []
index = 0
while index < len(tokens):
    token = tokens[index]
    if token == "--logical-nc-config":
        index += 1
        if index >= len(tokens):
            raise SystemExit("--logical-nc-config requires a value")
        values.append(tokens[index])
    elif token.startswith("--logical-nc-config="):
        values.append(token.split("=", 1)[1])
    index += 1
if len(values) != 1 or values[0] not in {"1", "2"}:
    raise SystemExit(
        "NEURON_CC_FLAGS must contain exactly one --logical-nc-config=1 or =2"
    )
print(values[0])
' "$NEURON_CC_FLAGS"
)"; then
  exit 64
fi
[[ "$compiler_lnc" == "$NEURON_LOGICAL_NC_CONFIG" ]] || {
  echo "NEURON_CC_FLAGS selects LNC${compiler_lnc}, but the runtime selects LNC${NEURON_LOGICAL_NC_CONFIG}." >&2
  exit 64
}

for argument in "$@"; do
  case "$argument" in
    --device|--device=*|--torch-compile|--no-torch-compile|\
    --num-workers|--num-workers=*|--dataset-cache-dir|--dataset-cache-dir=*|\
    --resource-log|--resource-log=*|\
    --min-available-memory-gib|--min-available-memory-gib=*|\
    --min-free-disk-gib|--min-free-disk-gib=*|\
    --resource-check-seconds|--resource-check-seconds=*)
      echo "Safety option must not be supplied directly: $argument" >&2
      exit 64
      ;;
  esac
done

user_args=("$@")
output_dir=""
phylo_dir=""
has_validation=0
neuron_one_thread_per_core=0
for ((index = 0; index < ${#user_args[@]}; index++)); do
  case "${user_args[index]}" in
    --output-dir)
      ((index + 1 < ${#user_args[@]})) || usage
      output_dir="${user_args[index + 1]}"
      ;;
    --output-dir=*) output_dir="${user_args[index]#--output-dir=}" ;;
    --phylo-dist-path)
      ((index + 1 < ${#user_args[@]})) || usage
      phylo_dir="${user_args[index + 1]}"
      ;;
    --phylo-dist-path=*) phylo_dir="${user_args[index]#--phylo-dist-path=}" ;;
    --validation-parquet|--validation-parquet=*) has_validation=1 ;;
    --neuron-one-thread-per-core) neuron_one_thread_per_core=1 ;;
  esac
done
[[ -n "$output_dir" && -n "$phylo_dir" ]] || usage

output_dir="$(realpath -m -- "$output_dir")"
output_parent="$(dirname -- "$output_dir")"
mkdir -p -- "$output_parent"
cache_dir="${GPN_TRAIN_CACHE_DIR:-${repo_dir}/.cache/neuron/gpn-star-training-lnc${NEURON_LOGICAL_NC_CONFIG}}"
cache_dir="$(realpath -m -- "$cache_dir")"
mkdir -p -- "$cache_dir"
dataset_cache_dir="${GPN_DATASET_CACHE_DIR:-${output_parent}/.gpn-datasets-cache}"
dataset_cache_dir="$(realpath -m -- "$dataset_cache_dir")"
mkdir -p -- "$dataset_cache_dir"

command -v systemd-run >/dev/null
command -v flock >/dev/null
command -v pgrep >/dev/null

one_thread_proxy_cpu_mask=""
one_thread_application_cpu_mask=""
taskset_exe=""
if ((neuron_one_thread_per_core)); then
  command -v lscpu >/dev/null
  taskset_exe="$(command -v taskset)"
  [[ "$NEURON_LOGICAL_NC_CONFIG" == 2 ]] || {
    echo "--neuron-one-thread-per-core currently requires the validated Trn2 LNC2 topology." >&2
    exit 64
  }
  one_thread_proxy_cpu_mask="32-47,80-95,128-143,176-191"
  one_thread_application_cpu_mask="0-31,48-79,96-127,144-175"
  cpu_topology="$(
    lscpu -p=CPU,NODE,SOCKET,CORE,ONLINE |
      "$python_exe" -c '
import os
import sys

rows = {}
for raw_line in sys.stdin:
    line = raw_line.strip()
    if not line or line.startswith("#"):
        continue
    fields = line.split(",")
    if len(fields) != 5:
        raise SystemExit("lscpu returned an unexpected row")
    cpu, node, socket, core = map(int, fields[:4])
    if fields[4] != "Y":
        raise SystemExit(f"CPU {cpu} is not online")
    rows[cpu] = (node, socket, core)

expected_cpus = set(range(192))
if set(rows) != expected_cpus:
    raise SystemExit("one-thread mode requires online CPUs 0-191 exactly")
if set(os.sched_getaffinity(0)) != expected_cpus:
    raise SystemExit("launcher affinity must contain CPUs 0-191 before isolation")
for cpu in range(192):
    core = cpu % 96
    node = 0 if core < 48 else 1
    if rows[cpu] != (node, node, core):
        raise SystemExit(
            f"unexpected topology for CPU {cpu}: {rows[cpu]}"
        )
print("ok")
'
  )"
  [[ "$cpu_topology" == ok ]] || {
    echo "Could not validate the fixed Trn2.48xlarge CPU affinity topology." >&2
    exit 70
  }
fi

if [[ -n "${NEURON_RT_NUM_CORES:-}" || -n "${NEURON_RT_VISIBLE_CORES:-}" ]]; then
  echo "Unset NEURON_RT_NUM_CORES and NEURON_RT_VISIBLE_CORES; this launcher pins cores." >&2
  exit 64
fi

if [[ "$mode" == gate ]]; then
  world_size=1
else
  world_size="${GPN_TRAIN_WORLD_SIZE:-}"
  [[ "$world_size" =~ ^[1-9][0-9]*$ ]] || {
    echo "Set GPN_TRAIN_WORLD_SIZE to the intended probe/full rank count." >&2
    exit 64
  }
fi

command -v neuron-ls >/dev/null
topology_summary="$(
  NEURON_LOGICAL_NC_CONFIG="$NEURON_LOGICAL_NC_CONFIG" neuron-ls -j |
    "$python_exe" -c '
import json
import sys

expected_lnc = int(sys.argv[1])
devices = json.load(sys.stdin)
if not isinstance(devices, list) or not devices:
    raise SystemExit("neuron-ls reported no Neuron devices")
core_ids = []
for device in devices:
    actual_lnc = int(device.get("logical_neuroncore_config", -1))
    if actual_lnc != expected_lnc:
        raise SystemExit(
            f"neuron-ls reported LNC{actual_lnc}, expected LNC{expected_lnc}"
        )
    ids = device.get("neuroncore_ids", [])
    if int(device.get("nc_count", -1)) != len(ids):
        raise SystemExit("neuron-ls returned an inconsistent logical-core count")
    core_ids.extend(int(core_id) for core_id in ids)
if sorted(core_ids) != list(range(len(core_ids))):
    raise SystemExit("logical NeuronCore IDs are not a contiguous zero-based range")
print(len(devices), len(core_ids))
' "$NEURON_LOGICAL_NC_CONFIG"
)"
read -r neuron_device_count logical_core_count <<< "$topology_summary"
[[ "$neuron_device_count" =~ ^[1-9][0-9]*$ && "$logical_core_count" =~ ^[1-9][0-9]*$ ]] || {
  echo "Could not validate the Neuron device topology." >&2
  exit 70
}

max_world_size="$logical_core_count"
if [[ "$NEURON_LOGICAL_NC_CONFIG" == 1 && "$max_world_size" -ge 128 ]]; then
  # PyTorch's signed int8 DeviceIndex overflows when exactly 128 devices are
  # visible in this TorchNeuron build, so retain one unusable LNC1 core.
  max_world_size=127
fi
((world_size <= max_world_size)) || {
  echo "GPN_TRAIN_WORLD_SIZE=${world_size} exceeds the ${max_world_size} usable LNC${NEURON_LOGICAL_NC_CONFIG} cores reported by neuron-ls." >&2
  exit 64
}

if [[ "$world_size" == 1 ]]; then
  visible_cores="0"
else
  visible_cores="0-$((world_size - 1))"
fi

export NEURON_COMPILE_SERVICE=0
export TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION=1
export TORCH_NEURONX_NEFF_CACHE_DIR="$cache_dir"

fingerprint="$(
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    fingerprint \
    -- "${user_args[@]}"
)"
short_fingerprint="${fingerprint:0:12}"
gate_marker="$cache_dir/GPN_STAR_TRAIN_GATE-${fingerprint}.json"
probe_marker="$cache_dir/GPN_STAR_TRAIN_PROBE-r${world_size}-${fingerprint}.json"
gate_dir="${output_dir}.compile-gate-${short_fingerprint}"
probe_dir="${output_dir}.probe-r${world_size}-${short_fingerprint}"

if [[ "$mode" == gate && -e "$gate_marker" ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$gate_marker" \
    --phase gate \
    --world-size 1 \
    verify \
    -- "${user_args[@]}"
  echo "The matching one-rank compile gate is already valid."
  exit 0
fi

if [[ "$mode" != gate ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$gate_marker" \
    --phase gate \
    --world-size 1 \
    verify \
    -- "${user_args[@]}"
fi

if [[ "$mode" == probe && -e "$probe_marker" ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$probe_marker" \
    --phase probe \
    --world-size "$world_size" \
    verify \
    -- "${user_args[@]}"
  echo "The matching r${world_size} bounded probe is already valid."
  exit 0
fi

if [[ "$mode" == full ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$probe_marker" \
    --phase probe \
    --world-size "$world_size" \
    verify \
    -- "${user_args[@]}"
fi

if pgrep -x walrus_driver >/dev/null || pgrep -x neuronx-cc >/dev/null; then
  echo "Refusing launch: a Neuron compiler process is already active." >&2
  exit 75
fi

total_kib="$(awk '/^MemTotal:/ {print $2}' /proc/meminfo)"
available_kib="$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)"
[[ "$total_kib" =~ ^[0-9]+$ && "$available_kib" =~ ^[0-9]+$ ]] || {
  echo "Could not read host memory from /proc/meminfo." >&2
  exit 70
}
total_bytes=$((total_kib * 1024))
default_memory_high=$((total_bytes * 60 / 100))
default_memory_max=$((total_bytes * 70 / 100))
default_min_available_gib=$((total_kib / 1024 / 1024 * 20 / 100))
((default_min_available_gib >= 16)) || default_min_available_gib=16

memory_high="${GPN_MEMORY_HIGH:-$default_memory_high}"
memory_max="${GPN_MEMORY_MAX:-$default_memory_max}"
min_available_gib="${GPN_MIN_AVAILABLE_GIB:-$default_min_available_gib}"
min_free_disk_gib="${GPN_MIN_FREE_DISK_GIB:-64}"
watchdog_floor_gib="${GPN_WATCHDOG_FLOOR_GIB:-$default_min_available_gib}"
resource_check_seconds="${GPN_RESOURCE_CHECK_SECONDS:-2}"
num_workers="${GPN_TRAIN_NUM_WORKERS:-0}"
tasks_max=$((world_size * 256))
((tasks_max >= 4096)) || tasks_max=4096

if ! awk -v have="$available_kib" -v need="$min_available_gib" \
  'BEGIN {exit !(have >= need * 1024 * 1024)}'; then
  echo "Refusing launch: MemAvailable is below ${min_available_gib} GiB." >&2
  exit 70
fi
for disk_path in "$output_parent" "$cache_dir" "$dataset_cache_dir"; do
  free_disk_kib="$(df -Pk -- "$disk_path" | awk 'NR == 2 {print $4}')"
  if ! awk -v have="$free_disk_kib" -v need="$min_free_disk_gib" \
    'BEGIN {exit !(have >= need * 1024 * 1024)}'; then
    echo "Refusing launch: $disk_path has less than ${min_free_disk_gib} GiB free." >&2
    exit 70
  fi
done

if [[ "$mode" == gate ]]; then
  phase_output="$gate_dir"
elif [[ "$mode" == probe ]]; then
  phase_output="$probe_dir"
else
  phase_output="$output_dir"
fi
resource_log="${phase_output}.resources.jsonl"
service_log="${phase_output}.safe-${mode}.log"
mkdir -p -- "$(dirname -- "$phase_output")"

trainer_args=(
  "${user_args[@]}"
  --device neuron
  --torch-compile
  --num-workers "$num_workers"
  --dataset-cache-dir "$dataset_cache_dir"
  --resource-log "$resource_log"
  --min-available-memory-gib "$watchdog_floor_gib"
  --min-free-disk-gib "$min_free_disk_gib"
  --resource-check-seconds "$resource_check_seconds"
)

if [[ "$mode" != full ]]; then
  trainer_args+=(
    --output-dir "$phase_output"
    --max-steps 1
    --warmup-steps 0
    --save-steps 1
    --log-steps 1
    --save-total-limit 1
    --resume-from-checkpoint none
    --no-load-best-at-end
  )
  if ((has_validation)); then
    trainer_args+=(--eval-steps 1 --max-eval-batches 1)
  else
    trainer_args+=(--eval-steps 0)
  fi
fi

trainer_command=("$python_exe" "$script_dir/train_gpn_star.py" "${trainer_args[@]}")
if ((world_size > 1)); then
  trainer_command=(
    "$python_exe" -m torch.distributed.run
    --standalone
    --nproc_per_node "$world_size"
    "$script_dir/train_gpn_star.py"
    "${trainer_args[@]}"
  )
fi
if ((neuron_one_thread_per_core)); then
  trainer_command=("$taskset_exe" --cpu-list "$one_thread_application_cpu_mask" "${trainer_command[@]}")
fi

job_lock="${GPN_TRAINIUM_JOB_LOCK:-/run/user/${UID}/gpn-star-neuron-job.lock}"
mkdir -p -- "$(dirname -- "$job_lock")"
guard_token="$("$python_exe" -c 'import uuid; print(uuid.uuid4())')"
env_pairs=(
  "PATH=$(dirname -- "$python_exe"):${PATH}"
  "PYTHONPATH=${repo_dir}/src${PYTHONPATH:+:${PYTHONPATH}}"
  "PYTHONUNBUFFERED=1"
  "OMP_NUM_THREADS=1"
  "MKL_NUM_THREADS=1"
  "MALLOC_ARENA_MAX=2"
  "TOKENIZERS_PARALLELISM=false"
  "NEURON_LOGICAL_NC_CONFIG=${NEURON_LOGICAL_NC_CONFIG}"
  "NEURON_RT_VISIBLE_CORES=${visible_cores}"
  "NEURON_COMPILE_SERVICE=${NEURON_COMPILE_SERVICE}"
  "NEURON_CC_FLAGS=${NEURON_CC_FLAGS}"
  "TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION=${TORCH_NEURONX_DISABLE_FALLBACK_EXECUTION}"
  "TORCH_NEURONX_NEFF_CACHE_DIR=${TORCH_NEURONX_NEFF_CACHE_DIR}"
  "GPN_TRAINIUM_GUARD_TOKEN=${guard_token}"
)
if ((neuron_one_thread_per_core)); then
  env_pairs+=("NEURON_RT_ONE_THREAD_PER_CORE=1")
  env_pairs+=("NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY=${one_thread_proxy_cpu_mask}")
  env_pairs+=("NEURON_RT_RANKS_PER_NETWORK_PROXY=1")
  env_pairs+=("NEURON_NUMA_PIN=0")
  env_pairs+=("TORCH_NEURONX_ENABLE_HOST_CC=0")
  env_pairs+=("GPN_TRAIN_APPLICATION_CPU_MASK=${one_thread_application_cpu_mask}")
  env_pairs+=("GPN_TRAIN_PROXY_CPU_MASK=${one_thread_proxy_cpu_mask}")
fi
[[ -z "${LD_LIBRARY_PATH:-}" ]] || env_pairs+=("LD_LIBRARY_PATH=${LD_LIBRARY_PATH}")

unit="gpn-star-train-${mode}-${UID}-$(date +%s)-$$"
echo "Launching ${mode} as ${unit} (LNC${NEURON_LOGICAL_NC_CONFIG}, world_size=${world_size}, ${neuron_device_count} Trainium devices, identity=${short_fingerprint})."
echo "Service log: ${service_log}"
echo "Resource log: ${resource_log}"
echo "Cgroup: MemoryHigh=${memory_high}, MemoryMax=${memory_max}, TasksMax=${tasks_max}, swap disabled."
if ((neuron_one_thread_per_core)); then
  echo "Runtime CPU isolation: application=${one_thread_application_cpu_mask}; proxy=${one_thread_proxy_cpu_mask}."
fi

systemd-run --user --wait --collect --unit="$unit" \
  --property=Type=exec \
  --property=MemoryAccounting=yes \
  --property="MemoryHigh=${memory_high}" \
  --property="MemoryMax=${memory_max}" \
  --property=MemorySwapMax=0 \
  --property=OOMPolicy=kill \
  --property="TasksMax=${tasks_max}" \
  --property="WorkingDirectory=${repo_dir}" \
  --property="StandardOutput=append:${service_log}" \
  --property="StandardError=append:${service_log}" \
  /usr/bin/flock --nonblock "$job_lock" \
  /usr/bin/env -u NEURON_RT_ONE_THREAD_PER_CORE \
  -u NEURON_RT_LOW_LATENCY_TASKS_CPU_AFFINITY \
  -u NEURON_RT_RANKS_PER_NETWORK_PROXY \
  -u NEURON_RT_ENABLE_HW_EXECUTION_BARRIER \
  -u NEURON_RT_DISABLE_EXECUTION_BARRIER \
  -u NEURON_NUMA_PIN \
  -u TORCH_NEURONX_ENABLE_HOST_CC \
  -u GPN_TRAIN_APPLICATION_CPU_MASK \
  -u GPN_TRAIN_PROXY_CPU_MASK \
  -u GPN_TRAIN_LOCAL_APPLICATION_CPU_MASK \
  "${env_pairs[@]}" "${trainer_command[@]}"

if [[ "$mode" == gate ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$gate_marker" \
    --phase gate \
    --world-size 1 \
    --result-dir "$gate_dir" \
    create \
    -- "${user_args[@]}"
elif [[ "$mode" == probe ]]; then
  "$python_exe" "$script_dir/gate_contract.py" \
    --repo-root "$repo_dir" \
    --cache-dir "$cache_dir" \
    --marker "$probe_marker" \
    --phase probe \
    --world-size "$world_size" \
    --result-dir "$probe_dir" \
    create \
    -- "${user_args[@]}"
fi
