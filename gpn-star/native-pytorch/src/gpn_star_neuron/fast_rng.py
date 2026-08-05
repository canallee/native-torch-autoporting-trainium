# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Trainium2 all-lane RNG backport from AWS Neuron's NKI library.

The NKI 0.4 kernel installed on this node fills all 128 GPSIMD lanes but
copies only lane zero.  AWS fixed that bottleneck after the installed release.
This vendored kernel is the upstream implementation from commit
f6db353a2cc5b10f355ab5f36725e65034aab527, retained here until the node's
Neuron stack provides ``generate_random_fast`` itself.  The LNC2 variant below
extends that algorithm across both physical NeuronCores in one logical core.
"""

import nki
import nki.isa as nisa
import nki.language as nl


NUM_LANES = 128
NUM_RNG_SEEDS = 6
DTYPE_SIZE_INT32 = 4


def _set_per_lane_rng_state(base_state, stream_offset=0):
    """Seed each GPSIMD lane with a distinct state and optional core offset."""
    lane_offset = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.iota(
        dst=lane_offset,
        pattern=[[0, NUM_RNG_SEEDS]],
        offset=stream_offset,
        channel_multiplier=1,
    )
    per_lane_seeds = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.tensor_tensor(
        dst=per_lane_seeds,
        data1=base_state,
        data2=lane_offset,
        op=nl.add,
    )
    nisa.rand_set_state(
        src_seeds=per_lane_seeds,
        engine=nisa.gpsimd_engine,
    )


@nki.jit
def set_rng_state_gpsimd_lnc2(tensor_state: nl.ndarray):
    """Seed both GPSIMD engines when one logical NeuronCore spans two cores.

    The installed state-setting kernel is an LNC1 launch.  Calling it while the
    runtime is configured for LNC2 fails before the first training graph is
    captured.  This SPMD kernel executes once on each physical core, broadcasts
    the user seed to that core's 128 GPSIMD lanes, and returns the shared input
    rather than racing on a separately allocated output tensor.
    """
    seed = nl.ndarray(
        shape=(1, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=seed, src=tensor_state.view(nl.uint32))
    state = nl.broadcast_to(seed, (NUM_LANES, NUM_RNG_SEEDS))
    nisa.rand_set_state(src_seeds=state, engine=nisa.gpsimd_engine)
    nisa.core_barrier(data=tensor_state, cores=(0, 1))
    return tensor_state


@nki.jit
def get_rng_state_gpsimd_all_lanes(output: nl.ndarray):
    """Capture all 128 GPSIMD lane states for an LNC1 logical core."""
    state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.rand_get_state(dst=state, engine=nisa.gpsimd_engine)
    nisa.dma_copy(dst=output.view(nl.uint32), src=state)
    return output


@nki.jit
def set_rng_state_gpsimd_all_lanes(tensor_state: nl.ndarray):
    """Restore all 128 GPSIMD lane states for an LNC1 logical core."""
    state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(dst=state, src=tensor_state.view(nl.uint32))
    nisa.rand_set_state(src_seeds=state, engine=nisa.gpsimd_engine)
    return tensor_state


@nki.jit
def get_rng_state_gpsimd_all_lanes_lnc2(output: nl.ndarray):
    """Capture both cores' 256 GPSIMD lane states into ``[128, 12]``."""
    program_id = nl.program_id(0)
    state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.rand_get_state(dst=state, engine=nisa.gpsimd_engine)
    column_start = program_id * NUM_RNG_SEEDS
    nisa.dma_copy(
        dst=output.view(nl.uint32)[
            :, column_start : column_start + NUM_RNG_SEEDS
        ],
        src=state,
    )
    nisa.core_barrier(data=output, cores=(0, 1))
    return output


@nki.jit
def set_rng_state_gpsimd_all_lanes_lnc2(tensor_state: nl.ndarray):
    """Restore both cores' 256 GPSIMD lane states from ``[128, 12]``."""
    program_id = nl.program_id(0)
    column_start = program_id * NUM_RNG_SEEDS
    state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.dma_copy(
        dst=state,
        src=tensor_state.view(nl.uint32)[
            :, column_start : column_start + NUM_RNG_SEEDS
        ],
    )
    nisa.rand_set_state(src_seeds=state, engine=nisa.gpsimd_engine)
    nisa.core_barrier(data=tensor_state, cores=(0, 1))
    return tensor_state


@nki.jit
def generate_random_fast(output: nl.ndarray, n_elements: int):
    """Generate flat int32 random data while consuming all 128 GPSIMD lanes."""
    base_state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.rand_get_state(dst=base_state, engine=nisa.gpsimd_engine)
    _set_per_lane_rng_state(base_state)

    lane_free = (nl.tile_size.total_available_sbuf_size // DTYPE_SIZE_INT32) // NUM_LANES
    chunk = NUM_LANES * lane_free
    n_full_tiles, remainder = divmod(n_elements, chunk)

    for tile_idx in nl.sequential_range(n_full_tiles):
        offset = tile_idx * chunk
        random_buffer = nl.ndarray([NUM_LANES, lane_free], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        out_tile = output[0, offset : offset + chunk].reshape((NUM_LANES, lane_free))
        nisa.dma_copy(dst=out_tile, src=random_buffer)

    if remainder > 0:
        offset = n_full_tiles * chunk
        random_buffer = nl.ndarray([NUM_LANES, remainder], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        nisa.dma_copy(
            dst=output[0:1, offset : offset + remainder],
            src=random_buffer[0:1, 0:remainder],
        )
    return output


@nki.jit
def generate_random_fast_2d(output: nl.ndarray, n_columns: int):
    """NKI-0.4-compatible all-lane RNG with a physical ``[128, F]`` output.

    NKI 0.4 exposes ``reshape`` on an HBM slice but does not lower the upstream
    flat-output alias correctly.  Giving HBM its physical partitioned shape
    makes the same full-lane DMA explicit and avoids that newer view feature.
    The Python wrapper flattens the completed output back to the requested
    dropout tensor shape.
    """
    base_state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.rand_get_state(dst=base_state, engine=nisa.gpsimd_engine)
    _set_per_lane_rng_state(base_state)

    lane_free = (nl.tile_size.total_available_sbuf_size // DTYPE_SIZE_INT32) // NUM_LANES
    n_full_tiles, remainder = divmod(n_columns, lane_free)
    for tile_idx in nl.sequential_range(n_full_tiles):
        offset = tile_idx * lane_free
        random_buffer = nl.ndarray([NUM_LANES, lane_free], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        nisa.dma_copy(
            dst=output[:, offset : offset + lane_free],
            src=random_buffer,
        )

    if remainder > 0:
        offset = n_full_tiles * lane_free
        random_buffer = nl.ndarray([NUM_LANES, remainder], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        nisa.dma_copy(dst=output[:, offset : offset + remainder], src=random_buffer)
    return output


@nki.jit
def generate_random_fast_2d_lnc2(output: nl.ndarray, n_columns: int):
    """Fill a physical ``[128, F]`` output cooperatively under LNC2.

    ``n_columns`` must be even.  Each physical core writes exactly half of the
    shared-HBM columns, so there are no duplicate writes.  Core one offsets its
    128 per-lane RNG streams from core zero's streams before generation.  The
    Python wrapper pads dropout tensors to a multiple of 256 elements, which
    makes this equal-sized partition valid for every captured tensor shape.
    """
    n_programs = nl.num_programs(0)
    program_id = nl.program_id(0)
    assert n_programs == 2, "generate_random_fast_2d_lnc2 requires an LNC2 launch"
    assert n_columns % n_programs == 0, "LNC2 RNG columns must split evenly"

    columns_per_program = n_columns // n_programs
    program_column_start = program_id * columns_per_program
    base_state = nl.ndarray(
        shape=(NUM_LANES, NUM_RNG_SEEDS),
        dtype=nl.uint32,
        buffer=nl.sbuf,
    )
    nisa.rand_get_state(dst=base_state, engine=nisa.gpsimd_engine)
    _set_per_lane_rng_state(
        base_state,
        stream_offset=program_id * NUM_LANES,
    )

    lane_free = (nl.tile_size.total_available_sbuf_size // DTYPE_SIZE_INT32) // NUM_LANES
    n_full_tiles, remainder = divmod(columns_per_program, lane_free)
    for tile_idx in nl.sequential_range(n_full_tiles):
        offset = program_column_start + tile_idx * lane_free
        random_buffer = nl.ndarray([NUM_LANES, lane_free], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        nisa.dma_copy(
            dst=output[:, offset : offset + lane_free],
            src=random_buffer,
        )

    if remainder > 0:
        offset = program_column_start + n_full_tiles * lane_free
        random_buffer = nl.ndarray([NUM_LANES, remainder], dtype=nl.int32, buffer=nl.sbuf)
        nisa.rng(dst=random_buffer, engine=nisa.engine.gpsimd)
        nisa.dma_copy(dst=output[:, offset : offset + remainder], src=random_buffer)

    # Both cores return the same shared tensor.  Ensure neither caller can
    # consume it before its peer's disjoint DMA writes have completed.
    nisa.core_barrier(data=output, cores=(0, 1))
    return output
