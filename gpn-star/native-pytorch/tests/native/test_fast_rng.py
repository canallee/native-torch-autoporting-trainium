from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import gpn_star_neuron as G


def test_logical_nc_config_validation(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("NEURON_LOGICAL_NC_CONFIG", raising=False)
    assert G._logical_nc_config() == 1
    for value in ("1", "2"):
        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", value)
        assert G._logical_nc_config() == int(value)
    for value in ("0", "3", "two", "1.0", ""):
        monkeypatch.setenv("NEURON_LOGICAL_NC_CONFIG", value)
        with pytest.raises(ValueError, match="must be 1 or 2"):
            G._logical_nc_config()


@pytest.mark.parametrize(
    ("total", "lnc", "expected"),
    [
        (0, 2, 0),
        (1, 2, 256),
        (255, 2, 256),
        (256, 2, 256),
        (257, 2, 512),
        (127, 1, 128),
        (128, 1, 128),
        (129, 1, 256),
    ],
)
def test_padded_rng_elements(total: int, lnc: int, expected: int):
    assert G._padded_rng_elements(total, lnc) == expected


def test_padded_rng_elements_rejects_negative_count():
    with pytest.raises(ValueError, match="non-negative"):
        G._padded_rng_elements(-1, 2)


@pytest.mark.parametrize(("lnc", "shape"), [(1, (128, 6)), (2, (128, 12))])
def test_fast_rng_state_shape(lnc: int, shape: tuple[int, int]):
    assert G._fast_rng_state_shape(lnc) == shape


def test_lnc2_rng_simulator_uses_both_programs():
    nki = pytest.importorskip("nki")
    from gpn_star_neuron.fast_rng import generate_random_fast_2d_lnc2

    columns = 258
    output = np.zeros((128, columns), dtype=np.int32)
    result = nki.simulate(generate_random_fast_2d_lnc2[2])(output, columns)

    halfway = columns // 2
    assert result.shape == output.shape
    assert np.count_nonzero(result[:, :halfway]) > 0
    assert np.count_nonzero(result[:, halfway:]) > 0
    assert not np.array_equal(result[:, :halfway], result[:, halfway:])

    raw_uint32 = result.astype(np.uint32, copy=False)
    uniform = ((raw_uint32 & 0x7FFFFF) | 0x3F800000).view(np.float32) - 1.0
    assert 0.48 < float(uniform.mean()) < 0.52
    assert 0.08 < float((uniform < 0.1).mean()) < 0.12


def test_lnc2_rng_simulator_rejects_odd_column_count():
    nki = pytest.importorskip("nki")
    from gpn_star_neuron.fast_rng import generate_random_fast_2d_lnc2

    output = np.zeros((128, 3), dtype=np.int32)
    with pytest.raises(AssertionError, match="split evenly"):
        nki.simulate(generate_random_fast_2d_lnc2[2])(output, 3)


def test_lnc2_seed_kernel_simulator_returns_shared_seed():
    nki = pytest.importorskip("nki")
    from gpn_star_neuron.fast_rng import set_rng_state_gpsimd_lnc2

    seed = np.zeros((1, 6), dtype=np.uint32)
    seed[0, 0] = 42
    result = nki.simulate(set_rng_state_gpsimd_lnc2[2])(seed)
    np.testing.assert_array_equal(result, seed)


def test_lnc2_full_state_kernels_simulate():
    nki = pytest.importorskip("nki")

    from gpn_star_neuron.fast_rng import (
        get_rng_state_gpsimd_all_lanes_lnc2,
        set_rng_state_gpsimd_all_lanes_lnc2,
    )

    output = np.zeros((128, 12), dtype=np.int32)
    state = nki.simulate(get_rng_state_gpsimd_all_lanes_lnc2[2])(output)
    assert state.shape == (128, 12)
    assert np.count_nonzero(state[:, :6]) > 0
    assert np.count_nonzero(state[:, 6:]) > 0
    restored = nki.simulate(set_rng_state_gpsimd_all_lanes_lnc2[2])(state.copy())
    np.testing.assert_array_equal(restored, state)

    # Exercise set and get in one simulator context with high-bit words. A DMA
    # numeric cast between external int32 and internal uint32 would corrupt
    # these values; the production kernels deliberately use bitcast views.
    @nki.jit
    def full_state_round_trip(source, destination):
        set_rng_state_gpsimd_all_lanes_lnc2(source)
        return get_rng_state_gpsimd_all_lanes_lnc2(destination)

    source_uint32 = np.random.default_rng(7).integers(
        0, 2**32, size=(128, 12), dtype=np.uint32
    )
    destination = np.zeros((128, 12), dtype=np.int32)
    round_tripped = nki.simulate(full_state_round_trip[2])(
        source_uint32.view(np.int32), destination
    )
    np.testing.assert_array_equal(round_tripped.view(np.uint32), source_uint32)


def test_enable_fast_dropout_uses_lnc2_hop_grid_in_fresh_process():
    pytest.importorskip("torch_neuronx")
    repo_root = Path(__file__).resolve().parents[2]
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repo_root / "src")
    environment["NEURON_LOGICAL_NC_CONFIG"] = "2"
    code = """
import gpn_star_neuron as G
from torch_neuronx.python_ops.nki_kernels import rng_state

assert G.enable_fast_dropout_rng() == "vendored-2d-lnc2"
assert rng_state._gpn_star_fast_rng_lnc == 2
assert rng_state.set_rng_state_gpsimd.lnc == 2
assert rng_state.set_rng_state_gpsimd.barrier_check is True
closure = dict(zip(rng_state.rand.__code__.co_freevars, rng_state.rand.__closure__))
assert closure["wrapped_rand_2d"].cell_contents.grid == (2,)
"""
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        env=environment,
        check=True,
    )
