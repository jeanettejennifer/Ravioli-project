import numpy as np
import pytest
import stim
from qldpc import codes
from qldpc.objects import Pauli

from circuits.paper_codes import BB36Code
from sweeps.inter_code_merge_stim_sweep import get_PCMs, merged_measurement_circuit


@pytest.mark.parametrize("basis,other,error", [(Pauli.Z, Pauli.X, "X_ERROR"), (Pauli.X, Pauli.Z, "Z_ERROR")])
def test_bb_surface_joint_logical_flips(basis, other, error):
    bb, surface = BB36Code(), codes.SurfaceCode(3, rotated=True)
    circuit, merged = merged_measurement_circuit(bb, code2=surface, logical_basis=basis, rounds=1)
    assert merged["qubit_index_ranges"]["patch1_data"] == (0, 36)
    offset = merged["patch2_offset"]
    assert merged["qubit_index_ranges"]["patch2_data"] == (offset, offset + 9)
    boundary = next(i + 1 for i, op in enumerate(circuit) if op.name == "TICK")
    left = np.flatnonzero(bb.get_logical_ops(other)[0])
    right = offset + np.flatnonzero(surface.get_logical_ops(other)[0])
    for flip_left, flip_right in [(False, False), (True, False), (False, True), (True, True)]:
        faults = stim.Circuit()
        if flip_left:
            faults.append(error, left, 1)
        if flip_right:
            faults.append(error, right, 1)
        test = circuit[:boundary] + faults + circuit[boundary:]
        test.detector_error_model()
        dets, obs = test.compile_detector_sampler().sample(8, separate_observables=True)
        assert not dets.any()
        assert obs.shape == (8, 1) and np.all(obs == (flip_left ^ flip_right))


def test_css_blocks_need_not_have_equal_row_counts():
    h = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0], [0, 0, 0, 0, 0, 1]])
    hx, hz = get_PCMs(h)
    np.testing.assert_array_equal(hx, [[1, 1, 0]])
    np.testing.assert_array_equal(hz, [[1, 1, 0], [0, 0, 1]])
