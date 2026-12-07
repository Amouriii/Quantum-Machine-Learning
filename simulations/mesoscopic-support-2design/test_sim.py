"""Independent invariants and entry-point tests for Proposal 2."""

import importlib.util
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

RUN = Path(__file__).with_name("run.py")
SPEC = importlib.util.spec_from_file_location("sim_mesoscopic_run", RUN)
sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sim)


def single_qubit_cliffords():
    def canonical(unitary):
        flat = unitary.ravel()
        first = flat[np.argmax(np.abs(flat) > 1e-8)]
        return tuple(np.round(flat * abs(first) / first, 8))

    rotations = [sim.rotation(axis, np.pi/2) for axis in (1, 3)]
    visited = {canonical(np.eye(2))}
    gates = [np.eye(2)]
    for gate in gates:
        for rotation in rotations:
            new = rotation @ gate
            key = canonical(new)
            if key not in visited:
                gates.append(new)
                visited.add(key)
    return gates


def test_exact_clifford_design_and_frame_identity():
    gates = single_qubit_cliffords()
    assert len(gates) == 24
    choi = np.mean([sim.choi_for_unitary(gate) for gate in gates], axis=0)
    np.testing.assert_allclose(choi, sim.haar_choi(2), atol=1e-14)
    assert np.linalg.norm(choi, "fro")**2 == pytest.approx(2)
    inclusive_frame = (sim.frame_potential(gates) * 23 + 2**4) / 24
    assert inclusive_frame == pytest.approx(2)


@pytest.mark.parametrize("d", [2, 4])
def test_weingarten_fixed_space_projection_and_spectrum(d):
    rng = sim.rng_for(42, d)
    matrix = rng.normal(size=(d*d, d*d)) + 1j*rng.normal(size=(d*d, d*d))
    result = sim.haar_moment_action(matrix, d)
    choi = sim.haar_choi(d).reshape((d*d,)*4)
    np.testing.assert_allclose(result, np.einsum("iajb,ij->ab", choi, matrix), atol=2e-14)
    np.testing.assert_allclose(sim.haar_moment_action(result, d), result, atol=1e-14)
    fixed = np.eye(d*d)
    np.testing.assert_allclose(sim.haar_moment_action(fixed, d), fixed)
    np.testing.assert_allclose(sim.haar_moment_action(sim.swap(d), d), sim.swap(d))
    assert np.trace(result) == pytest.approx(np.trace(matrix))
    assert np.trace(result @ sim.swap(d)) == pytest.approx(np.trace(matrix @ sim.swap(d)))
    superoperator = choi.transpose(1, 3, 0, 2).reshape(d**4, d**4)
    np.testing.assert_allclose(np.linalg.eigvalsh(superoperator), [0]*(d**4-2)+[1, 1],
                               atol=1e-14)


def test_shallow_moments_diamonds_and_relative_order():
    ref = sim.haar_choi(4)
    shallow = sim.shallow_choi(3)
    rng = sim.rng_for(42, 10)
    sample = np.mean([sim.choi_for_unitary(sim.shallow_unitary(3, rng))
                      for _ in range(1800)], axis=0)
    np.testing.assert_allclose(shallow, sample, atol=0.033)
    assert np.linalg.eigvalsh(shallow)[0] > -1e-12
    assert np.trace(shallow) == pytest.approx(16)
    mixed = sim.channel_metrics((shallow+ref)/2, ref)
    pure = sim.channel_metrics(shallow, ref)
    for metrics in (mixed, pure):
        assert 0 < metrics["epsilon_add_lower"] <= metrics["epsilon_add_upper"] <= 2
        assert metrics["epsilon_add_lower"] >= np.sqrt(metrics["frame_defect_exact"]) / 16
    assert mixed["frame_defect_exact"] == pytest.approx(pure["frame_defect_exact"]/4)
    for key in ("epsilon_add_lower", "epsilon_rel", "epsilon_square_rel"):
        assert mixed[key] == pytest.approx(pure[key]/2)
    assert mixed["square_relative_lower_factor"] >= 0.5 - 1e-12


def test_adjoint_gram_index_order():
    gate = sim.haar_unitary(4, sim.rng_for(42))
    gram = sim.adjoint_gram(sim.choi_for_unitary(gate))
    vector = np.kron(gate.T, gate.conj().T).ravel()
    np.testing.assert_allclose(gram, np.outer(vector, vector.conj()), atol=1e-14)


def test_two_independent_local_designs_match_haar_gradient_control():
    d = 4
    assert sim.exact_product_moment(2, [((0, 1),)]*2, (0,)) == pytest.approx(1/(d+1))
    expected_gradient = d*d / (2 * (d*d-1) * (d+1))
    assert sim.exact_product_moment(2, [((0, 1),)]*2, (0,), 0) == pytest.approx(expected_gradient)


def test_gradient_finite_difference_variance_and_parameter_shift():
    rng = sim.rng_for(42)
    n, depth = 4, 4
    inputs = rng.uniform(-np.pi, np.pi, size=(3, n))
    support = [(0,), (0, 2), tuple(range(n))]
    schedule = sim.matchings(n, depth, "line_contiguous")
    estimates, finite = [], []
    for _ in range(24):
        layers = sim.make_layers(schedule, rng)
        values, gradient = sim.probe_values(inputs, layers, support)
        np.testing.assert_allclose(values, sim.readouts(sim.evolve(inputs, layers), support), atol=1e-13)
        h = 1e-5
        plus = sim.readouts(sim.evolve(inputs, layers, (1, 0, h)), support)
        minus = sim.readouts(sim.evolve(inputs, layers, (1, 0, -h)), support)
        shifted = [sim.readouts(sim.evolve(inputs, layers, (1, 0, angle)), support)
                   for angle in (np.pi/2, -np.pi/2)]
        np.testing.assert_allclose(gradient, (shifted[0]-shifted[1])/2, atol=1e-13)
        estimates.append(gradient)
        finite.append((plus-minus)/(2*h))
    np.testing.assert_allclose(estimates, finite, atol=1e-9)
    np.testing.assert_allclose(np.var(estimates, axis=0, ddof=1), np.var(finite, axis=0, ddof=1),
                               atol=1e-10)


def test_exact_cone_pauli_and_work_budget():
    rng = sim.rng_for(42)
    n = 6
    inputs = rng.uniform(-np.pi, np.pi, size=(5, n))
    layers = sim.make_layers(sim.matchings(n, 2, "line_contiguous"), rng)
    support = (0,)
    sites, reduced = sim.cone(layers, support)
    assert len(sites) < n
    expected = sim.readouts(sim.evolve(inputs, layers), [support])[:, 0]
    np.testing.assert_allclose(sim.readouts(sim.evolve(inputs[:, sites], reduced), [(0,)])[:, 0],
                               expected, atol=1e-13)
    pauli, work, _ = sim.truncated_pauli(inputs, layers, support, cutoff=n)
    np.testing.assert_allclose(pauli, expected, atol=1e-13)
    assert work > 0
    depleted, _, _ = sim.truncated_pauli(inputs, layers, support, cutoff=1, budget=1)
    assert depleted is None
    with pytest.raises(ValueError, match="starting observable"):
        sim.truncated_pauli(inputs, layers, support, cutoff=0)


def test_binary_information_bounds_and_endpoint_stability():
    f = np.array([-1, -0.3, 0, 0.3, 1])
    v = np.mean(f**2)
    value = sim.binary_information((1 + f) / 2)
    assert v/2 <= value <= np.log(2)*v
    assert sim.binary_information(np.ones(4)) == 0


def test_cli_quick_seed_42_is_byte_deterministic(tmp_path):
    directories = [tmp_path / name for name in ("first", "second")]
    for target in directories:
        subprocess.run([sys.executable, str(RUN), "--quick", "--seed", "42",
                        "--output-dir", str(target)], check=True, capture_output=True, text=True)
    assert {p.name for p in directories[0].iterdir()} == {p.name for p in directories[1].iterdir()}
    assert (directories[0] / "summary_metrics.json").is_file()
    for artifact in directories[0].iterdir():
        assert artifact.read_bytes() == (directories[1] / artifact.name).read_bytes()


def test_qiskit_cross_verification(tmp_path):
    pytest.importorskip("qiskit")
    pytest.importorskip("openqasm3")
    pytest.importorskip("qiskit_qasm3_import")
    result = sim.verify_qiskit(42, tmp_path)
    assert len(result["cases"]) == len(sim.GEOMETRIES)
    for case in result["cases"]:
        assert case["state_error"] < 1e-12
        assert case["expectation_error"] < 1e-12
        assert case["gradient_error"] < 1e-12
        assert case["qasm3_phase_aligned_state_error"] < 1e-12
        assert (tmp_path / case["qasm3"]).read_text().startswith("OPENQASM 3.0;")
