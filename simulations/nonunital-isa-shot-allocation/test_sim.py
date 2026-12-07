"""Analytic, cross-engine, compilation, and reproducibility checks for Track 4."""

import importlib.util
from itertools import product
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

RUN = Path(__file__).with_name("run.py")
SPEC = importlib.util.spec_from_file_location("sim_nonunital_run", RUN)
sim = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(sim)


@pytest.mark.parametrize("gamma,dephase,probability", [(0, 0, 0), (0.2, 0.17, 0.3), (1, 0.5, 0), (0.3, 0, 1)])
def test_single_qubit_analytic_map(gamma, dephase, probability):
    xyz = np.array([0.3, -0.2, 0.5])
    rho = (sim.I + sum(a * p for a, p in zip(xyz, sim.PAULIS[1:]))) / 2
    damping = sim.damping_kraus(gamma, dephase)
    depol = sim.depolarizing_kraus(probability, 1)
    for kraus in (damping, depol):
        np.testing.assert_allclose(sum(k.conj().T @ k for k in kraus), sim.I, atol=1e-14, rtol=0)
    result = sim.apply_kraus(sim.apply_kraus(rho, damping, (0,)), depol, (0,))
    transverse = np.sqrt(1 - gamma) * (1 - 2 * dephase)
    expected = (1 - probability) * np.array([transverse * xyz[0], transverse * xyz[1],
                                             (1 - gamma) * xyz[2] + gamma])
    np.testing.assert_allclose([np.trace(result @ p) for p in sim.PAULIS[1:]], expected, atol=1e-14, rtol=0)
    assert np.linalg.eigvalsh(result).min() >= -1e-14


def test_entangled_two_qubit_shift_and_depolarizing():
    psi = np.array([np.sqrt(0.2), 0, 0, 1j * np.sqrt(0.8)])
    rho = np.outer(psi, psi.conj())
    probabilities = (0.2, 0.43)
    shares = (0.07, 0.14)
    updated = rho
    a, b = [], []
    for q, (gamma, p) in enumerate(zip(probabilities, shares)):
        updated = sim.apply_kraus(updated, sim.damping_kraus(gamma, 0.1), (q,))
        updated = sim.apply_kraus(updated, sim.depolarizing_kraus(p, 1), (q,))
        a.append((1 - p) * (1 - gamma))
        b.append((1 - p) * gamma)
    mean = -0.6
    expected = a[0] * a[1] + (a[0] * b[1] + a[1] * b[0]) * mean + b[0] * b[1]
    np.testing.assert_allclose(np.trace(updated @ np.kron(sim.Z, sim.Z)), expected, atol=1e-14, rtol=0)
    channel = sim.depolarizing_kraus(0.41, 2)
    np.testing.assert_allclose(sim.apply_kraus(updated, channel, (1, 0)),
                               0.59 * updated + 0.41 * np.eye(4) / 4, atol=1e-14, rtol=0)


def test_floor_with_shared_randomness_and_unital_limit():
    for gamma in (0.0, 0.16, 0.8):
        rows = sim.floor_experiment(list(range(9)) + [64], gamma=gamma)
        for row in rows:
            assert abs(row["z_formula"] - row["z_exact"]) <= 1e-12
            assert abs(row["second_formula"] - row["second_exact"]) <= 1e-12
        assert rows[-1]["second_exact"] == pytest.approx(rows[-1]["second_moment_limit"], abs=1e-12)
        assert (rows[-1]["second_moment_limit"] > 0) == (gamma > 0)


@pytest.mark.parametrize("model", sim.MODELS)
def test_numpy_pauli_and_kraus_outputs_agree(model):
    operations = sum(sim.logical_layers(4, model, 42), [])
    angles = [0.0, np.pi / 2, np.pi, 0.73]
    rho = sim.density_evolve(sim.initial_density(4, angles), operations, noisy=True)
    design = np.column_stack((np.ones(len(angles)), np.cos(angles), np.sin(angles)))
    expected = design @ sim.lowered_features(4, operations, 3, True)
    np.testing.assert_allclose(sim.exact_density_features(rho, 3), expected, atol=1e-12, rtol=0)


def test_twirled_lie_baseline():
    operations = sum(sim.logical_layers(6, "A3", 45), [])
    z = sim.output_observables(6, 0)[2:3]
    exact = sim.input_features(sim.pauli_propagate(z, operations, True, proxy="twirl"))[:, 0]
    np.testing.assert_allclose(sim.lie_z_features(6, operations), exact, atol=1e-12, rtol=0)


@pytest.mark.parametrize("noisy", [False, True])
def test_aer_independent_density_evolution(noisy):
    pytest.importorskip("qiskit_aer")
    operations = [("ry", (2,), -0.67), ("sx", (0,), 0.0), ("cx", (2, 0), 0.0), ("rz", (1,), 0.73)]
    rng = np.random.default_rng(44)
    matrix = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    rho = matrix @ matrix.conj().T
    rho /= np.trace(rho)
    expected = sim.density_evolve(rho, operations, noisy)
    measured = sim.aer_density(3, operations, 44, noisy, rho)
    np.testing.assert_allclose(measured, expected, atol=1e-12, rtol=0)


def test_isa_gate_depth_and_routing(tmp_path):
    pytest.importorskip("qiskit_aer")
    counts = {}
    for model in sim.MODELS:
        layers = sim.logical_layers(4, model, 42)
        logical, isa, operations, layout = sim.compile_layers(4, layers, 42, "ring")
        assert isa.depth() == max(sim.operation_levels(operations, 4))
        assert isa.depth() > logical.depth()
        assert isa.size() == len(operations)
        counts[model] = isa.count_ops()["cx"]
        assert max(sim.compile_verification(4, logical, isa, operations, layout, 42, tmp_path).values()) <= 1e-12
    assert counts == {"A3": 18, "A2": 12, "B3": 12}
    logical, isa, operations, layout = sim.compile_layers(4, layers, 42, "line")
    assert isa.count_ops()["cx"] > counts["B3"]
    assert all(abs(q[0] - q[1]) == 1 for gate, q, _ in operations if gate == "cx")
    assert max(sim.compile_verification(4, logical, isa, operations, layout, 42, tmp_path, "line").values()) <= 1e-12


@pytest.mark.parametrize("costs", [(0, 0, 0), (1, 2, 3), (7, 0, 0.001), (9, 1, 4), (0.25, 0.25, 0.25)])
def test_integer_shot_allocation_matches_exhaustive_search(costs):
    costs = np.array(costs)
    for budget in range(3, 14):
        chosen = sim.optimal_allocation(costs, budget)
        assert chosen.sum() == budget and chosen.min() >= 1
        exhaustive = [np.sum(costs / allocation) for allocation in product(range(1, budget), repeat=3)
                      if sum(allocation) == budget]
        assert np.sum(costs / chosen) == pytest.approx(min(exhaustive), abs=1e-13)


def test_pareto_optimality():
    rows = np.array([[1, 1, 1], [1, 1, 1], [2, 1, 1], [0, 5, 1], [2, 2, 0], [7, 4, 3]])
    assert sim.pareto_mask(rows).tolist() == [True, True, False, True, True, False]


def test_readout_shift_and_shadow_second_moment():
    mu = np.full(120_000, sim.READOUT_SHIFT + sim.READOUT_SCALE * 0.4)
    rng = np.random.default_rng(42)
    for shadow in (False, True):
        draws = sim.sample_shots(mu, 1, shadow, rng)
        assert draws.mean() == pytest.approx(mu[0], abs=0.012)
        assert (draws**2).mean() == pytest.approx(3 if shadow else 1, abs=0.025)


def test_parameter_shift_and_rank():
    rng = np.random.default_rng(42)
    features = rng.uniform(-0.2, 0.2, (24, 8))
    features[:, 3] = 0.6
    theta = np.array([0.37, -0.53])
    for readout in sim.OBSERVABLES:
        for axis in np.eye(2):
            difference = lambda h: sim.head_score(features, theta + h * axis, readout) - sim.head_score(
                features, theta - h * axis, readout)
            np.testing.assert_allclose(difference(1e-5) / 2e-5, difference(np.pi / 2) / 2, atol=1e-10, rtol=0)
        result = sim.train_head(features[:1], np.ones(1), features, np.ones(len(features)), 256, readout, 42, 4)
        assert result["max_fim_rank"] <= 1
        assert result["oracle_snr"] >= result["snr"] - 1e-12
        assert result["run_shots"] == 4096


def test_quick_cli_determinism(tmp_path):
    import json

    env = dict(os.environ, MPLCONFIGDIR="/tmp/mpl-cache", PYTHONDONTWRITEBYTECODE="1")
    first, second = tmp_path / "first", tmp_path / "second"
    for destination in (first, second):
        subprocess.run([sys.executable, str(RUN), "--quick", "--seed", "42", "--no-plots",
                        "--output", str(destination)], env=env, check=True, timeout=45)
    summary = json.loads((first / "summary_metrics.json").read_text())
    assert summary["seeds"] == [42]
    assert summary["sweep_rows"] == 27
    assert summary["floor"]["maximum_error"] <= 1e-12
    expected = {"summary_metrics.json", "moments.csv", "noise_compilation.csv",
                "training.csv", "pareto.csv", "lie_sim.csv"}
    assert {p.name for p in first.iterdir()} == {p.name for p in second.iterdir()} == expected
    for name in expected:
        assert (first / name).read_bytes() == (second / name).read_bytes()
