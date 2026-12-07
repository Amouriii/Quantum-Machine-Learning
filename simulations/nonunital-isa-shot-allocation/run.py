"""Reproduce the Proposal 4 noise, compilation, and shot-budget experiment."""

import argparse
import csv
from functools import lru_cache
from itertools import product
import json
import math
import os
from pathlib import Path
import subprocess
import sys

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np

I, X, Y, Z = PAULIS = np.array(
    [[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]]
)
H = (X + Z) / np.sqrt(2)
CX = np.eye(4, dtype=complex)[[0, 3, 2, 1]]  # First local qubit controls (LSB).
CZ = np.diag([1, 1, 1, -1])
T1, T2 = 150e-6, 100e-6
GATE_1Q, GATE_2Q = 60e-9, 300e-9
P_DEP = 0.01
FLIP_01, FLIP_10 = 0.01, 0.03
READOUT_SHIFT = FLIP_10 - FLIP_01
READOUT_SCALE = 1 - FLIP_01 - FLIP_10
MODELS = ("A3", "A2", "B3")
OBSERVABLES = ("Z0", "projector", "shadow")
DEPTHS = {"A3": 3, "A2": 2, "B3": 3}
FEATURES = np.array([[1, 1, 0], [1, 0, 1], [1, -1, 0]], dtype=float)
TOL = 1e-12


def rotation(pauli, angle):
    return np.cos(angle / 2) * I - 1j * np.sin(angle / 2) * pauli


@lru_cache(maxsize=None)
def pauli_basis(width):
    if width == 1:
        return PAULIS
    return np.array([np.kron(high, low) for high in pauli_basis(width - 1) for low in PAULIS])


def damping_kraus(gamma, dephase=0.0):
    """Dephase is the probability of a phase flip, after amplitude damping."""
    if not (0 <= gamma <= 1 and 0 <= dephase <= 0.5):
        raise ValueError("Expected gamma in [0, 1] and phase-flip probability in [0, 0.5].")
    ad = (np.diag([1, np.sqrt(1 - gamma)]), np.array([[0, np.sqrt(gamma)], [0, 0]]))
    if not dephase:
        return ad
    return tuple(op @ k for op in (np.sqrt(1 - dephase) * I, np.sqrt(dephase) * Z) for k in ad)


def depolarizing_kraus(probability, width):
    if not (0 <= probability <= 1 and width >= 1):
        raise ValueError("Expected a depolarizing probability in [0, 1] and positive width.")
    weights = np.full(4**width, probability / 4**width)
    weights[0] += 1 - probability
    return tuple(np.sqrt(weights)[:, None, None] * pauli_basis(width))


def relaxation(duration):
    gamma = -np.expm1(-duration / T1)
    dephase = -np.expm1(-duration * (1 / T2 - 1 / (2 * T1))) / 2
    return float(gamma), float(dephase)


@lru_cache(maxsize=None)
def local_indices(n, qubits):
    spectators = sorted(set(range(n)).difference(qubits))
    base = np.zeros(2**len(spectators), dtype=int)
    for i, q in enumerate(spectators):
        base |= ((np.arange(len(base)) >> i) & 1) << q
    return [base | sum(((j >> i) & 1) << q for i, q in enumerate(qubits))
            for j in range(2**len(qubits))]


def apply_kraus(rho, kraus, qubits):
    """Apply an exact local Kraus sum to a matrix or a batch (little endian)."""
    indices = local_indices(rho.shape[-1].bit_length() - 1, tuple(qubits))
    dimension = len(indices)
    transfer = sum(np.kron(k, k.conj()) for k in kraus)
    output = np.zeros_like(rho, dtype=complex)
    for target, row in enumerate(transfer):
        u, v = divmod(target, dimension)
        block = output[..., indices[u][:, None], indices[v]].copy()
        for source in np.flatnonzero(row):
            i, j = divmod(source, dimension)
            block += row[source] * rho[..., indices[i][:, None], indices[j]]
        output[..., indices[u][:, None], indices[v]] = block
    return output


def gate_matrix(name, angle):
    if name in ("rx", "ry", "rz"):
        return rotation(PAULIS[("rx", "ry", "rz").index(name) + 1], angle)
    if name == "rxx":
        return np.cos(angle / 2) * np.eye(4) - 1j * np.sin(angle / 2) * np.kron(X, X)
    return {"sx": (I - 1j * X) * (0.5 + 0.5j), "x": X, "h": H, "cx": CX, "cz": CZ}[name]


def gate_channels(operation, noisy):
    name, qubits, angle = operation
    matrix = gate_matrix(name, angle)
    yield (matrix,), qubits
    if noisy and name != "rz":  # Virtual Z is assigned zero duration.
        duration = GATE_1Q if len(qubits) == 1 else GATE_2Q
        damping = damping_kraus(*relaxation(duration))
        for q in qubits:
            yield damping, (q,)
        if len(qubits) == 2:
            yield depolarizing_kraus(P_DEP, 2), qubits


def density_evolve(rho, operations, noisy=False):
    for op in operations:
        for kraus, qubits in gate_channels(op, noisy):
            rho = apply_kraus(rho, kraus, qubits)
    return rho


def initial_density(n, angles):
    psi = np.zeros((len(angles), 2**n))
    psi[:, 0] = np.cos(np.array(angles) / 2)
    psi[:, 1] = np.sin(np.array(angles) / 2)
    return psi[:, :, None] * psi[:, None, :]


def local_ptm(kraus, width):
    basis = pauli_basis(width)
    forward = sum(k @ basis @ k.conj().T for k in kraus)
    transfer = np.einsum("ijk,lkj->il", basis, forward).real / 2**width
    transfer[abs(transfer) < 1e-15] = 0
    return transfer


@lru_cache(maxsize=8192)
def operation_ptms(operation, noisy, proxy):
    """Adjoint PTMs in reverse subchannel order, optionally using a twirled proxy."""
    channels = list(gate_channels(operation, noisy))
    result = []
    for idx, (kraus, qubits) in reversed(list(enumerate(channels))):
        transfer = local_ptm(kraus, len(qubits))
        if proxy and idx and len(qubits) == 1:
            q_iso = np.trace(transfer[1:, 1:]) / 3
            transfer[1:, 1:] = q_iso * np.eye(3)
            # Retain the original affine reset term only in the hybrid proxy.
            if proxy == "twirl":
                transfer[1:, 0] = 0
        result.append((qubits, transfer.T))
    return tuple(result)


def pauli_propagate(coefficients, operations, noisy=False, proxy=None):
    """Evolve a batch of Pauli coefficient tensors using exact local adjoints."""
    n = coefficients.ndim - 1
    for op in reversed(operations):
        for qubits, adjoint in operation_ptms(op, noisy, proxy):
            # Descending tensor axes put the first listed qubit in the low base-4 digit.
            axes = tuple(n - q for q in reversed(qubits))
            destinations = tuple(range(1, len(axes) + 1))
            moved = np.moveaxis(coefficients, axes, destinations)
            blocks = moved.reshape(len(moved), len(adjoint), -1)
            # Sparse PTMs avoid a dense BLAS multiply for native Clifford operations.
            updated = np.zeros_like(blocks)
            for i, j in zip(*np.nonzero(adjoint)):
                updated[:, i] += adjoint[i, j] * blocks[:, j]
            coefficients = np.moveaxis(updated.reshape(moved.shape), destinations, axes)
    return coefficients


def output_observables(n, q):
    """Pauli tensors for local X,Y,Z and a qubit projected through other readouts."""
    zero_effect = np.array([1 + READOUT_SHIFT, 0, 0, READOUT_SCALE]) / 2
    output = np.zeros((8,) + (4,) * n)
    for j in range(1, 4):
        address = [0] * n
        address[n - q - 1] = j
        output[(j - 1, *address)] = 1
    for j in range(4):
        factors = [zero_effect if index != q else np.eye(4)[j] for index in reversed(range(n))]
        tensor = factors[0]
        for factor in factors[1:]:
            tensor = np.multiply.outer(tensor, factor)
        output[3 + j] = tensor
    # An ideal all-zero projector provides a separate readout-noise ablation.
    factors = [np.array([0.5, 0, 0, 0.5])] * n
    tensor = factors[0]
    for factor in factors[1:]:
        tensor = np.multiply.outer(tensor, factor)
    output[7] = tensor
    return output


def input_features(coefficients):
    """Evaluate observables on RY(x)|0> tensor |0>^(n-1), in the 1, cos, sin basis."""
    selected = coefficients
    for _ in range(coefficients.ndim - 2):
        selected = selected[:, 0] + selected[:, 3]
    return selected[:, [0, 3, 1]].T


def lowered_features(n, operations, q, noisy):
    return input_features(pauli_propagate(output_observables(n, q), operations, noisy))


def exact_density_features(rho, q):
    """Evaluate readouts directly using diagonal weights and local 2x2 blocks."""
    n = rho.shape[-1].bit_length() - 1
    low, high = local_indices(n, (q,))
    probability = np.stack((rho[:, low, low].real, rho[:, high, high].real), axis=-1)
    cross = rho[:, low, high]
    xyz = np.stack((2 * cross.real, -2 * cross.imag, probability[..., 0] - probability[..., 1]), axis=-1)
    weights = np.ones(len(low))
    for other in sorted(set(range(n)) - {q}):
        weights *= np.where((low >> other) & 1, FLIP_10, 1 - FLIP_01)
    return np.column_stack((xyz.sum(axis=1), probability.sum(axis=-1) @ weights,
                            (xyz * weights[:, None]).sum(axis=1), rho[:, 0, 0].real))


def logical_layers(n, model, seed, depth=None):
    rng = np.random.default_rng(seed)
    layers = []
    ring = [(q, q + 1) for q in range(0, n - 1, 2)]
    ring += [(q, q + 1) for q in range(1, n - 1, 2)] + [(0, n - 1)]
    for _ in range(DEPTHS[model] if depth is None else depth):
        layer = []
        if model.startswith("A"):
            layer.extend(("rz", (q,), angle) for q, angle in enumerate(rng.uniform(-1, 1, n)))
            layer.extend(("rxx", (q, q + 1), angle) for q, angle in enumerate(rng.uniform(-1, 1, n - 1)))
        else:
            for name in ("ry", "rz"):
                layer.extend((name, (q,), angle) for q, angle in enumerate(rng.uniform(-1, 1, n)))
            layer.extend(("cz", pair, 0.0) for pair in ring)
        layers.append(layer)
    return layers


def qiskit_circuit(n, operations, encoding=None):
    from qiskit import QuantumCircuit

    circuit = QuantumCircuit(n)
    if encoding is not None:
        circuit.ry(encoding, 0)
    for name, qubits, angle in operations:
        getattr(circuit, name)(angle, *qubits) if name.startswith("r") else getattr(circuit, name)(*qubits)
    return circuit


def compile_layers(n, layers, seed, topology):
    from qiskit import transpile
    from qiskit.providers.fake_provider import GenericBackendV2
    from qiskit.transpiler import CouplingMap

    backend = GenericBackendV2(n, basis_gates=["cx", "rz", "sx", "x"],
                               coupling_map=(CouplingMap.from_ring(n) if topology == "ring"
                                             else CouplingMap.from_line(n)),
                               noise_info=False, seed=seed)
    # Routable layers are sequenced in a single layout so SWAP permutations are preserved.
    logical = qiskit_circuit(n, sum(layers, []))
    isa = transpile(logical, backend=backend, initial_layout=list(range(n)),
                    optimization_level=0, seed_transpiler=seed)
    layout = isa.layout.final_index_layout()
    operations = []
    for item in isa.data:
        qubits = tuple(isa.find_bit(q).index for q in item.qubits)
        name = item.operation.name
        if not backend.target.instruction_supported(operation_name=name, qargs=qubits):
            raise RuntimeError(f"Transpiler emitted unsupported {name} {qubits}")
        angle = float(item.operation.params[0]) if item.operation.params else 0.0
        operations.append((name, qubits, angle))
    return logical, isa, operations, layout


def operation_levels(operations, n):
    last = [0] * n
    levels = []
    for _, qubits, _ in operations:
        level = 1 + max(last[q] for q in qubits)
        for q in qubits:
            last[q] = level
        levels.append(level)
    return levels


def trailing_operations(operations, n, depth):
    levels = operation_levels(operations, n)
    cutoff = max(levels, default=0) - depth
    return [operation for operation, level in zip(operations, levels) if level > cutoff]


def aer_density(n, operations, seed, noisy=False, rho=None):
    from qiskit.quantum_info import DensityMatrix
    from qiskit_aer import AerSimulator
    from qiskit_aer.noise import amplitude_damping_error, depolarizing_error, phase_damping_error

    circuit = qiskit_circuit(n, [])
    if rho is not None:
        circuit.set_density_matrix(DensityMatrix(rho))
    for op in operations:
        name, qubits, _ = op
        circuit.compose(qiskit_circuit(n, [op]), inplace=True)
        if noisy and name != "rz":
            gamma, phase_flip = relaxation(GATE_1Q if len(qubits) == 1 else GATE_2Q)
            for q in qubits:
                circuit.append(amplitude_damping_error(gamma).to_instruction(), [q])
                circuit.append(phase_damping_error(1 - (1 - 2 * phase_flip)**2).to_instruction(), [q])
            if len(qubits) == 2:
                circuit.append(depolarizing_error(P_DEP, 2).to_instruction(), list(qubits))
    circuit.save_density_matrix()
    result = AerSimulator(method="density_matrix", max_parallel_threads=1).run(
        circuit, shots=1, seed_simulator=seed
    ).result()
    return np.asarray(result.data(0)["density_matrix"])


def compile_verification(n, logical, isa, operations, layout, seed, out, export_stem=None):
    from qiskit import qasm3
    from qiskit.quantum_info import Statevector

    rho = initial_density(n, [0.71])[0]
    ideal = density_evolve(rho, operations)
    noisy = density_evolve(rho, operations, noisy=True)
    state = Statevector.from_instruction(qiskit_circuit(n, [], encoding=0.71).compose(logical))
    logical_indices = np.arange(2**n)
    indices = sum(((logical_indices >> i) & 1) << q for i, q in enumerate(layout))
    state_rho = np.outer(state.data, state.data.conj())
    value_error = abs(exact_density_features(noisy[None], layout[0])
                      - np.array([[1, np.cos(0.71), np.sin(0.71)]])
                      @ lowered_features(n, operations, layout[0], True)).max()
    errors = {
        "logical_statevector": np.max(abs(ideal[np.ix_(indices, indices)] - state_rho)),
        "aer_noiseless": np.max(abs(ideal - aer_density(n, operations, seed, rho=rho))),
        "aer_kraus": np.max(abs(noisy - aer_density(n, operations, seed, noisy=True, rho=rho))),
        "pauli_kraus": value_error,
    }
    if export_stem is not None:
        for name, circuit in (("logical", logical), ("isa", isa)):
            source = qasm3.dumps(circuit)
            # qiskit.qasm3.loads parses OpenQASM 3 into a fresh Qiskit circuit.
            from qiskit.quantum_info import Operator

            restored = qasm3.loads(source)
            original = Operator(circuit).data
            reconstructed = Operator(restored).data
            overlap = np.vdot(reconstructed, original)
            phase = overlap / abs(overlap)
            errors[f"qasm3_{name}"] = np.max(abs(original - phase * reconstructed))
            (out / f"{export_stem}_{name}.qasm").write_text(source)
    if max(errors.values()) > TOL:
        raise RuntimeError(f"Verification failed at n={n}, seed={seed}: {errors}")
    return errors


def floor_experiment(depths, gamma=0.16, probability=0.2, dephase=0.13):
    a, b = (1 - probability) * (1 - gamma), (1 - probability) * gamma
    fixed = b / (1 - a)
    floor = b**2 / (1 - a**2)
    # Averages of rho tensor rho evolve by a two-copy shared-randomness channel.
    kraus = tuple(d @ k for d in depolarizing_kraus(probability, 1)
                  for k in damping_kraus(gamma, dephase))
    rho = np.diag([0.83, 0.17])
    z0 = float(rho[0, 0] - rho[1, 1])
    state = rho.copy()
    moment_state = np.kron(rho, rho)
    rows = []
    for depth in range(max(depths) + 1):
        if depth in depths:
            rows.append(dict(depth=depth, z_exact=float(np.trace(state @ Z).real),
                             z_formula=fixed + a**depth * (z0 - fixed),
                             second_exact=float(np.trace(moment_state @ np.kron(Z, Z)).real),
                             second_formula=floor + a**(2 * depth) * (z0**2 - floor),
                             fixed_point=fixed, second_moment_limit=floor))
        state = apply_kraus(state, kraus, (0,))
        mixed_signs = (moment_state + apply_kraus(moment_state, (np.kron(X, X),), (0, 1))) / 2
        moment_state = apply_kraus(apply_kraus(mixed_signs, kraus, (0,)), kraus, (1,))
    return rows


def lie_z_features(n, operations):
    """Quadratic-Majorana simulation for logical Model A under Pauli-twirled noise."""
    # The algebra basis consists of local Z and endpoint X/Y strings with interior Z.
    algebra = {4**q * 3 for q in range(n)}
    for left in range(n):
        for right in range(left + 1, n):
            interior = sum(3 * 4**q for q in range(left + 1, right))
            algebra.update(interior + a * 4**left + b * 4**right
                           for a, b in product((1, 2), repeat=2))
    coefficients = {3: 1.0}
    for operation in reversed(operations):
        for qubits, adjoint in operation_ptms(operation, True, "twirl"):
            powers = [4**q for q in qubits]
            updated = {}
            for label, value in coefficients.items():
                column = sum(((label // p) % 4) * 4**i for i, p in enumerate(powers))
                rest = label - sum(((label // p) % 4) * p for p in powers)
                for row in np.flatnonzero(adjoint[:, column]):
                    new_label = rest + sum(((int(row) // 4**i) % 4) * p for i, p in enumerate(powers))
                    if new_label not in algebra:
                        raise RuntimeError("Twirled logical dynamics escaped the quadratic algebra.")
                    updated[new_label] = updated.get(new_label, 0.0) + value * adjoint[row, column]
            coefficients = updated
    features = np.zeros(3)
    for label, value in coefficients.items():
        if all((label // 4**q) % 4 in (0, 3) for q in range(1, n)):
            index = {0: 0, 3: 1, 1: 2}.get(label % 4)
            if index is not None:
                features[index] += value
    return features


def binary_mi(mu):
    p = np.clip((1 + mu) / 2, 0, 1)
    def entropy(prob):
        safe = np.clip(prob, 1e-300, 1)
        return -prob * np.log(safe) - (1 - prob) * np.log(np.clip(1 - prob, 1e-300, 1))
    return max(0.0, float(entropy(p.mean()) - entropy(p).mean()))


def rmse(first, second):
    return float(np.sqrt(np.mean((first - second)**2)))


def head_score(features, theta, readout):
    a, b = theta
    axis = np.array([-np.sin(b), np.sin(a) * np.cos(b), np.cos(a) * np.cos(b)])
    if readout == "projector":
        return np.clip((1 + READOUT_SHIFT) * features[:, 3]
                       + READOUT_SCALE * (features[:, 4:7] @ axis) - 1, -1, 1)
    return np.clip(READOUT_SHIFT + READOUT_SCALE * (features[:, :3] @ axis), -1, 1)


def sample_shots(mu, shots, shadow, rng):
    if shadow:
        # X/Y basis outcomes make zero contribution to the local Z estimator.
        z_shots = rng.binomial(shots, 1 / 3, size=mu.shape)
        return 3 * (2 * rng.binomial(z_shots, (1 + mu) / 2) - z_shots) / shots
    return (2 * rng.binomial(shots, (1 + mu) / 2) - shots) / shots


def train_head(train, labels, test, test_labels, shots, readout, seed, steps):
    theta = np.array([0.37, -0.53])
    directions = np.eye(len(theta)) * np.pi / 2
    rng = np.random.default_rng(seed)
    first = np.zeros_like(theta)
    second = np.zeros_like(theta)
    observations = []
    shadow = readout == "shadow"
    budget = len(train) * shots
    diff_weights = np.tile(1 / (4 * len(train)), (len(theta), 2 * len(train)))
    for step in range(1, steps + 1):
        means = np.array([[head_score(train, theta + shift, readout),
                           head_score(train, theta - shift, readout)] for shift in directions])
        jac = (means[:, 0] - means[:, 1]).T / 2
        exact = -(labels @ jac) / (2 * len(train))
        variances = (3 if shadow else 1) - means**2
        var = variances.sum(axis=(1, 2)) / (16 * len(train)**2 * shots)
        measured = sample_shots(means, shots, shadow, rng)
        grad = -(labels @ (measured[:, 0] - measured[:, 1]).T) / (4 * len(train))
        mu = head_score(train, theta, readout)
        denominator = np.maximum(1 - mu**2, 1e-14)
        fim = jac.T @ (jac / denominator[:, None]) / len(train) / (3 if shadow else 1)
        eigenvalues = np.linalg.eigvalsh(fim)
        rank = int(np.count_nonzero(eigenvalues > max(1e-13, 1e-10 * eigenvalues[-1])))
        oracle = sum(
            np.sum(variances[i].ravel() * diff_weights[i]**2
                   / optimal_allocation(variances[i].ravel() * diff_weights[i]**2, 2 * budget))
            for i in range(len(theta))
        )
        observations.append((np.linalg.norm(exact), np.sqrt(var.sum()), np.sqrt(oracle), rank))
        first = 0.9 * first + 0.1 * grad
        second = 0.999 * second + 0.001 * grad**2
        theta -= 0.07 * (first / (1 - 0.9**step)) / (np.sqrt(second / (1 - 0.999**step)) + 1e-8)
    stats = np.array(observations)
    prediction = np.where(head_score(test, theta, readout) >= 0, 1, -1)
    return dict(accuracy=float(np.mean(prediction == test_labels)), fim_rank=int(stats[0, 3]),
                max_fim_rank=int(stats[:, 3].max()),
                snr=float(np.mean(stats[:, 0] / np.maximum(stats[:, 1], 1e-15))),
                oracle_snr=float(np.mean(stats[:, 0] / np.maximum(stats[:, 2], 1e-15))),
                run_shots=2 * len(theta) * steps * budget)


def optimal_allocation(costs, budget):
    """Exact integer optimum of sum(costs / shots) with one shot per estimate."""
    import heapq

    costs = np.asarray(costs, dtype=float)
    if costs.ndim != 1 or len(costs) == 0 or not np.isfinite(costs).all() or np.any(costs < 0):
        raise ValueError("Costs must be a nonempty finite nonnegative vector.")
    if not isinstance(budget, (int, np.integer)) or budget < len(costs):
        raise ValueError("Budget must be integer and cover at least one shot per estimate.")
    # Find a continuous KKT lower bound on each component. Flooring this solution
    # is not sufficient for integer optimality, so certify and repair by exchanges.
    roots = np.sqrt(costs)
    if not roots.any():
        shots = np.ones(len(costs), dtype=int)
        shots[0] += budget - len(costs)
        return shots
    active = roots > 0
    while True:
        scale = (budget - np.count_nonzero(~active)) / roots[active].sum()
        next_active = roots * scale >= 1
        if np.array_equal(next_active, active):
            break
        active = next_active
    shots = np.maximum(1, np.floor(roots * scale).astype(int))
    heap = [(-cost / (count * (count + 1)), i) for i, (cost, count) in enumerate(zip(costs, shots))]
    heapq.heapify(heap)
    for _ in range(budget - int(shots.sum())):
        _, i = heapq.heappop(heap)
        shots[i] += 1
        heapq.heappush(heap, (-costs[i] / (shots[i] * (shots[i] + 1)), i))
    while True:
        gains = costs / (shots * (shots + 1))
        losses = np.divide(costs, shots * (shots - 1), out=np.full(len(shots), np.inf), where=shots > 1)
        add, remove = int(np.argmax(gains)), int(np.argmin(losses))
        if gains[add] <= losses[remove]:
            return shots
        shots[add] += 1
        shots[remove] -= 1


def pareto_mask(objectives):
    """Return the nondominated rows when all objective columns are minimized."""
    objectives = np.asarray(objectives)
    return np.array([not np.any(np.all(objectives <= row, axis=1)
                                & np.any(objectives < row, axis=1)) for row in objectives])


def logistic_accuracy(x, y, x_test, y_test, seed, random_features):
    rng = np.random.default_rng(seed)
    if random_features:
        frequencies = rng.integers(-4, 5, 24)
        phases = rng.uniform(-np.pi, np.pi, len(frequencies))
        transform = lambda values: np.sqrt(2 / len(frequencies)) * np.cos(
            values[:, None] * frequencies + phases)
    else:
        transform = lambda values: np.column_stack((np.cos(values), np.sin(values)))
    train = np.column_stack((np.ones(len(x)), transform(x)))
    test = np.column_stack((np.ones(len(x_test)), transform(x_test)))
    weights = np.zeros(train.shape[1])
    regularization = np.r_[0.0, np.full(train.shape[1] - 1, 0.05)]
    for _ in range(60):
        p_wrong = 1 / (1 + np.exp(np.clip(y * (train @ weights), -50, 50)))
        weights += 0.4 * (train.T @ (y * p_wrong) / len(x) - regularization * weights)
    return float(np.mean(np.where(test @ weights >= 0, 1, -1) == y_test))


def benchmark_noise(n, model, seed, layers, operations, q, x_test, isa, topology):
    design = np.column_stack((np.ones_like(x_test), np.cos(x_test), np.sin(x_test)))
    one = output_observables(n, q)[:3]
    clean = design @ lowered_features(n, operations, q, False)
    features = lowered_features(n, operations, q, True)
    noisy = design @ features
    # Z0 distinguishes a bias contribution from an input-dependent signal.
    ideal = binary_mi(clean[:, 2])
    gate_only = binary_mi(noisy[:, 2])
    readout_only = binary_mi(READOUT_SHIFT + READOUT_SCALE * clean[:, 2])
    combined = binary_mi(READOUT_SHIFT + READOUT_SCALE * noisy[:, 2])
    projector_ideal = binary_mi(2 * clean[:, 7] - 1)
    projector_combined = binary_mi((1 + READOUT_SHIFT) * noisy[:, 3]
                                   + READOUT_SCALE * noisy[:, 6] - 1)
    suffix = trailing_operations(operations, n, 4)
    trailing = design @ input_features(pauli_propagate(one[2:3], suffix, True))
    proxy = design @ input_features(pauli_propagate(one[2:3], suffix, True, proxy="affine"))
    row = dict(seed=seed, n=n, model=model, topology=topology, layers=len(layers),
               logical_depth=max(operation_levels(sum(layers, []), n)),
               logical_gates=sum(map(len, layers)), isa_depth=isa.depth() if isa is not None else None,
               isa_gates=isa.size() if isa is not None else None,
               cx=isa.count_ops().get("cx", 0) if isa is not None else None,
               mi_ideal=ideal, mi_gate_only=gate_only, mi_readout_only=readout_only, mi_combined=combined,
               mi_loss=ideal - combined, relative_mi_loss=(ideal - combined) / ideal if ideal else None,
               mi_projector_ideal=projector_ideal, mi_projector_combined=projector_combined,
               suffix_native4_rmse=rmse(noisy[:, 2], trailing[:, 0]),
               suffix_native4_affine_rmse=rmse(noisy[:, 2], proxy[:, 0]))
    return row, features


def long_suffix(n, model, seed, x_test):
    layers = logical_layers(n, model, seed, depth=8)
    _, _, operations, layout = compile_layers(n, layers, seed, "ring")
    # Ring layout is fixed and these layers introduce no routing permutations.
    if layout != list(range(n)):
        raise RuntimeError("Expected identity ring layout for the logical suffix comparison.")
    _, _, suffix, _ = compile_layers(n, layers[-4:], seed, "ring")
    observable = output_observables(n, layout[0])[2:3]
    design = np.column_stack((np.ones_like(x_test), np.cos(x_test), np.sin(x_test)))
    full = design @ input_features(pauli_propagate(observable, operations, True))
    truncated = design @ input_features(pauli_propagate(observable, suffix, True))
    affine = design @ input_features(pauli_propagate(observable, suffix, True, proxy="affine"))
    row = dict(seed=seed, n=n, model=model, logical_layers=8, retained_layers=4,
               exact_noise_rmse=rmse(full, truncated), hybrid_affine_rmse=rmse(full, affine))
    if seed == 42:
        angles = [0.0, np.pi / 2, np.pi]
        kraus = density_evolve(initial_density(n, angles), operations, True)
        fit = np.linalg.solve(FEATURES, exact_density_features(kraus, layout[0])[:, 2])
        row["density_rmse"] = rmse(full[:, 0], design @ fit)
        if row["density_rmse"] > TOL:
            raise RuntimeError(f"Long suffix reference failed: {row}")
    else:
        row["density_rmse"] = None
    return row


def save_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(baseline, sweeps, suffix, lie, floor, verification, seeds, sizes, steps, compiled):
    groups = {}
    for row in sweeps:
        key = (row["n"], row["model"], row["readout"], row["budget"], row["m"])
        groups.setdefault(key, []).append(row)
    aggregates = [
        dict(n=k[0], model=k[1], readout=k[2], budget=k[3], m=k[4],
             shots_per_example=rows[0]["shots_per_example"], depth=rows[0]["depth"],
             cx=rows[0]["cx"], accuracy=float(np.mean([row["accuracy"] for row in rows])),
             snr=float(np.mean([row["snr"] for row in rows])),
             oracle_snr=float(np.mean([row["oracle_snr"] for row in rows])),
             rank=float(np.mean([row["fim_rank"] for row in rows])),
             logistic=float(np.mean([row["logistic"] for row in rows])),
             rff=float(np.mean([row["rff"] for row in rows])))
        for k, rows in groups.items()
    ]
    # Compare architectures for each system size and readout separately.
    for n, readout in product(sizes, OBSERVABLES):
        rows = [row for row in aggregates if row["n"] == n and row["readout"] == readout]
        objectives = [[r["depth"], r["cx"], r["budget"], -r["accuracy"], -r["snr"]] for r in rows]
        for row, survives in zip(rows, pareto_mask(objectives)):
            row["pareto"] = bool(survives)

    primary = [row for row in baseline if row["topology"] in ("ring", "logical")]
    overhead = {}
    for n, model in product(sizes, MODELS):
        sample = [row for row in primary if row["n"] == n and row["model"] == model]
        overhead[f"{n}_{model}"] = {key: sample[0][key] for key in
                                    ("logical_depth", "logical_gates", "isa_depth", "isa_gates", "cx")}
    crossover = {}
    for n in sizes:
        groups_n = {model: [row for row in primary if row["n"] == n and row["model"] == model]
                    for model in MODELS}
        relative = {model: float(np.mean([r["relative_mi_loss"] for r in rows]))
                    for model, rows in groups_n.items()}
        crossover[n] = dict(mean_relative_loss=relative, mean_absolute_loss={
            model: float(np.mean([r["mi_loss"] for r in rows])) for model, rows in groups_n.items()},
            more_than_40pct=bool(relative["B3"] > 0 and relative["A3"] > 1.4 * relative["B3"]),
            a2_higher_mi=bool(np.mean([r["mi_combined"] for r in groups_n["A2"]])
                              > np.mean([r["mi_combined"] for r in groups_n["A3"]])),
            gate_only_loss={model: float(np.mean([r["mi_ideal"] - r["mi_gate_only"] for r in rows]))
                            for model, rows in groups_n.items()},
            readout_only_loss={model: float(np.mean([r["mi_ideal"] - r["mi_readout_only"] for r in rows]))
                               for model, rows in groups_n.items()})
    compare_rank = {}
    for readout in OBSERVABLES:
        gaps = []
        for n, model, budget in {(r["n"], r["model"], r["budget"]) for r in aggregates}:
            rows = {r["m"]: r for r in aggregates if (r["n"], r["model"], r["budget"], r["readout"])
                    == (n, model, budget, readout)}
            gaps.append(rows[2]["accuracy"] - rows[1]["accuracy"])
        compare_rank[readout] = dict(mean_gap=float(np.mean(gaps)), min_gap=float(min(gaps)),
                                     max_gap=float(max(gaps)), all_at_least_10pp=bool(min(gaps) >= 0.10))
    knees = {}
    for readout in OBSERVABLES:
        knees[readout] = {}
        for budget in sorted({r["budget"] for r in aggregates}):
            rows = [r for r in aggregates if r["readout"] == readout and r["budget"] == budget]
            scores = {m: (np.mean([r["accuracy"] for r in rows if r["m"] == m]),
                          np.mean([r["snr"] for r in rows if r["m"] == m]))
                      for m in sorted({r["m"] for r in rows})}
            knees[readout][budget] = max(scores, key=lambda m: (*scores[m], -m))
    suffix_stats = {}
    for n in sorted({r["n"] for r in suffix}):
        rows = [r for r in suffix if r["n"] == n]
        suffix_stats[n] = {}
        for key in ("exact_noise_rmse", "hybrid_affine_rmse"):
            values = [r[key] for r in rows]
            suffix_stats[n][key] = dict(mean=float(np.mean(values)), max=max(values),
                                        passing=sum(v <= 0.03 for v in values), count=len(values))
    return dict(seeds=list(seeds), sizes=list(sizes), steps=steps, compiled=compiled, overhead=overhead,
                sweep_rows=len(sweeps), pareto_rows=int(sum(r["pareto"] for r in aggregates)),
                verification=verification, floor={
                    "fixed_point": floor[-1]["fixed_point"],
                    "second_moment_limit": floor[-1]["second_moment_limit"],
                    "maximum_error": max(max(abs(r["z_formula"] - r["z_exact"]),
                                             abs(r["second_formula"] - r["second_exact"])) for r in floor)},
                mi_crossover=crossover, trailing_four_logical_layers=suffix_stats,
                rank_accuracy=compare_rank, best_m_by_accuracy_then_snr=knees,
                mean_accuracy={key: float(np.mean([r[key] for r in aggregates]))
                               for key in ("accuracy", "logistic", "rff")},
                max_rank_at_m1=max(r["max_fim_rank"] for r in sweeps if r["m"] == 1),
                full_rank_at_m2=sum(r["fim_rank"] == 2 for r in sweeps if r["m"] == 2),
                m2_count=sum(r["m"] == 2 for r in sweeps),
                max_oracle_snr_gain=max(r["oracle_snr"] - r["snr"] for r in sweeps),
                lie_simulator_max_twirled_exact_error=max(r["twirled_exact_error"] for r in lie),
                lie_simulator_mean_calibrated_isa_rmse=float(np.mean([r["calibrated_isa_rmse"] for r in lie]))), aggregates


def plot_results(output):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 120, "savefig.dpi": 300})
    colors = {"A3": "#295c93", "A2": "#5e4d89", "B3": "#c86431"}
    def read(name):
        with (output / name).open(newline="") as handle:
            return list(csv.DictReader(handle))

    floor = read("moments.csv")
    depth = [int(r["depth"]) for r in floor]
    fig, ax = plt.subplots(figsize=(5.0, 3.2), layout="constrained")
    ax.plot(depth, [float(r["z_formula"]) for r in floor], color=colors["A3"],
            label="Repeated channel, mean")
    ax.plot(depth, [float(r["second_formula"]) for r in floor], color=colors["B3"],
            label="Random signs, second moment")
    ax.scatter(depth[::3], [float(r["second_exact"]) for r in floor[::3]], edgecolors=colors["B3"],
               facecolors="white", zorder=3, label="Two-copy Kraus check")
    ax.axhline(float(floor[0]["second_moment_limit"]), color="0.5", linestyle=":", label="Moment limit")
    ax.set(xlabel="Channel applications", ylabel="Moment of the Z expectation")
    ax.legend(frameon=False)
    fig.savefig(output / "nonunital_moments.png")
    plt.close(fig)

    baseline = read("noise_compilation.csv")
    sizes = sorted({int(r["n"]) for r in baseline})
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.4), layout="constrained")
    for k, model in enumerate(MODELS):
        rows = [r for r in baseline if r["model"] == model and r["topology"] in ("ring", "logical")]
        x = np.arange(len(sizes)) + (k - 1) * 0.23
        count = [next(r for r in rows if int(r["n"]) == n) for n in sizes]
        if count[0]["isa_depth"]:
            axes[0].bar(x, [int(r["isa_depth"]) for r in count], width=0.22, color=colors[model], label=model)
            axes[0].scatter(x, [int(r["logical_depth"]) for r in count], color="black", s=12, zorder=3)
            axes[0].set_ylabel("ISA depth (bars) and logical depth (dots)")
        else:
            axes[0].bar(x, [int(r["logical_depth"]) for r in count], width=0.22, color=colors[model], label=model)
            axes[0].set_ylabel("Logical circuit depth")
        samples = [[float(r["mi_loss"]) for r in rows if int(r["n"]) == n] for n in sizes]
        axes[1].errorbar(x, np.mean(samples, axis=1), yerr=np.std(samples, axis=1),
                         fmt="o", color=colors[model], capsize=3)
    for ax in axes:
        ax.set(xlabel="Number of qubits", xticks=np.arange(len(sizes)), xticklabels=sizes)
    axes[0].legend(frameon=False)
    axes[1].axhline(0, color="0.55", lw=0.7)
    axes[1].set_ylabel("Single-shot MI loss (nats)")
    fig.savefig(output / "compilation_and_information.png")
    plt.close(fig)

    aggregate = read("pareto.csv")
    n = max(int(r["n"]) for r in aggregate)
    budget = max(int(r["budget"]) for r in aggregate)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.25), sharey=True, layout="constrained")
    for ax, readout in zip(axes, OBSERVABLES):
        for model in MODELS:
            rows = [r for r in aggregate if r["readout"] == readout and r["model"] == model
                    and (int(r["n"]), int(r["budget"])) == (n, budget)]
            ax.plot([int(r["m"]) for r in rows], [float(r["accuracy"]) for r in rows],
                    marker="o", markersize=4, color=colors[model], label=model)
            elite = [r for r in rows if r["pareto"] == "True"]
            ax.scatter([int(r["m"]) for r in elite], [float(r["accuracy"]) for r in elite],
                       s=72, color=colors[model], facecolors="none", zorder=3)
        ax.set(xscale="log", xlabel="Training examples", title={"Z0": "Local Z", "projector": "Projector",
                                                               "shadow": "Local shadow"}[readout])
        ticks = sorted({int(r["m"]) for r in aggregate})
        ax.set_xticks(ticks, ticks)
    axes[0].set_ylabel("Held-out balanced accuracy")
    axes[-1].legend(frameon=False)
    fig.suptitle(f"{n} qubits, {budget:,} shots per shifted evaluation")
    fig.savefig(output / "shot_allocation_pareto.png")
    plt.close(fig)


def run_experiment(output, seed, quick, plots):
    from importlib.util import find_spec

    output.mkdir(parents=True, exist_ok=True)
    compiled = find_spec("qiskit") is not None and find_spec("qiskit_aer") is not None
    if not compiled and not quick:
        raise RuntimeError("Full mode requires Qiskit and Aer. Use .venv/bin/python, or --quick for NumPy.")
    sizes = (4,) if quick else (4, 6, 8)
    seeds = range(seed, seed + (1 if quick else 10))
    budgets = (256,) if quick else (256, 1024, 4096)
    samples = (1, 2, 4) if quick else (1, 2, 4, 8, 16, 32)
    steps = 4 if quick else 20
    x_test = np.linspace(-np.pi, np.pi, 64, endpoint=False) + np.pi / 64
    y_test = np.where(np.cos(x_test) >= 0, 1, -1)
    test_design = np.column_stack((np.ones_like(x_test), np.cos(x_test), np.sin(x_test)))

    baseline, suffix, sweeps, lie = [], [], [], []
    verification = {}
    for n, run_seed in product(sizes, seeds):
        rng = np.random.default_rng(run_seed)
        x = rng.uniform(-np.pi, np.pi, max(samples))
        y = np.where(np.cos(x) >= 0, 1, -1)
        design = np.column_stack((np.ones_like(x), np.cos(x), np.sin(x)))
        classical = {
            m: (logistic_accuracy(x[:m], y[:m], x_test, y_test, run_seed, False),
                logistic_accuracy(x[:m], y[:m], x_test, y_test, run_seed, True))
            for m in samples
        }
        for model in MODELS:
            layers = logical_layers(n, model, run_seed)
            if compiled:
                logical, isa, operations, layout = compile_layers(n, layers, run_seed, "ring")
                if run_seed == seed and not quick:
                    verification[f"{n}_{model}_ring"] = compile_verification(
                        n, logical, isa, operations, layout, run_seed, output,
                        export_stem=f"{n}_{model}_ring" if n == 4 else None)
                    if model == "B3":  # Only B has a wraparound edge to route.
                        logical_line, isa_line, operations_line, layout_line = compile_layers(n, layers, run_seed, "line")
                        verification[f"{n}_{model}_line"] = compile_verification(
                            n, logical_line, isa_line, operations_line, layout_line, run_seed, output,
                            export_stem=f"{n}_{model}_line" if n == 4 else None)
                        baseline.append(benchmark_noise(n, model, run_seed, layers, operations_line,
                                                        layout_line[0], x_test, isa_line, "line")[0])
            else:
                operations, layout, isa = sum(layers, []), list(range(n)), None
            row, features = benchmark_noise(n, model, run_seed, layers, operations, layout[0],
                                            x_test, isa, "ring" if compiled else "logical")
            baseline.append(row)
            if model.startswith("A"):
                z = output_observables(n, 0)[2:3]
                lie_features = lie_z_features(n, sum(layers, []))
                pauli = input_features(pauli_propagate(z, sum(layers, []), True, proxy="twirl"))[:, 0]
                error = float(np.max(abs(lie_features - pauli)))
                if error > TOL:
                    raise RuntimeError(f"Lie simulation twirled reference failed: {error}")
                lie.append(dict(seed=run_seed, n=n, model=model, twirled_exact_error=error,
                                calibrated_isa_rmse=rmse(test_design @ lie_features, test_design @ features[:, 2])))
            if compiled and not quick and n >= 6 and model != "A2":
                suffix.append(long_suffix(n, model, run_seed, x_test))

            training_data, test_data = design @ features, test_design @ features
            for readout, budget, m in product(OBSERVABLES, budgets, samples):
                shots = budget // m
                stats = train_head(training_data[:m], y[:m], test_data, y_test, shots, readout,
                                   run_seed, steps)
                sweeps.append(dict(seed=run_seed, n=n, model=model, readout=readout, budget=budget,
                                   m=m, shots_per_example=shots,
                                   depth=row["isa_depth"] if compiled else row["logical_depth"],
                                   cx=row["cx"] if compiled else 0, **stats,
                                   logistic=classical[m][0], rff=classical[m][1]))
        print(f"Completed n={n}, seed={run_seed}", flush=True)

    floor = floor_experiment(list(range(25)))
    summary, aggregate = summarize(baseline, sweeps, suffix, lie, floor,
                                   verification, seeds, sizes, steps, compiled)
    for name, rows in (("moments", floor), ("noise_compilation", baseline), ("training", sweeps),
                       ("pareto", aggregate), ("trailing", suffix), ("lie_sim", lie)):
        save_csv(output / f"{name}.csv", rows)
    (output / "summary_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    if plots:
        if find_spec("matplotlib"):
            plot_results(output)
        else:
            subprocess.run(["/usr/local/bin/python3", str(Path(__file__).resolve()),
                            "--plot-only", "--output", str(output)], check=True)
    print(f"Wrote {len(sweeps)} training rows and {summary['pareto_rows']} Pareto points to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run one seed at four qubits.")
    parser.add_argument("--seed", type=int, default=42, help="First experiment seed.")
    parser.add_argument("--output", type=Path, help="Directory for results. Quick mode defaults to a temporary directory.")
    parser.add_argument("--no-plots", action="store_true", help="Write numerical artifacts only.")
    parser.add_argument("--plot-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.seed < 0 or args.seed >= 2**32 - 9:
        parser.error("--seed must be in [0, 2^32 - 10].")
    output = args.output or Path(__file__).resolve().parent / "results"
    if args.quick and args.output is None:
        # Keep the compact output flat and out of the full-run results.
        import tempfile

        output = Path(tempfile.mkdtemp(prefix="nonunital-quick-"))
    if args.plot_only:
        plot_results(output)
    else:
        run_experiment(output, args.seed, args.quick, not args.no_plots)


if __name__ == "__main__":
    main()
