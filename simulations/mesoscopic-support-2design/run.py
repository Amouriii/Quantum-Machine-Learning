"""Proposal 2: finite-size moment, light-cone, and surrogate experiments."""

import argparse
import csv
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import sys

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl-cache")

import numpy as np


PAULIS = np.array([np.eye(2), [[0, 1], [1, 0]], [[0, -1j], [1j, 0]],
                   [[1, 0], [0, -1]]], dtype=complex)
PAIR_PAULIS = np.array([np.kron(a, b) for a in PAULIS for b in PAULIS])
CX = np.eye(4)[[0, 1, 3, 2]]
PATH_BUDGET = 2_000_000
MSE_LIMIT = 0.05
GEOMETRIES = ("line_contiguous", "line_strided", "grid_scattered")
ROOT = Path(__file__).resolve().parent


def rng_for(seed, *coordinates):
    return np.random.default_rng(np.random.SeedSequence([seed, *coordinates]))


def haar_unitary(d, rng):
    matrix = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
    q, r = np.linalg.qr(matrix)
    phases = np.diag(r)
    q = q * (phases / np.abs(phases))
    return q * np.exp(-1j * np.angle(np.linalg.det(q)) / d)


def rotation(pauli, angle):
    return np.cos(angle / 2) * np.eye(2) - 1j * np.sin(angle / 2) * PAULIS[pauli]


def euler_slots(count):
    return ((0, 0), (1, 1), (0, 1), (1, 0))[:count]


def shallow_unitary(count, rng):
    before, after = np.eye(4, dtype=complex), np.eye(4, dtype=complex)
    for side, qubit in euler_slots(count):
        a, b, c = rng.uniform(-np.pi, np.pi, size=3)
        gate = rotation(3, a) @ rotation(2, b) @ rotation(3, c)
        local = np.kron(gate, np.eye(2)) if qubit == 0 else np.kron(np.eye(2), gate)
        if side == 0:
            before = local @ before
        else:
            after = local @ after
    return np.exp(1j * np.pi / 4) * (after @ CX @ before)


def matchings(n, depth, geometry):
    if geometry != "grid_scattered":
        return [tuple((q, q + 1) for q in range(layer % 2, n - 1, 2))
                for layer in range(depth)]
    cols = 2 if n == 4 else 4
    rows = n // cols
    schedule = []
    for layer in range(depth):
        axis, parity = ((0, 0), (1, 0), (0, 1), (1, 1))[layer % 4]
        pairs = []
        for row in range(rows):
            for col in range(cols):
                if axis == 0 and col % 2 == parity and col + 1 < cols:
                    pairs.append((row * cols + col, row * cols + col + 1))
                if axis == 1 and row % 2 == parity and row + 1 < rows:
                    pairs.append((row * cols + col, (row + 1) * cols + col))
        schedule.append(tuple(pairs))
    return schedule


def supports(n, geometry, sizes):
    if geometry == "grid_scattered":
        cols = 2 if n == 4 else 4
        distance = lambda a, b: abs(a // cols - b // cols) + abs(a % cols - b % cols)
        order = [0]
        while len(order) < n:
            order.append(max((q for q in range(n) if q not in order),
                             key=lambda q: (min(distance(q, r) for r in order), -q)))
    else:
        order = list(range(n))
    return [tuple(np.linspace(0, n - 1, k, dtype=int)) if geometry == "line_strided" and k > 1
            else tuple(sorted(order[:k])) for k in sizes]


def make_layers(schedule, rng, imperfect_layer=-1, count=0, shallow_probability=0):
    return [tuple((pair, shallow_unitary(count, rng)
                   if layer == imperfect_layer and rng.random() < shallow_probability
                   else haar_unitary(4, rng)) for pair in matching)
            for layer, matching in enumerate(schedule)]


def cone(layers, support):
    active = set(support)
    retained = []
    for layer in reversed(layers):
        gates = []
        for pair, gate in layer:
            if active.intersection(pair):
                active.update(pair)
                gates.append((pair, gate))
        retained.append(tuple(gates))
    sites = tuple(sorted(active))
    index = {q: j for j, q in enumerate(sites)}
    reduced = [tuple((tuple(index[q] for q in pair), gate) for pair, gate in gates)
               for gates in reversed(retained)]
    return sites, reduced


def product_states(inputs):
    states = np.ones((len(inputs), 1), dtype=complex)
    for angles in inputs.T:
        local = np.stack((np.cos(angles / 2), np.sin(angles / 2)), axis=1)
        states = (states[:, :, None] * local[:, None, :]).reshape(len(inputs), -1)
    return states


def apply_gate(states, gate, sites):
    n = states.shape[1].bit_length() - 1
    # Axes after the batch axis follow site order from the most significant bit.
    axes = tuple(q + 1 for q in sites)
    final = tuple(range(n + 1 - len(sites), n + 1))
    tensor = states.reshape((len(states),) + (2,) * n)
    moved = np.moveaxis(tensor, axes, final)
    flat = moved.reshape(len(states), -1, len(gate))
    rotated = np.einsum("bsi,oi->bso", flat, gate).reshape(moved.shape)
    return np.moveaxis(rotated, final, axes).reshape(states.shape)


def evolve(inputs, layers, probe=None):
    states = product_states(inputs)
    for layer, gates in enumerate(layers):
        for pair, gate in gates:
            states = apply_gate(states, gate, pair)
        if probe is not None and layer == probe[0]:
            states = apply_gate(states, rotation(1, probe[2]), (probe[1],))
    return states


@lru_cache(maxsize=160)
def signs(n, support):
    basis = np.arange(1 << n)
    value = np.ones(1 << n, dtype=np.int8)
    for q in support:
        value *= 1 - 2 * ((basis >> (n - 1 - q)) & 1)
    return value


def readouts(states, support_list):
    n = states.shape[1].bit_length() - 1
    probabilities = np.abs(states)**2
    return np.column_stack([probabilities @ signs(n, support) for support in support_list])


def probe_values(inputs, layers, support_list, probe_site=0):
    """Exact derivative via a tangent ket, X/2 inserted just after the middle layer."""
    midpoint = len(layers) // 2 - 1
    states = evolve(inputs, layers[:midpoint + 1])
    tangent = -0.5j * apply_gate(states, PAULIS[1], (probe_site,))
    packed = np.concatenate([states, tangent])
    for gates in layers[midpoint + 1:]:
        for pair, gate in gates:
            packed = apply_gate(packed, gate, pair)
    states, tangent = np.split(packed, 2)
    weights = 2 * (states.conj() * tangent).real
    n = inputs.shape[1]
    gradients = np.column_stack([weights @ signs(n, support) for support in support_list])
    return readouts(states, support_list), gradients


def entropy(probabilities):
    from scipy.special import xlogy

    p = np.clip(probabilities, 0, 1)
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


def binary_information(probabilities):
    return entropy(probabilities.mean(axis=-1)) - entropy(probabilities).mean(axis=-1)


@lru_cache(maxsize=128)
def mask_groups(n, pair):
    a, b = (1 << q for q in pair)
    base = np.arange(1 << n)
    base = base[(base & (a | b)) == 0]
    return base | a, base | b, base | (a | b)


def exact_product_moment(n, schedule, support, probe_site=None):
    """Exact Haar-block moment with a full first matching and a randomized probe label."""
    if len({q for pair in schedule[0] for q in pair}) != n:
        raise ValueError("exact support reduction requires a first layer covering all sites")
    weights = np.zeros(1 << n)
    weights[sum(1 << q for q in support)] = 1
    midpoint = len(schedule) // 2 - 1
    for layer in reversed(range(len(schedule))):
        if layer == midpoint and probe_site is not None:
            weights[(np.arange(1 << n) & (1 << probe_site)) == 0] = 0
            if any(probe_site in pair for gates in schedule[layer + 1:] for pair in gates):
                weights *= 2 / 3
        for pair in schedule[layer]:
            left, right, both = mask_groups(n, pair)
            mass = (weights[left] + weights[right] + weights[both]) / 5
            weights[left], weights[right], weights[both] = mass, mass, 3 * mass
    contractions = np.array([3.0**(-mask.bit_count()) for mask in range(1 << n)])
    return float(weights @ contractions)


def pauli_transfer(gate):
    adjoint = gate.conj().T @ PAIR_PAULIS @ gate
    transfer = ((PAIR_PAULIS.reshape(16, 16).conj() @ adjoint.reshape(16, 16).T) / 4).real
    transfer[0, 1:] = 0
    transfer[1:, 0] = 0
    return transfer


def truncated_pauli(inputs, layers, support, cutoff, budget=PATH_BUDGET, transfers=None):
    """Sparse backward propagation, truncating after each two-qubit gate."""
    if cutoff < len(support):
        raise ValueError("cutoff must include the starting observable")
    keys = np.array([sum(3 << (2 * q) for q in support)], dtype=np.int64)
    coeffs = np.ones(1)
    work = 0
    high_water = 1
    labels = np.arange(1, 16, dtype=np.int64)
    spins = np.stack((np.ones_like(inputs), np.sin(inputs), np.zeros_like(inputs),
                      np.cos(inputs)), axis=-1)
    if transfers is None:
        transfers = [(pair, pauli_transfer(gate)) for gates in reversed(layers)
                     for pair, gate in reversed(gates)]
    for (a, b), transfer in transfers:
        shift_a, shift_b = 2 * a, 2 * b
        mask = (3 << shift_a) | (3 << shift_b)
        active = (keys & mask) != 0
        old = keys[active]
        if len(old) == 0:
            continue
        work += 15 * len(old)
        if work > budget:
            return None, work, high_water
        source = (((old >> shift_a) & 3) * 4 + ((old >> shift_b) & 3))
        base = old & ~mask
        # Count non-identity base-4 digits using a population-count reduction.
        occupancy = (base | (base >> 1)) & 0x55555555
        occupancy -= (occupancy >> 1) & 0x55555555
        occupancy = (occupancy & 0x33333333) + ((occupancy >> 2) & 0x33333333)
        occupancy = (occupancy + (occupancy >> 4)) & 0x0F0F0F0F
        weight = ((occupancy * 0x01010101) >> 24) & 0xFF
        keep = (weight[:, None] + (labels // 4 != 0).astype(int) + (labels % 4 != 0)) <= cutoff
        target = (labels // 4 << shift_a) | ((labels % 4) << shift_b)
        merged_keys = np.concatenate((keys[~active], (base[:, None] | target)[keep]))
        candidate = coeffs[active, None] * transfer[labels[None, :], source[:, None]]
        merged_coeffs = np.concatenate((coeffs[~active], candidate[keep]))
        keys, inverse = np.unique(merged_keys, return_inverse=True)
        coeffs = np.bincount(inverse, weights=merged_coeffs)
        high_water = max(high_water, len(keys))
    terminal = np.stack([(keys >> (2 * q)) & 3 for q in range(inputs.shape[1])], axis=1)
    keep = ~np.any(terminal == 2, axis=1)
    terminal, coeffs = terminal[keep], coeffs[keep]
    values = np.ones((len(inputs), len(terminal)))
    for q in range(inputs.shape[1]):
        values *= spins[:, q, terminal[:, q]]
    return values @ coeffs, work, high_water


def frame_potential(unitaries):
    rows = np.asarray(unitaries).reshape(len(unitaries), -1)
    if len(rows) < 2:
        raise ValueError("frame potential requires two independent draws")
    overlap = np.abs(rows @ rows.conj().T)**4
    np.fill_diagonal(overlap, 0)
    return float(overlap.sum() / (len(rows) * (len(rows) - 1)))


def swap(d):
    return np.eye(d*d).reshape(d, d, d*d).transpose(1, 0, 2).reshape(d*d, d*d)


def haar_choi(d):
    identity = np.eye(d*d)
    sectors = [(identity + sign * swap(d)) / 2 for sign in (1, -1)]
    return sum(np.kron(p.T, p) / np.trace(p) for p in sectors)


def haar_moment_action(matrix, d):
    """Two-projector Weingarten action without materializing the superoperator."""
    permutation = np.arange(d*d).reshape(d, d).T.ravel()
    ts = np.trace(matrix)
    ss = matrix[permutation, np.arange(d*d)].sum()
    alpha, beta = (ts - ss/d) / (d*d - 1), (ss - ts/d) / (d*d - 1)
    output = np.zeros(matrix.shape, dtype=np.result_type(matrix, float))
    diag = np.arange(d*d)
    output[diag, diag] = alpha
    output[permutation, diag] += beta
    return output


def choi_for_unitary(gate):
    vector = np.kron(gate, gate).T.ravel()
    return np.outer(vector, vector.conj())


def angle_twirl_on_choi(choi, site, pauli, side):
    """Exact uniform-angle average, using integer eigenvalue differences."""
    _, basis = np.linalg.eigh(PAULIS[pauli])
    single = np.kron(basis, np.eye(2)) if site == 0 else np.kron(np.eye(2), basis)
    charges = np.repeat([-1, 1], 2) if site == 0 else np.tile([-1, 1], 2)
    basis_two = np.kron(single, single)
    charges_two = (charges[:, None] + charges[None, :]).ravel()
    if side == 0:
        change = np.kron(basis_two.T, np.eye(16))
        charges_full = np.repeat(charges_two, 16)
    else:
        change = np.kron(np.eye(16), basis_two)
        charges_full = np.tile(charges_two, 16)
    rotated = change.conj().T @ choi @ change
    rotated *= charges_full[:, None] == charges_full[None, :]
    return change @ rotated @ change.conj().T


def shallow_choi(count):
    choi = choi_for_unitary(CX)
    for site_side in (0, 1):
        sites = [site for side, site in euler_slots(count) if side == site_side]
        if site_side == 0:
            sites.reverse()
        for site in sites:
            for pauli in (3, 2, 3):
                choi = angle_twirl_on_choi(choi, site, pauli, site_side)
    return choi


def relative_errors(candidate, reference):
    eig, vec = np.linalg.eigh(reference)
    support = eig > 1e-12
    whiten = vec[:, support] / np.sqrt(eig[support])
    difference = candidate - reference
    relative = np.linalg.eigvalsh(whiten.conj().T @ difference @ whiten)
    residual = np.linalg.norm(difference - vec[:, support] @ (vec[:, support].conj().T @ difference))
    if residual > 1e-10:
        raise ValueError("candidate escapes the reference moment support")
    return float(np.abs(relative).max()), float(max(0, 1+relative[0])), float(1+relative[-1])


def adjoint_gram(choi):
    d = math.isqrt(math.isqrt(len(choi)))
    # (a,b,i,j;c,d,k,l) in the Choi matrix becomes (a,c,i,k;d,b,l,j).
    return choi.reshape((d,)*8).transpose(0, 4, 2, 6, 5, 1, 7, 3).reshape(choi.shape)


def channel_metrics(candidate, reference):
    difference = candidate - reference
    eigenvalues, basis = np.linalg.eigh(difference)
    absolute = (basis * np.abs(eigenvalues)) @ basis.conj().T
    d_in = math.isqrt(len(reference))
    partial = np.trace(absolute.reshape(d_in, d_in, d_in, d_in), axis1=1, axis2=3)
    rel, lower, upper = relative_errors(candidate, reference)
    square_rel, square_lower, square_upper = relative_errors(adjoint_gram(candidate),
                                                            adjoint_gram(reference))
    return {
        "frame_defect_exact": float(np.linalg.norm(difference, "fro")**2),
        "epsilon_add_lower": float(np.abs(eigenvalues).sum() / d_in),
        "epsilon_add_upper": min(2.0, float(np.linalg.eigvalsh(partial)[-1])),
        "epsilon_rel": rel,
        "relative_lower_factor": lower,
        "relative_upper_factor": upper,
        "epsilon_square_rel": square_rel,
        "square_relative_lower_factor": square_lower,
        "square_relative_upper_factor": square_upper,
    }


def moment_diagnostics(seed, quick):
    count_samples = 48 if quick else 384
    reference = haar_choi(4)
    rng = rng_for(seed, 0)
    rows = []
    haar = [haar_unitary(4, rng) for _ in range(count_samples)]
    for count in range(1, 5):
        shallow = shallow_choi(count)
        for probability in (0.0, 0.1, 0.5, 1.0):
            draw = [shallow_unitary(count, rng) if rng.random() < probability else gate
                    for gate in haar]
            metrics = channel_metrics(reference + probability * (shallow - reference), reference)
            empirical = frame_potential(draw)
            rows.append(dict(euler_gates=count, shallow_probability=probability, draws=count_samples,
                             frame_potential=empirical, frame_defect_empirical=empirical - 2, **metrics))
    return rows


def global_controls(seed, quick):
    frames, spectra = [], []
    rng = rng_for(seed, 1)
    for n in ((2, 4) if quick else (4, 6, 8)):
        d = 1 << n
        # Exact Gram matrix in the invariant span of I and SWAP, using their traces.
        permutation = np.arange(d*d).reshape(d, d).T.ravel()
        gram = np.array([[d*d, np.count_nonzero(permutation == np.arange(d*d))],
                         [np.count_nonzero(permutation == np.arange(d*d)), d*d]])
        denominator = d*d - 1
        coefficients = np.array([[1, -1/d], [-1/d, 1]]) / denominator
        eigenvalues = np.linalg.eigvalsh(coefficients @ gram)
        spectra.append(dict(n=n, operator_dimension=d**4, eigenvalue_one_multiplicity=2,
                            eigenvalue_zero_multiplicity=d**4-2,
                            max_action_error=float(np.max(np.abs(eigenvalues-1)))))
    for n in (2, 4):
        d = 1 << n
        samples = 48 if quick else 192
        for depth in (0, 2, 4, 8):
            if depth == 0:
                unitaries = [haar_unitary(d, rng) for _ in range(samples)]
            else:
                schedule = matchings(n, depth, "line_contiguous")
                unitaries = []
                for _ in range(samples):
                    states = np.eye(d, dtype=complex)
                    for gates in make_layers(schedule, rng):
                        for pair, unitary in gates:
                            states = apply_gate(states, unitary, pair)
                    unitaries.append(states.T)
            potential = frame_potential(unitaries)
            frames.append(dict(n=n, depth=depth, ensemble="haar" if depth == 0 else "brickwork",
                               draws=samples, frame_potential=potential, frame_defect_empirical=potential-2))
    return frames, spectra


def fit_classifiers(inputs, labels, features, train_size, rng):
    from scipy.optimize import minimize
    from scipy.special import expit

    n = inputs.shape[1]
    width = 2
    parameter_count = width * (n + 2) + 1
    n_features = parameter_count - 1
    frequencies = np.zeros((n, n_features))
    for i, site in enumerate(np.tile(rng.permutation(n), 3)[:n_features]):
        frequencies[site, i] = 1 if i < 2*n else rng.integers(1, 3)
    rff = np.cos(np.sum(inputs[:, :, None] * frequencies[None, :, :], axis=1)
                 + rng.uniform(-np.pi, np.pi, size=n_features))
    target = labels[:train_size]
    rows = []
    for name, design in (("frozen_pqc", features), ("rff", rff), ("mlp", np.cos(inputs))):
        mlp = name == "mlp"
        if mlp:
            def model(params, data):
                incoming = params[:n*width].reshape(n, width)
                outgoing = params[n*width+width:-1]
                hidden = np.tanh(np.sum(data[:, :, None] * incoming[None, :, :], axis=1)
                                 + params[n*width:n*width+width])
                hidden_derivative = (1 - hidden**2) * outgoing
                jacobian = np.column_stack(((data[:, :, None] * hidden_derivative[:, None, :])
                                            .reshape(len(data), -1), hidden_derivative,
                                            hidden, np.ones(len(data))))
                return np.sum(hidden * outgoing[None, :], axis=1) + params[-1], jacobian

            initial = rng.normal(0, 0.15, parameter_count)
        else:
            def model(params, data):
                jacobian = np.column_stack((data, np.ones(len(data))))
                return np.sum(jacobian * params[None, :], axis=1), jacobian

            # Match fitted parameter counts. Scale fixed features on the training split.
            scale = design[:train_size].std(axis=0)
            design = (design - design[:train_size].mean(axis=0)) / np.maximum(scale, 1e-8)
            initial = np.zeros(parameter_count)

        def loss(params):
            logits, jacobian = model(params, design[:train_size])
            penalty = 0.01 * params
            penalty[-1] = 0
            return (np.mean(np.logaddexp(0, logits) - target * logits) + 0.5 * np.sum(params * penalty),
                    np.sum(jacobian * (expit(logits) - target)[:, None], axis=0) / train_size + penalty)

        fit = minimize(loss, initial, method="L-BFGS-B", jac=True, options={"maxiter": 160})
        probabilities = expit(model(fit.x, design)[0])
        test = probabilities[train_size:]
        y_test = labels[train_size:]
        class_means = [test[y_test == y].mean() for y in (0, 1)]
        class_weights = np.bincount(y_test, minlength=2) / len(y_test)
        train_risk = np.mean((probabilities[:train_size] - target)**2)
        test_risk = np.mean((test - y_test)**2)
        rows.append(dict(model=name, fitted_parameters=parameter_count, m_train=train_size,
                         m_test=len(test), converged=bool(fit.success),
                         train_brier=train_risk, test_brier=test_risk,
                         brier_gap=abs(test_risk-train_risk),
                         test_accuracy=float(np.mean((test >= 0.5) == y_test)),
                         test_povm_accuracy=float(np.mean(np.where(y_test, test, 1-test))),
                         test_mi_input_nats=float(binary_information(test)),
                         test_mi_label_nats=float(entropy(test.mean()) -
                                                  np.sum(class_weights * entropy(class_means)))))
    return rows


def classification(n, schedule, geometry, support, seed, quick):
    rng = rng_for(seed, 3, n, GEOMETRIES.index(geometry))
    m_train, m_test = (32, 32) if quick else (128, 128)
    inputs = rng.uniform(-np.pi, np.pi, size=(m_train+m_test, n))
    labels = (np.cos(inputs[:, 0]) + 0.5*np.cos(inputs[:, 1]) > 0).astype(int)
    feature_support = [support] + [(q,) for q in range(n)] + [(0, 1)]
    if m_train == 32 and any(len(np.unique(split)) < 2 for split in (labels[:m_train],
                                                                      labels[m_train:])):
        raise ValueError("the quick classification split must contain both classes")
    features = []
    for _ in range(2):
        layers = make_layers(schedule, rng)
        batches = [readouts(evolve(batch, layers), feature_support)
                   for batch in np.array_split(inputs, math.ceil(len(inputs)/8))]
        features.append(np.vstack(batches))
    return fit_classifiers(inputs, labels, np.column_stack(features), m_train, rng)


def seeded_measurements(n, schedule, support_list, seed, geometry, quick, imperfect=None):
    depth = len(schedule)
    rng = rng_for(seed, 2, n, depth, int(geometry))
    circuit_count, input_count = (3, 4) if quick else (8, 8)
    inputs = rng.uniform(-np.pi, np.pi, size=(input_count, n))
    readout, grads, records = [], [], []
    reference = None
    for replicate in range(circuit_count):
        layers = make_layers(schedule, rng)
        if imperfect is not None:
            layer, euler_count, probability = imperfect
            # Share data, reference gates and mixture uniforms across intervention arms.
            selector = rng_for(seed, 5, n, depth, replicate)
            uniforms = selector.random(max(map(len, schedule)))
            shallow = [shallow_unitary(euler_count, selector) for _ in layers[layer]]
            layers[layer] = tuple((pair, replacement if u < probability else gate)
                                  for (pair, gate), replacement, u in
                                  zip(layers[layer], shallow, uniforms))
        values, gradients = probe_values(inputs, layers, support_list)
        readout.append(values)
        grads.append(gradients)
        if imperfect is None and replicate == 0:
            reference = layers, inputs, values
    readout, grads = np.asarray(readout), np.asarray(grads)
    for index, support in enumerate(support_list):
        f, g = readout[:, :, index], grads[:, :, index]
        records.append(dict(k=len(support), support=" ".join(map(str, support)),
                            circuits=circuit_count, data_inputs=input_count,
                            var_expectation=float(f.var(axis=0, ddof=1).mean()),
                            var_grad_mid=float(g.var(axis=0, ddof=1).mean()),
                            mean_expectation_sq=float(np.mean(f*f)),
                            mean_grad_sq=float(np.mean(g*g)),
                            v_data=float(f.var(axis=1).mean()),
                            mi_input_nats=float(binary_information((1+f)/2).mean()),
                            mi_centered_uniform_nats=float((np.log(2)-entropy((1+f)/2)).mean())))
    return records, reference


def baseline_rows(layers, inputs, support_list, values):
    n = inputs.shape[1]
    transfers = [(pair, pauli_transfer(gate)) for gates in reversed(layers)
                 for pair, gate in reversed(gates)]
    rows = []
    for idx, support in enumerate(support_list):
        sites, truncated = cone(layers, support)
        reduced_support = tuple(sites.index(q) for q in support)
        exact = readouts(evolve(inputs[:, sites], truncated), [reduced_support])[:, 0]
        gate_count = sum(map(len, truncated))
        mse_zero = float(np.mean(exact**2))
        error = float(np.max(np.abs(exact-values[:, idx])))
        for cutoff in sorted({len(support), min(n, len(support)+1)}):
            estimate, work, peak = truncated_pauli(inputs, layers, support, cutoff,
                                                  transfers=transfers)
            rows.append(dict(k=len(support), support=" ".join(map(str, support)), cutoff=cutoff,
                             cone_width=len(sites), cone_gates=gate_count,
                             exact_work=4 * gate_count * (1 << len(sites)),
                             exact_error=error, pp_path_extensions=work, pp_peak_terms=peak,
                             budget_exceeded=estimate is None,
                             mse=None if estimate is None else float(np.mean((estimate-exact)**2)),
                             mse_zero=mse_zero))
    return rows


def sweeps(seed, quick):
    primary, approx, baselines, classifiers = [], [], [], []
    seeds = [seed] if quick else [seed, seed+1, seed+2]
    for n in ((4,) if quick else (8, 12, 16)):
        target_depth = 2 * math.ceil(math.log2(n))
        sizes = sorted({1, 2, math.ceil(math.log2(n)), n//2, n})
        for geometry_index, geometry in enumerate(GEOMETRIES):
            support_list = supports(n, geometry, sizes)
            for depth in sorted({2, target_depth // 2, target_depth}):
                schedule = matchings(n, depth, geometry)
                exact = [(exact_product_moment(n, schedule, support),
                          exact_product_moment(n, schedule, support, probe_site=0))
                         for support in support_list]
                for sample_seed in seeds:
                    common = dict(n=n, depth=depth, geometry=geometry, seed=sample_seed)
                    rows, sample = seeded_measurements(n, schedule, support_list, sample_seed,
                                                       geometry_index, quick)
                    for row, (f2, g2) in zip(rows, exact):
                        primary.append(dict(**common, **row, exact_expectation_variance=f2,
                                            exact_gradient_variance=g2, haar_expectation_variance=
                                            1 / ((1 << n) + 1), haar_gradient_variance=
                                            (1 << n)**2 / (2 * ((1 << (2*n))-1) * ((1 << n)+1))))
                    # Benchmark all support sizes at the locked depth, with bounded term work.
                    if depth == target_depth:
                        baselines.extend(dict(**common, **row) for row in
                                         baseline_rows(sample[0], sample[1], support_list, sample[2]))
                        k = math.ceil(math.log2(n))
                        classifiers.extend(dict(**common, k=k, **row) for row in
                                           classification(n, schedule, geometry,
                                                          support_list[sizes.index(k)],
                                                          sample_seed, quick))
    for n in ((4,) if quick else (6, 8, 10)):
        depth = 2 * math.ceil(math.log2(n))
        schedule = matchings(n, depth, "line_contiguous")
        support_list = supports(n, "line_contiguous", [1, math.ceil(math.log2(n)), n])
        cone_layers = [cone(schedule_as_gates(schedule), support)[1]
                       for support in support_list]
        for sample_seed in seeds:
            for label, layer in (("interior", depth//2-1), ("final", depth-1)):
                counts = (1, 4) if quick else (1, 2, 3, 4)
                for count in counts:
                    for probability in (0.0, 0.1, 0.5, 1.0):
                        rows, _ = seeded_measurements(n, schedule, support_list, sample_seed, 0, quick,
                                                      (layer, count, probability))
                        for row, reduction in zip(rows, cone_layers):
                            approx.append(dict(n=n, depth=depth, seed=sample_seed, position=label,
                                               euler_gates=count, shallow_probability=probability,
                                               active_imperfect_blocks=len(reduction[layer]),
                                               **row))
    return seeds, primary, approx, baselines, classifiers


def schedule_as_gates(schedule):
    return [tuple((pair, None) for pair in matching) for matching in schedule]


def falsification(rows, quick):
    locked = {}
    for n in sorted({row["n"] for row in rows}):
        k = math.ceil(math.log2(n))
        for geometry in GEOMETRIES[1:]:
            relevant = [row for row in rows if row["n"] == n and row["geometry"] == geometry
                        and row["k"] == k]
            cutoffs = sorted({row["cutoff"] for row in relevant})
            trials = []
            for cutoff in cutoffs:
                group = [row for row in relevant if row["cutoff"] == cutoff]
                complete = all(not row["budget_exceeded"] for row in group)
                trials.append(dict(cutoff=cutoff, completed=complete,
                                   mean_mse=float(np.mean([r["mse"] for r in group])) if complete else None,
                                   mean_zero_mse=float(np.mean([r["mse_zero"] for r in group])),
                                   max_path_extensions=max(r["pp_path_extensions"] for r in group),
                                   exact_work=group[0]["exact_work"]))
            passing = [trial for trial in trials if trial["completed"] and trial["mean_mse"] <= MSE_LIMIT]
            chosen = min(passing, key=lambda trial: trial["max_path_extensions"], default=None)
            locked[(n, geometry)] = dict(n=n, geometry=geometry, k=k, trials=trials, selected=chosen,
                                         beats_exact=bool(chosen and
                                                          chosen["max_path_extensions"] < chosen["exact_work"]))
    rates = []
    for geometry in GEOMETRIES[1:]:
        cells = [v for key, v in locked.items() if key[1] == geometry]
        if len(cells) > 1 and all(cell["selected"] for cell in cells):
            path_growth, exact_growth = [], []
            for first, second in zip(cells, cells[1:]):
                gap = second["n"] - first["n"]
                path_growth.append(math.log2(second["selected"]["max_path_extensions"] /
                                             first["selected"]["max_path_extensions"]) / gap)
                exact_growth.append(math.log2(second["selected"]["exact_work"] /
                                              first["selected"]["exact_work"]) / gap)
            rates.append(dict(geometry=geometry, pp_log2_growth_per_qubit=path_growth,
                              exact_log2_growth_per_qubit=exact_growth,
                              slower_on_both_intervals=all(a < b for a, b in
                                                           zip(path_growth, exact_growth))))
    triggered = (not quick and all(c["beats_exact"] for c in locked.values())
                 and len(rates) == 2 and all(rate["slower_on_both_intervals"] for rate in rates))
    return dict(mse_threshold=MSE_LIMIT, cells=list(locked.values()), finite_growth=rates,
                finite_size_threshold_triggered=triggered,
                asymptotic_subexponential_scaling="undetermined from finite sweep")


def approximation_checks(rows, diagnostics):
    metrics = {(row["euler_gates"], row["shallow_probability"]): row for row in diagnostics}
    lookup = {(row["n"], row["seed"], row["k"], row["euler_gates"],
               row["position"], row["shallow_probability"]): row for row in rows}
    checks = []
    for row in rows:
        n, seed, k, count, position, q = (row[key] for key in
                                         ("n", "seed", "k", "euler_gates", "position",
                                          "shallow_probability"))
        schedule = matchings(n, row["depth"], "line_contiguous")
        support = tuple(map(int, row["support"].split()))
        b = row["active_imperfect_blocks"]
        m = metrics[count, q]
        add = b * m["epsilon_add_upper"]
        low, high = (m["square_relative_lower_factor"]**b,
                     m["square_relative_upper_factor"]**b)
        f2 = exact_product_moment(n, schedule, support)
        g2 = exact_product_moment(n, schedule, support, probe_site=0)
        reference = lookup[n, seed, k, count, position, 0.0]
        checks.append(dict(n=n, depth=row["depth"], seed=seed, k=k, position=position,
                           euler_gates=count, shallow_probability=q, active_imperfect_blocks=b,
                           epsilon_add_lower=m["epsilon_add_lower"],
                           epsilon_add_upper=m["epsilon_add_upper"], epsilon_rel=m["epsilon_rel"],
                           epsilon_square_rel=m["epsilon_square_rel"], additive_budget=add,
                           square_lower_factor=low, square_upper_factor=high,
                           exact_expectation_variance=f2, exact_gradient_variance=g2,
                           additive_expectation_half_margin=add <= f2 / 2,
                           additive_gradient_half_margin=add <= g2 / 2,
                           square_factor_two=(low >= 0.5 - 1e-12 and high <= 2 + 1e-12),
                           sampled_expectation_moment_change=row["mean_expectation_sq"] -
                           reference["mean_expectation_sq"],
                           sampled_gradient_moment_change=row["mean_grad_sq"] -
                           reference["mean_grad_sq"]))
    return checks


def verify_qiskit(seed, output_dir):
    import openqasm3
    import qiskit
    from qiskit import QuantumCircuit, qasm3, transpile
    from qiskit.quantum_info import SparsePauliOp, Statevector

    cases = []
    for index, (n, geometry, count) in enumerate(((4, "line_contiguous", 0),
                                                  (4, "grid_scattered", 1),
                                                  (6, "line_strided", 4))):
        rng = rng_for(seed, 4, index)
        layers = make_layers(matchings(n, 4, geometry), rng, 3, count, float(count > 0))
        x = rng.uniform(-np.pi, np.pi, n)
        support = supports(n, geometry, [2])[0]
        expected, grad = probe_values(x[None, :], layers, [support])
        operator = SparsePauliOp("".join("Z" if q in support else "I" for q in range(n)))

        def circuit(angle):
            qc = QuantumCircuit(n)
            for site, value in enumerate(x):
                qc.ry(value, n - 1 - site)
            for layer, gates in enumerate(layers):
                for (a, b), gate in gates:
                    qc.unitary(gate, [n-1-b, n-1-a])
                if layer == 1:
                    qc.rx(angle, n-1)
            return qc

        qc = circuit(0)
        state = Statevector.from_instruction(qc)
        native = evolve(x[None, :], layers)[0]
        compiled = transpile(qc, basis_gates=["u", "cx"], optimization_level=0,
                             seed_transpiler=seed % (1 << 32))
        source = qasm3.dumps(compiled)
        openqasm3.parse(source)
        restored = Statevector.from_instruction(qasm3.loads(source))
        qiskit_gradient = (Statevector.from_instruction(circuit(np.pi/2)).expectation_value(operator)
                           - Statevector.from_instruction(circuit(-np.pi/2)).expectation_value(operator)) / 2
        difference = dict(state_error=float(np.max(np.abs(state.data-native))),
                          expectation_error=float(abs(state.expectation_value(operator)-expected.item())),
                          gradient_error=float(abs(qiskit_gradient-grad.item())),
                          qasm3_phase_aligned_state_error=float(np.max(np.abs(
                              restored.data * np.exp(-1j * np.angle(np.vdot(native, restored.data))) -
                              native))))
        if max(difference.values()) > 1e-10:
            raise AssertionError(f"Qiskit verification failed: {difference}")
        filename = f"verify_{geometry}.qasm"
        (output_dir / filename).write_text(source, encoding="utf-8")
        cases.append(dict(n=n, geometry=geometry, euler_gates=count, qasm3=filename, **difference))
    return dict(seed=seed, qiskit=qiskit.__version__, numpy=np.__version__, cases=cases)


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n", encoding="utf-8")


def plot_results(path, primary, diagnostics, sizes):
    try:
        import matplotlib

        matplotlib.use("Agg")
        from matplotlib import pyplot as plt
    except ImportError as exc:
        print(
            f"Warning: matplotlib unavailable ({exc}); skipping figure generation ({path.name}).",
            file=sys.stderr,
        )
        return

    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), layout="constrained")
    palette = ("#0072B2", "#D55E00", "#009E73")
    n = max(sizes)
    depth = 2 * math.ceil(math.log2(n))
    for geometry, color in zip(GEOMETRIES, palette):
        rows = [r for r in primary if r["n"] == n and r["depth"] == depth and
                r["geometry"] == geometry and r["seed"] == primary[0]["seed"]]
        for axis, metric in zip(axes, ("exact_gradient_variance", "exact_expectation_variance")):
            axis.semilogy([r["k"] for r in rows], [r[metric] for r in rows], "o-", color=color,
                          label=geometry.replace("_", " "))
    axes[0].set_title("Mid-layer gradient")
    axes[0].set_ylabel("Exact ensemble variance")
    axes[1].set_title("Pauli readout")
    axes[1].set_ylabel("Exact ensemble variance")
    axes[1].axhline(1 / ((1 << n) + 1), color="#555555", ls="--", label="Global Haar")
    axes[1].legend(fontsize=8)
    for axis in axes[:2]:
        axis.set_xlabel("Observable support (qubits)")
        axis.set_xticks(sorted({r["k"] for r in rows}))
    for count, style in zip(range(1, 5), ("o-", "s--", "^:", "d-.")):
        rows = [r for r in diagnostics if r["euler_gates"] == count]
        axes[2].plot([r["shallow_probability"] for r in rows],
                     [r["frame_defect_exact"] for r in rows], style, label=str(count))
    axes[2].set_title("Block moment error")
    axes[2].set_ylabel(r"Exact frame defect $\Delta_2$")
    axes[2].set_xlabel("Shallow-block mixture probability")
    axes[2].legend(title="Euler rotations", fontsize=8, title_fontsize=8)
    fig.suptitle(f"Mesoscopic support and local two-design defects · n = {n}, depth = {depth}")
    fig.savefig(path, dpi=240)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--verify-qiskit", action="store_true",
                        help="run the independent Qiskit / OpenQASM verification only")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.verify_qiskit:
        verification = verify_qiskit(args.seed, args.output_dir)
        write_json(args.output_dir / "qiskit_verification.json", verification)
        print(f"Qiskit and OpenQASM checks passed for {len(verification['cases'])} circuits")
        return

    diagnostics = moment_diagnostics(args.seed, args.quick)
    frames, spectra = global_controls(args.seed, args.quick)
    seeds, primary, approx, baselines, classifiers = sweeps(args.seed, args.quick)
    checks = approximation_checks(approx, diagnostics)
    datasets = dict(support_sweep=primary, approximate_sweep=approx, approximation_checks=checks,
                    block_moments=diagnostics, global_frame_potentials=frames,
                    weingarten_spectrum=spectra, classical_surrogates=baselines, classification=classifiers)
    for name, rows in datasets.items():
        write_csv(args.output_dir / f"{name}.csv", rows)
    ablation = [r for r in checks if r["shallow_probability"] > 0]
    summary = dict(seed=args.seed, seeds=seeds, quick=args.quick, numpy=np.__version__,
                   rows={name: len(rows) for name, rows in datasets.items()},
                   path_budget=PATH_BUDGET, max_lightcone_error=max(r["exact_error"] for r in baselines),
                   n_path_budget_exceeded=sum(r["budget_exceeded"] for r in baselines),
                   approximation=dict(nonzero_mixture_rows=len(ablation),
                                      additive_half_gradient_margin=sum(
                                          r["additive_gradient_half_margin"] for r in ablation),
                                      square_factor_two=sum(r["square_factor_two"] for r in ablation)),
                   falsification=falsification(baselines, args.quick))
    plot_results(args.output_dir / "phase_diagram.png", primary, diagnostics,
                 sorted({r["n"] for r in primary}))
    write_json(args.output_dir / "summary_metrics.json", summary)
    print(f"Wrote {sum(summary['rows'].values())} CSV rows to {args.output_dir}")
    print(f"Finite-size falsification threshold triggered: "
          f"{summary['falsification']['finite_size_threshold_triggered']}")


if __name__ == "__main__":
    main()
