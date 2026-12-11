"""Numerical core for Task-First Hodge-Gated aggregation.

The functions in this module are deliberately independent of PyTorch models.
Keeping graph construction, Hodge decomposition, and constrained weight
selection here makes the research logic testable without running FL training.
"""

import math

import numpy as np


class THGError(RuntimeError):
    """Raised when a THG round cannot produce trustworthy evidence."""


def build_comparison_graph(client_ids, degree=4, seed=0):
    """Build a deterministic connected circulant graph.

    The requested degree is reduced when an undirected regular graph would be
    impossible (``n * degree`` odd).  A seeded permutation changes the ring
    layout without relying on an unbounded random graph generation loop.
    """
    clients = tuple(int(client_id) for client_id in client_ids)
    if len(set(clients)) != len(clients):
        raise ValueError('client_ids must be unique')
    n_clients = len(clients)
    if n_clients < 2:
        return tuple()

    target_degree = min(max(int(degree), 1), n_clients - 1)
    if (n_clients * target_degree) % 2:
        target_degree -= 1
    if target_degree < 1:
        target_degree = 1

    rng = np.random.RandomState(int(seed) % (2 ** 32))
    order = [clients[index] for index in rng.permutation(n_clients)]
    positions = {client_id: index for index, client_id in enumerate(order)}
    undirected = set()

    half_degree = target_degree // 2
    for position, source in enumerate(order):
        for offset in range(1, half_degree + 1):
            target = order[(position + offset) % n_clients]
            undirected.add(tuple(sorted((source, target))))

    if target_degree % 2:
        if n_clients % 2:
            raise THGError('odd regular degree requires an even client count')
        offset = n_clients // 2
        for position in range(offset):
            source = order[position]
            target = order[position + offset]
            undirected.add(tuple(sorted((source, target))))

    # Orient every edge by the seeded ring order.  Orientation is arbitrary,
    # but it must remain stable because it determines the sign of edge flows.
    edges = []
    for left, right in undirected:
        if positions[left] < positions[right]:
            edges.append((left, right))
        else:
            edges.append((right, left))
    edges.sort(key=lambda edge: (positions[edge[0]], positions[edge[1]]))

    if not is_connected(clients, edges):
        # This should not be reached for the circulant construction.  The
        # explicit ring is a bounded deterministic fallback.
        edges = [
            (order[index], order[(index + 1) % n_clients])
            for index in range(n_clients)
        ]
    return tuple(edges)


def is_connected(client_ids, edges):
    clients = tuple(client_ids)
    if not clients:
        return True
    adjacency = {client_id: set() for client_id in clients}
    for source, target in edges:
        if source not in adjacency or target not in adjacency:
            return False
        adjacency[source].add(target)
        adjacency[target].add(source)
    seen = set()
    stack = [clients[0]]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(adjacency[node] - seen)
    return len(seen) == len(clients)


def assign_edge_targets(edges, client_ids, reports_per_edge=5, seed=0):
    """Assign a reproducible subset of target clients to every graph edge."""
    clients = tuple(int(client_id) for client_id in client_ids)
    if not clients:
        return {}
    count = min(max(int(reports_per_edge), 1), len(clients))
    rng = np.random.RandomState((int(seed) + 104729) % (2 ** 32))
    assignments = {}
    for edge in edges:
        assignments[edge] = tuple(
            clients[index] for index in rng.permutation(len(clients))[:count]
        )
    return assignments


def aggregate_edge_reports(edges, reports, min_reports=2, epsilon=1e-8):
    """Aggregate directed task comparisons with median and MAD reliability."""
    values = []
    raw_weights = []
    valid_counts = []
    required = max(int(min_reports), 1)
    for edge in edges:
        edge_reports = [
            float(value) for value in reports.get(edge, ())
            if value is not None and math.isfinite(float(value))
        ]
        if len(edge_reports) < required:
            raise THGError(
                'edge %s has %d valid reports, requires %d' %
                (str(edge), len(edge_reports), required)
            )
        array = np.asarray(edge_reports, dtype=np.float64)
        median = float(np.median(array))
        mad = float(np.median(np.abs(array - median)))
        values.append(median)
        raw_weights.append(len(edge_reports) / (mad * mad + float(epsilon)))
        valid_counts.append(len(edge_reports))

    weights = np.asarray(raw_weights, dtype=np.float64)
    if weights.size:
        normalizer = float(np.median(weights))
        if not math.isfinite(normalizer) or normalizer <= 0:
            raise THGError('invalid edge reliability normalization')
        weights = np.clip(weights / normalizer, 1e-6, 1e6)
    return (
        np.asarray(values, dtype=np.float64),
        weights,
        np.asarray(valid_counts, dtype=np.int64),
    )


def incidence_matrix(client_ids, edges):
    client_ids = tuple(client_ids)
    index = {client_id: position for position, client_id in enumerate(client_ids)}
    matrix = np.zeros((len(edges), len(client_ids)), dtype=np.float64)
    for row, (source, target) in enumerate(edges):
        if source not in index or target not in index:
            raise ValueError('edge contains a client absent from client_ids')
        if source == target:
            raise ValueError('self edges are not allowed')
        matrix[row, index[source]] = 1.0
        matrix[row, index[target]] = -1.0
    return matrix


def hodge_decompose(client_ids, edges, edge_flow, edge_weights,
                    epsilon=1e-12):
    """Fit the zero-sum client potential and return its cyclic residual."""
    clients = tuple(client_ids)
    if len(clients) < 2 or not edges:
        raise THGError('Hodge decomposition requires at least two clients')
    if not is_connected(clients, edges):
        raise THGError('comparison graph is disconnected')

    flow = np.asarray(edge_flow, dtype=np.float64)
    weights = np.asarray(edge_weights, dtype=np.float64)
    if flow.shape != (len(edges),) or weights.shape != flow.shape:
        raise ValueError('edge flow and weight shapes must match the edge list')
    if (
        not np.all(np.isfinite(flow)) or
        not np.all(np.isfinite(weights)) or
        np.any(weights <= 0)
    ):
        raise THGError('edge flow and weights must be finite with positive weights')

    incidence = incidence_matrix(clients, edges)
    laplacian = incidence.T.dot(weights[:, None] * incidence)
    right_hand_side = incidence.T.dot(weights * flow)
    n_clients = len(clients)
    kkt = np.zeros((n_clients + 1, n_clients + 1), dtype=np.float64)
    kkt[:n_clients, :n_clients] = laplacian
    kkt[:n_clients, n_clients] = 1.0
    kkt[n_clients, :n_clients] = 1.0
    rhs = np.concatenate((right_hand_side, np.zeros(1, dtype=np.float64)))
    solution, _, rank, _ = np.linalg.lstsq(kkt, rhs, rcond=None)
    if rank < n_clients + 1:
        raise THGError('Hodge KKT system is rank deficient')

    scores = solution[:n_clients]
    residual = flow - incidence.dot(scores)
    numerator = float(np.sum(weights * residual * residual))
    denominator = float(np.sum(weights * flow * flow))
    kappa = numerator / (denominator + float(epsilon))
    kappa = float(np.clip(kappa, 0.0, 1.0))
    orthogonality = incidence.T.dot(weights * residual)
    if not np.all(np.isfinite(scores)) or not math.isfinite(kappa):
        raise THGError('Hodge decomposition produced non-finite values')
    return {
        'scores': scores,
        'residual': residual,
        'kappa': kappa,
        'incidence': incidence,
        'orthogonality_error': float(np.linalg.norm(orthogonality)),
    }


def direct_divergence_scores(client_ids, edges, edge_flow, edge_weights):
    """A non-Hodge ablation based on normalized signed edge divergence."""
    incidence = incidence_matrix(client_ids, edges)
    flow = np.asarray(edge_flow, dtype=np.float64)
    weights = np.asarray(edge_weights, dtype=np.float64)
    weighted_degree = np.sum(
        weights[:, None] * np.abs(incidence), axis=0
    )
    scores = incidence.T.dot(weights * flow)
    scores = scores / np.maximum(weighted_degree, 1e-12)
    scores -= float(np.mean(scores))
    return scores


def project_simplex(values):
    """Euclidean projection onto ``{x >= 0, sum(x) = 1}``."""
    vector = np.asarray(values, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError('simplex projection requires a non-empty vector')
    if not np.all(np.isfinite(vector)):
        raise ValueError('simplex projection received non-finite values')
    sorted_values = np.sort(vector)[::-1]
    cumulative = np.cumsum(sorted_values) - 1.0
    indices = np.arange(1, vector.size + 1, dtype=np.float64)
    active = np.nonzero(sorted_values - cumulative / indices > 0)[0]
    if active.size == 0:
        raise THGError('simplex projection found no active coordinate')
    rho = int(active[-1])
    threshold = cumulative[rho] / float(rho + 1)
    projected = np.maximum(vector - threshold, 0.0)
    projected /= float(np.sum(projected))
    return projected


def project_simplex_halfspace(values, probe, lower_bound,
                              tolerance=1e-10, max_iterations=100):
    """Project onto a simplex intersected with ``probe @ x >= lower_bound``."""
    vector = np.asarray(values, dtype=np.float64)
    probe = np.asarray(probe, dtype=np.float64)
    if vector.shape != probe.shape:
        raise ValueError('values and probe must have the same shape')
    projected = project_simplex(vector)
    if float(np.dot(probe, projected)) >= float(lower_bound) - tolerance:
        return projected, False
    if float(np.max(probe)) < float(lower_bound) - tolerance:
        raise THGError('spectral halfspace is infeasible on the simplex')

    def violation(multiplier):
        candidate = project_simplex(vector + multiplier * probe)
        return float(np.dot(probe, candidate) - lower_bound), candidate

    low = 0.0
    high = 1.0
    high_value, high_candidate = violation(high)
    for _ in range(max_iterations):
        if high_value >= 0:
            break
        high *= 2.0
        high_value, high_candidate = violation(high)
    else:
        raise THGError('failed to bracket the spectral projection multiplier')

    result = high_candidate
    for _ in range(max_iterations):
        middle = 0.5 * (low + high)
        middle_value, middle_candidate = violation(middle)
        result = middle_candidate
        if abs(middle_value) <= tolerance:
            break
        if middle_value < 0:
            low = middle
        else:
            high = middle
    return result, True


def select_task_first_weights(fedavg_weights, scores, kappa, gate_threshold,
                              anchor_gamma, spectral_probe, spectral_delta,
                              use_cycle_gate=True, use_spectral_constraint=True,
                              allow_no_update=True):
    """Solve the task-first anchored quadratic program by exact projection.

    The spectral probe only defines a halfspace.  It is never added to the
    objective, so positive spectral change cannot by itself earn more weight.
    """
    fedavg = np.asarray(fedavg_weights, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    probe = np.asarray(spectral_probe, dtype=np.float64)
    if fedavg.ndim != 1 or fedavg.size == 0:
        raise ValueError('fedavg_weights must be a non-empty vector')
    if scores.shape != fedavg.shape or probe.shape != fedavg.shape:
        raise ValueError('scores and spectral_probe must match fedavg_weights')
    if (
        np.any(fedavg < 0) or
        not np.all(np.isfinite(fedavg)) or
        not np.all(np.isfinite(scores)) or
        not np.all(np.isfinite(probe))
    ):
        raise THGError('weight optimization received invalid values')
    fedavg_sum = float(np.sum(fedavg))
    if fedavg_sum <= 0:
        raise THGError('FedAvg weights have zero mass')
    fedavg = fedavg / fedavg_sum
    if gate_threshold <= 0:
        raise ValueError('gate_threshold must be positive')
    if anchor_gamma <= 0:
        raise ValueError('anchor_gamma must be positive')
    if spectral_delta < 0:
        raise ValueError('spectral_delta must be non-negative')

    gate = (
        max(0.0, 1.0 - float(kappa) / float(gate_threshold))
        if use_cycle_gate else 1.0
    )
    scale = max(
        float(np.median(np.abs(scores))),
        float(np.mean(np.abs(scores))),
    )
    beta = float(anchor_gamma) * scale
    if scale <= 1e-12 or gate <= 0:
        unconstrained = fedavg.copy()
        beta = 0.0 if scale <= 1e-12 else beta
    else:
        unconstrained = fedavg + gate * scores / (2.0 * beta)

    if allow_no_update:
        anchor = np.concatenate((np.zeros(1), fedavg))
        objective_point = np.concatenate((np.zeros(1), unconstrained))
        extended_probe = np.concatenate((np.zeros(1), probe))
    else:
        anchor = fedavg
        objective_point = unconstrained
        extended_probe = probe

    # With zero task signal the objective is exactly the FedAvg anchor.
    if scale <= 1e-12:
        objective_point = anchor

    if use_spectral_constraint:
        selected, spectral_active = project_simplex_halfspace(
            objective_point, extended_probe, -float(spectral_delta)
        )
    else:
        selected = project_simplex(objective_point)
        spectral_active = False

    if allow_no_update:
        no_update_weight = float(selected[0])
        client_weights = selected[1:]
    else:
        no_update_weight = 0.0
        client_weights = selected
    return {
        'client_weights': client_weights,
        'no_update_weight': no_update_weight,
        'gate': float(gate),
        'beta': float(beta),
        'spectral_active': bool(spectral_active),
        'predicted_spectral_change': float(np.dot(probe, client_weights)),
        'objective_anchor_distance': float(
            np.linalg.norm(selected - anchor)
        ),
    }
