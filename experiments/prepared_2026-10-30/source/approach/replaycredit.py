"""ReplayCredit: counterfactual delay-harm learning for asynchronous FL.

This module adapts the round-based simulator used by this repository to an
event-driven asynchronous server.  Client work is still executed sequentially
on one machine, but every local job is tagged with a source server version and
is inserted into a deterministic virtual-time arrival queue.  The server then
processes one arrival at a time.

The implementation follows the method specification from the ReplayCredit idea
card: matched omit/immediate/delayed probes, separate value and delay-harm
heads, a recent influence-debt ledger, and a harm/radius constrained allocator.
Shadow states are observational only and never change the production model.
"""

import copy
import hashlib
import heapq
import io
import json
import math
import os
import random
import time
from argparse import ArgumentParser
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from approach.fedavg import FedAvg
from utils import compute_accuracy, mkdirs


FEATURE_ORDER = (
    'source_version_lag',
    'log_clipped_norm',
    'recent_mass_share',
    'arrival_progress',
    'calibration_loss',
)
Q_VALUES = (1, 4, 8)


def clone_state(state):
    return {key: value.detach().cpu().clone() for key, value in state.items()}


def state_delta(after, before):
    """Return a floating-point model delta in canonical state-dict order."""
    delta = {}
    for key, old_value in before.items():
        new_value = after[key].detach().cpu()
        if torch.is_floating_point(old_value):
            delta[key] = new_value.to(dtype=old_value.dtype) - old_value
        else:
            # Integer buffers (for example BN num_batches_tracked) are not
            # additive model updates and remain controlled by the server.
            delta[key] = torch.zeros_like(old_value, dtype=torch.float32)
    return delta


def state_norm(delta):
    total = 0.0
    for value in delta.values():
        if torch.is_floating_point(value):
            total += float(torch.sum(value.detach().double() ** 2).item())
    return math.sqrt(total)


def clip_delta(delta, clip_norm):
    norm = state_norm(delta)
    if not math.isfinite(norm):
        raise ValueError('client update has a non-finite norm')
    scale = 1.0
    if clip_norm > 0.0 and norm > clip_norm:
        scale = clip_norm / max(norm, 1e-12)
    clipped = {
        key: value.detach().cpu().clone() * scale
        for key, value in delta.items()
    }
    return clipped, norm, norm * scale


def apply_delta(state, delta, scale=1.0):
    """Apply an additive floating-point update without mutating either input."""
    result = {}
    for key, base in state.items():
        update = delta[key]
        if torch.is_floating_point(base):
            if update.shape != base.shape or not torch.isfinite(update).all():
                raise ValueError('invalid update tensor for state key %s' % key)
            result[key] = base + update.to(dtype=base.dtype) * float(scale)
        else:
            result[key] = base.clone()
    return result


def scale_delta(delta, scale):
    return {key: value.detach().cpu().clone() * float(scale)
            for key, value in delta.items()}


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in state.items():
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        # Avoid torch.Tensor.numpy(): the repository's pinned PyTorch can be
        # used with a newer NumPy runtime where that optional bridge is
        # unavailable.  The legacy torch serialization is deterministic for a
        # single CPU tensor and does not materialize millions of Python ints.
        buffer = io.BytesIO()
        torch.save(tensor, buffer, _use_new_zipfile_serialization=False)
        digest.update(buffer.getbuffer())
    return digest.hexdigest()


def lag_bucket(lag):
    lag = int(lag)
    if lag <= 0:
        return 0
    if lag == 1:
        return 1
    if lag <= 3:
        return 2
    if lag <= 7:
        return 3
    return 4


def build_ranking_pairs(targets, client_ids, lags):
    """Build the within-client then within-lag-bucket ranking set."""
    targets = np.asarray(targets, dtype=np.float64)
    pairs = set()
    has_client_partner = set()
    for i in range(len(targets)):
        for j in range(i + 1, len(targets)):
            if client_ids[i] == client_ids[j] and targets[i] != targets[j]:
                pairs.add((i, j))
                has_client_partner.add(i)
                has_client_partner.add(j)
    for i in range(len(targets)):
        if i in has_client_partner:
            continue
        for j in range(i + 1, len(targets)):
            if j in has_client_partner:
                continue
            if lag_bucket(lags[i]) == lag_bucket(lags[j]) and targets[i] != targets[j]:
                pairs.add((i, j))
    return sorted(pairs)


@dataclass
class LinearHead:
    feature_mean: np.ndarray
    feature_scale: np.ndarray
    target_mean: float
    target_scale: float
    weight: np.ndarray
    intercept: float
    beta: float
    gamma: float

    def predict(self, features):
        features = np.asarray(features, dtype=np.float64)
        if features.ndim == 1:
            features = features.reshape(1, -1)
        standardized = (features - self.feature_mean) / self.feature_scale
        prediction = standardized.dot(self.weight) + self.intercept
        return prediction * self.target_scale + self.target_mean

    def as_dict(self):
        return {
            'feature_mean': self.feature_mean.tolist(),
            'feature_scale': self.feature_scale.tolist(),
            'target_mean': self.target_mean,
            'target_scale': self.target_scale,
            'weight': self.weight.tolist(),
            'intercept': self.intercept,
            'beta': self.beta,
            'gamma': self.gamma,
        }


def _ranking_loss(prediction, target, pairs):
    if not pairs:
        return prediction.new_tensor(0.0)
    left = torch.tensor([i for i, _ in pairs], dtype=torch.long)
    right = torch.tensor([j for _, j in pairs], dtype=torch.long)
    signs = torch.sign(target[left] - target[right])
    return torch.nn.functional.softplus(
        -signs * (prediction[left] - prediction[right])
    ).mean()


def fit_linear_head(features, targets, client_ids, lags, beta, gamma,
                    steps=200, learning_rate=0.05):
    """Fit one affine Huber + ranking head on CPU."""
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    if features.ndim != 2 or len(features) != len(targets) or len(targets) == 0:
        raise ValueError('head fitting requires a non-empty two-dimensional design')

    feature_mean = features.mean(axis=0)
    feature_scale = features.std(axis=0)
    feature_scale[feature_scale < 1e-12] = 1.0
    target_mean = float(targets.mean())
    target_scale = float(targets.std())
    if target_scale < 1e-12:
        target_scale = 1.0

    x = torch.tensor((features - feature_mean) / feature_scale, dtype=torch.float64)
    y = torch.tensor((targets - target_mean) / target_scale, dtype=torch.float64)
    weight = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    intercept = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([weight, intercept], lr=float(learning_rate))
    pairs = build_ranking_pairs(targets, client_ids, lags)

    for _ in range(max(1, int(steps))):
        optimizer.zero_grad()
        prediction = x.mv(weight) + intercept
        huber = torch.nn.functional.huber_loss(prediction, y, delta=1.0)
        ranking = _ranking_loss(prediction, y, pairs)
        loss = huber + float(beta) * ranking + float(gamma) * torch.sum(weight ** 2)
        loss.backward()
        optimizer.step()

    return LinearHead(
        feature_mean=feature_mean,
        feature_scale=feature_scale,
        target_mean=target_mean,
        target_scale=target_scale,
        weight=np.asarray(weight.detach().tolist(), dtype=np.float64),
        intercept=float(intercept.detach().item()),
        beta=float(beta),
        gamma=float(gamma),
    )


def score_linear_head(head, features, targets, client_ids, lags):
    if len(targets) == 0:
        return 0.0
    targets = np.asarray(targets, dtype=np.float64)
    # Validation must use the target scaler fitted on the training partition.
    target_std = (targets - head.target_mean) / head.target_scale
    prediction = np.asarray(head.predict(features), dtype=np.float64)
    prediction_std = (prediction - head.target_mean) / head.target_scale
    error = prediction_std - target_std
    absolute = np.abs(error)
    huber = np.where(absolute <= 1.0, 0.5 * error ** 2, absolute - 0.5).mean()
    pairs = build_ranking_pairs(targets, client_ids, lags)
    if pairs:
        rank_terms = []
        for left, right in pairs:
            sign = np.sign(target_std[left] - target_std[right])
            margin = sign * (prediction_std[left] - prediction_std[right])
            rank_terms.append(float(np.logaddexp(0.0, -margin)))
        ranking = float(np.mean(rank_terms))
    else:
        ranking = 0.0
    return float(huber + head.beta * ranking)


def influence_debt(decisions, client_id, n_clients):
    total_mass = sum(float(row['mass']) for row in decisions)
    if total_mass <= 0.0:
        share = 0.0
    else:
        client_mass = sum(float(row['mass']) for row in decisions
                          if int(row['client_id']) == int(client_id))
        share = client_mass / total_mass
    return max(1.0 / float(n_clients) - share, 0.0), share


def allocate_mass(value_hat, harm_hat, debt, update_norm,
                  debt_lambda, harm_budget, radius, max_mass):
    values = (value_hat, harm_hat, debt, update_norm,
              debt_lambda, harm_budget, radius, max_mass)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError('allocator received a non-finite value')
    if min(debt_lambda, harm_budget, radius, max_mass) < 0.0:
        raise ValueError('allocator controller parameters must be nonnegative')
    score = float(value_hat) + float(debt_lambda) * float(debt)
    if update_norm <= 0.0:
        return 0.0, 'zero_update', score, math.inf, math.inf
    if score <= 0.0:
        return 0.0, 'nonpositive_score', score, math.inf, radius / update_norm
    positive_harm = max(float(harm_hat), 0.0)
    harm_cap = math.inf if positive_harm == 0.0 else harm_budget / positive_harm
    radius_cap = radius / update_norm
    mass = min(float(max_mass), harm_cap, radius_cap)
    return max(mass, 0.0), 'accepted', score, harm_cap, radius_cap


@dataclass(order=True)
class ClientJob:
    arrival_time: float
    serial: int
    client_id: int = field(compare=False)
    source_version: int = field(compare=False)
    update: dict = field(compare=False)


@dataclass
class ReplayProbe:
    probe_id: int
    focal_arrival_id: int
    client_id: int
    start_server_step: int
    q: int
    features: np.ndarray
    update: dict
    update_hash: str
    omit_state: dict
    immediate_state: dict
    delayed_state: dict
    value: float
    start_hash: str = None
    q_snapshot_hash: str = None
    cursor: int = 0
    delayed_value: float = None
    harm: float = None
    status: str = 'active'


class ReplayCredit(FedAvg):
    """Event-driven asynchronous ReplayCredit trainer."""

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        # Keep the local objectives supported by FedAvg.
        parser.add_argument('--feddecorr', action='store_true')
        parser.add_argument('--feddecorr_coef', type=float, default=0.1)
        parser.add_argument('--hscc', action='store_true')
        parser.add_argument('--hscc_beta', type=float, default=5)
        parser.add_argument('--hscc_gamma', type=float, default=10)
        parser.add_argument('--hscc_tau', type=float, default=0.75)
        parser.add_argument('--skip_local_eval', action='store_true')
        parser.add_argument('--safe_local_eval', action='store_true')

        parser.add_argument('--rc_probe_rate', type=float, default=0.05)
        parser.add_argument('--rc_probe_q', type=str, default='1,4,8')
        parser.add_argument('--rc_probe_horizon', type=int, default=12)
        parser.add_argument('--rc_calibration_size', type=int, default=256)
        parser.add_argument('--rc_probe_device', choices=['cpu', 'cuda'], default='cpu')
        parser.add_argument('--rc_clip_norm', type=float, default=0.0,
                            help='fixed clip norm; 0 uses p95 of initial client jobs')
        parser.add_argument('--rc_debt_window', type=int, default=200)
        parser.add_argument('--rc_refresh_interval', type=int, default=200)
        parser.add_argument('--rc_min_probes', type=int, default=6)
        parser.add_argument('--rc_head_steps', type=int, default=150)
        parser.add_argument('--rc_head_lr', type=float, default=0.05)
        parser.add_argument('--rc_controller_rule', choices=['lexicographic', 'scalarized'],
                            default='lexicographic')
        parser.add_argument('--rc_safety_budget', type=float, default=-1.0,
                            help='mean validation delay-harm budget; negative derives it from data')
        parser.add_argument('--rc_tradeoff', type=float, default=1.0,
                            help='influence gain minus this times harm for scalarized selection')
        parser.add_argument('--rc_delay_mode', choices=['fixed', 'uniform', 'lognormal'],
                            default='lognormal')
        parser.add_argument('--rc_delay_scale', type=float, default=1.0)
        parser.add_argument('--rc_delay_sigma', type=float, default=0.5)
        parser.add_argument('--rc_client_delays', type=str, default='',
                            help='optional comma-separated positive per-client delay multipliers')
        parser.add_argument('--rc_persist_update_tensors', action='store_true',
                            help='persist every nonzero production increment for offline replay')
        parser.add_argument('--rc_disable_audit', action='store_true')
        return parser.parse_args(extra_args)

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net, party2loaders, global_train_dl, test_dl):
        super().__init__(args, appr_args, logger, party_list_rounds,
                         party2nets, global_net, party2loaders,
                         global_train_dl, test_dl)
        if not (0.0 <= appr_args.rc_probe_rate <= 1.0):
            raise ValueError('--rc_probe_rate must lie in [0, 1]')
        self.q_values = tuple(sorted(set(
            int(value.strip()) for value in appr_args.rc_probe_q.split(',') if value.strip()
        )))
        if not self.q_values or min(self.q_values) <= 0:
            raise ValueError('--rc_probe_q must contain positive integers')
        if appr_args.rc_probe_horizon < max(self.q_values):
            raise ValueError('--rc_probe_horizon must be at least max(--rc_probe_q)')
        self.n_clients = len(self.party2nets)
        if self.n_clients <= 0:
            raise ValueError('ReplayCredit requires at least one registered client')

        self.server_step = 0
        self.arrival_id = 0
        self.virtual_time = 0.0
        self.job_serial = 0
        self.client_job_count = {client_id: 0 for client_id in self.party2nets}
        self.pending_jobs = []
        self.active_probes = []
        self.completed_probes = []
        self.decision_window = deque(maxlen=max(1, int(appr_args.rc_debt_window)))
        self.production_ledger = []
        self.controller = None
        self.controller_version = 0
        self.clip_norm = float(appr_args.rc_clip_norm)
        self.shadow_model = copy.deepcopy(global_net).to(appr_args.rc_probe_device)
        self.calibration_loader = self._make_calibration_loader()
        self._last_calibration_loss = self._calibration_loss(clone_state(global_net.state_dict()))
        self.client_delays = self._parse_client_delays(appr_args.rc_client_delays)

        self.audit_dir = os.path.join(args.logdir, 'replaycredit', args.log_file_name)
        self.audit_path = os.path.join(self.audit_dir, 'events.jsonl')
        self.update_dir = os.path.join(self.audit_dir, 'updates')
        if not appr_args.rc_disable_audit:
            mkdirs(self.audit_dir)
            if appr_args.rc_persist_update_tensors:
                mkdirs(self.update_dir)
        self._audit('configuration', {
            'feature_order': FEATURE_ORDER,
            'q_values': self.q_values,
            'probe_horizon': int(appr_args.rc_probe_horizon),
            'controller_rule': appr_args.rc_controller_rule,
            'n_clients': self.n_clients,
        })

    def _make_calibration_loader(self):
        # Use raw training examples (never the held-out test labels), but swap
        # in the deterministic evaluation transform so Dcal is an immutable
        # table rather than a fresh random crop/flip at every probe.
        dataset = copy.copy(self.global_train_dl.dataset)
        if hasattr(dataset, 'transform') and hasattr(self.test_dl.dataset, 'transform'):
            dataset.transform = self.test_dl.dataset.transform
        size = min(max(1, int(self.appr_args.rc_calibration_size)), len(dataset))
        generator = torch.Generator().manual_seed(int(self.args.init_seed) + 9187)
        indices = torch.randperm(len(dataset), generator=generator)[:size].tolist()
        subset = Subset(dataset, indices)
        return DataLoader(subset, batch_size=min(self.args.batch_size, size),
                          shuffle=False, num_workers=0)

    def _parse_client_delays(self, value):
        if not value:
            return [1.0] * self.n_clients
        delays = [float(item.strip()) for item in value.split(',') if item.strip()]
        if len(delays) != self.n_clients or min(delays) <= 0.0:
            raise ValueError('--rc_client_delays must contain one positive value per client')
        return delays

    def _audit(self, event_type, payload):
        if self.appr_args.rc_disable_audit:
            return
        record = {'event_type': event_type, 'server_step': self.server_step,
                  'arrival_id': self.arrival_id, 'payload': payload}
        with open(self.audit_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + '\n')

    def _counter_rng(self, namespace, *parts):
        key = '|'.join([str(self.args.init_seed), namespace] + [str(part) for part in parts])
        seed = int.from_bytes(hashlib.blake2b(key.encode('utf-8'), digest_size=8).digest(),
                              byteorder='little', signed=False)
        return random.Random(seed)

    def _sample_delay(self, client_id):
        job_index = self.client_job_count[client_id]
        rng = self._counter_rng('delay', client_id, job_index)
        mode = self.appr_args.rc_delay_mode
        if mode == 'fixed':
            random_factor = 1.0
        elif mode == 'uniform':
            random_factor = rng.uniform(0.5, 1.5)
        else:
            random_factor = rng.lognormvariate(0.0, float(self.appr_args.rc_delay_sigma))
        return (float(self.appr_args.rc_delay_scale) * self.client_delays[client_id]
                * max(random_factor, 1e-6))

    def _calibration_loss(self, state):
        self.shadow_model.load_state_dict(state)
        self.shadow_model.eval()
        criterion = nn.CrossEntropyLoss(reduction='sum')
        total_loss = 0.0
        total_count = 0
        device = torch.device(self.appr_args.rc_probe_device)
        with torch.no_grad():
            for data, target in self.calibration_loader:
                data = data.to(device)
                target = target.to(device=device, dtype=torch.long)
                output = self.shadow_model(data)
                if isinstance(output, tuple):
                    output = output[0]
                total_loss += float(criterion(output, target).item())
                total_count += int(target.numel())
        if total_count == 0:
            raise ValueError('ReplayCredit calibration set is empty')
        return total_loss / total_count

    def _train_job(self, client_id, source_state, source_version, start_time):
        net = self.party2nets[client_id]
        net.load_state_dict(source_state)
        self._local_training(client_id)
        trained_state = clone_state(net.state_dict())
        update = state_delta(trained_state, source_state)
        delay = self._sample_delay(client_id)
        self.client_job_count[client_id] += 1
        self.job_serial += 1
        heapq.heappush(self.pending_jobs, ClientJob(
            arrival_time=float(start_time) + delay,
            serial=self.job_serial,
            client_id=client_id,
            source_version=int(source_version),
            update=update,
        ))

    def _recent_share(self, client_id):
        _, share = influence_debt(self.decision_window, client_id, self.n_clients)
        return share

    def _build_features(self, source_version, clipped_norm, client_id):
        lag = max(self.server_step - int(source_version), 0)
        progress = min(float(self.arrival_id) / max(float(self.args.n_comm_round), 1.0), 1.0)
        return np.asarray([
            float(lag),
            math.log1p(max(float(clipped_norm), 0.0)),
            self._recent_share(client_id),
            progress,
            self._last_calibration_loss,
        ], dtype=np.float64)

    def _maybe_create_probe(self, client_id, features, update, update_digest):
        rng = self._counter_rng('probe', self.arrival_id)
        if rng.random() >= float(self.appr_args.rc_probe_rate):
            return
        q = rng.choice(self.q_values)
        current = clone_state(self.global_net.state_dict())
        immediate = apply_delta(current, update)
        current_loss = self._last_calibration_loss
        immediate_loss = self._calibration_loss(immediate)
        value = current_loss - immediate_loss
        probe = ReplayProbe(
            probe_id=len(self.active_probes) + len(self.completed_probes) + 1,
            focal_arrival_id=self.arrival_id,
            client_id=client_id,
            start_server_step=self.server_step,
            q=q,
            features=features.copy(),
            update=clone_state(update),
            update_hash=update_digest,
            omit_state=clone_state(current),
            immediate_state=immediate,
            delayed_state=clone_state(current),
            value=float(value),
            start_hash=state_hash(current),
        )
        self.active_probes.append(probe)
        self._audit('probe_started', {
            'probe_id': probe.probe_id,
            'focal_arrival_id': probe.focal_arrival_id,
            'client_id': client_id,
            'q': q,
            'features': features.tolist(),
            'update_hash': update_digest,
            'value': value,
        })

    def _predict(self, features):
        if self.controller is None:
            return 0.0, 0.0
        value_hat = float(self.controller['value_head'].predict(features)[0])
        harm_predictions = []
        for q_index, _ in enumerate(self.q_values):
            one_hot = np.zeros(len(self.q_values), dtype=np.float64)
            one_hot[q_index] = 1.0
            harm_features = np.concatenate([features, one_hot])
            harm_predictions.append(float(self.controller['harm_head'].predict(harm_features)[0]))
        return value_hat, float(np.mean(harm_predictions))

    def _allocation_decision(self, client_id, features, clipped_norm):
        debt, share = influence_debt(self.decision_window, client_id, self.n_clients)
        if self.controller is None:
            return {
                'mass': 0.0, 'reason': 'controller_unavailable', 'value_hat': 0.0,
                'harm_hat': 0.0, 'debt': debt, 'recent_share': share,
                'score': 0.0, 'harm_cap': None, 'radius_cap': None,
            }
        value_hat, harm_hat = self._predict(features)
        mass, reason, score, harm_cap, radius_cap = allocate_mass(
            value_hat=value_hat,
            harm_hat=harm_hat,
            debt=debt,
            update_norm=clipped_norm,
            debt_lambda=self.controller['debt_lambda'],
            harm_budget=self.controller['harm_budget'],
            radius=self.controller['radius'],
            max_mass=self.controller['max_mass'],
        )
        return {
            'mass': mass, 'reason': reason, 'value_hat': value_hat,
            'harm_hat': harm_hat, 'debt': debt, 'recent_share': share,
            'score': score,
            'harm_cap': None if math.isinf(harm_cap) else harm_cap,
            'radius_cap': None if math.isinf(radius_cap) else radius_cap,
        }

    def _advance_probes(self, production_increment):
        remaining = []
        horizon = int(self.appr_args.rc_probe_horizon)
        for probe in self.active_probes:
            if probe.focal_arrival_id == self.arrival_id:
                remaining.append(probe)
                continue
            probe.omit_state = apply_delta(probe.omit_state, production_increment)
            probe.immediate_state = apply_delta(probe.immediate_state, production_increment)
            probe.delayed_state = apply_delta(probe.delayed_state, production_increment)
            probe.cursor += 1
            if probe.cursor == probe.q:
                pre_loss = self._calibration_loss(probe.delayed_state)
                probe.delayed_state = apply_delta(probe.delayed_state, probe.update)
                post_loss = self._calibration_loss(probe.delayed_state)
                probe.delayed_value = pre_loss - post_loss
                probe.harm = probe.value - probe.delayed_value
                probe.q_snapshot_hash = state_hash(probe.delayed_state)
            if probe.cursor >= horizon:
                if probe.harm is None:
                    raise RuntimeError('probe reached its horizon without a q snapshot')
                probe.status = 'complete'
                self.completed_probes.append(probe)
                self._audit('probe_completed', {
                    'probe_id': probe.probe_id,
                    'focal_arrival_id': probe.focal_arrival_id,
                    'client_id': probe.client_id,
                    'q': probe.q,
                    'features': probe.features.tolist(),
                    'value': probe.value,
                    'delayed_value': probe.delayed_value,
                    'harm': probe.harm,
                    'cursor': probe.cursor,
                    'start_hash': probe.start_hash,
                    'q_snapshot_hash': probe.q_snapshot_hash,
                    'omit_end_hash': state_hash(probe.omit_state),
                    'immediate_end_hash': state_hash(probe.immediate_state),
                    'delayed_end_hash': state_hash(probe.delayed_state),
                    'status': probe.status,
                })
                # The completed scalar record is sufficient for head fitting;
                # exact production increments are optionally persisted by the
                # production ledger for later S9 offline replay.
                probe.update = None
                probe.omit_state = None
                probe.immediate_state = None
                probe.delayed_state = None
            else:
                remaining.append(probe)
        self.active_probes = remaining

    def _split_probes(self):
        train_indices = []
        validation_indices = []
        for q in self.q_values:
            indices = [index for index, probe in enumerate(self.completed_probes)
                       if probe.q == q]
            indices.sort(key=lambda index: self.completed_probes[index].focal_arrival_id)
            if len(indices) >= 2:
                n_validation = max(1, int(math.ceil(0.2 * len(indices))))
                validation_indices.extend(indices[-n_validation:])
                train_indices.extend(indices[:-n_validation])
            else:
                train_indices.extend(indices)
        if not validation_indices and len(train_indices) >= 2:
            validation_indices.append(train_indices.pop())
        return train_indices, validation_indices

    def _fit_head_grid(self, train_x, train_y, train_clients, train_lags,
                       validation_x, validation_y, validation_clients,
                       validation_lags):
        beta_grid = (0.0, 0.25, 0.5, 1.0, 2.0)
        gamma_grid = (0.0, 1e-4, 1e-3, 1e-2, 1e-1)
        best = None
        for beta in beta_grid:
            for gamma in gamma_grid:
                head = fit_linear_head(
                    train_x, train_y, train_clients, train_lags,
                    beta=beta, gamma=gamma,
                    steps=self.appr_args.rc_head_steps,
                    learning_rate=self.appr_args.rc_head_lr,
                )
                score = score_linear_head(
                    head, validation_x, validation_y,
                    validation_clients, validation_lags,
                )
                candidate = (score, gamma, beta, head)
                if best is None or candidate[:3] < best[:3]:
                    best = candidate
        return best[3], {'validation_score': best[0], 'gamma': best[1], 'beta': best[2]}

    def _select_controller(self, value_head, harm_head, probes):
        features = np.stack([probe.features for probe in probes])
        value_hat = np.asarray(value_head.predict(features), dtype=np.float64)
        harm_hat = []
        for probe in probes:
            q_index = self.q_values.index(probe.q)
            one_hot = np.zeros(len(self.q_values), dtype=np.float64)
            one_hot[q_index] = 1.0
            harm_hat.append(float(harm_head.predict(
                np.concatenate([probe.features, one_hot]))[0]))
        harm_hat = np.asarray(harm_hat, dtype=np.float64)
        true_value = np.asarray([probe.value for probe in probes], dtype=np.float64)
        true_harm = np.maximum(np.asarray([probe.harm for probe in probes], dtype=np.float64), 0.0)
        update_norm = np.expm1(np.maximum(features[:, 1], 0.0))
        debt = np.maximum(1.0 / self.n_clients - features[:, 2], 0.0)

        median_value = max(float(np.median(np.abs(value_hat))), 1e-8)
        lambdas = [multiplier * median_value / max(1.0 / self.n_clients, 1e-12)
                   for multiplier in (0.0, 0.5, 1.0, 2.0, 4.0)]
        positive_harm = true_harm[true_harm > 0.0]
        if len(positive_harm):
            harm_budgets = np.quantile(positive_harm, [0.5, 0.75, 0.9]).tolist()
        else:
            harm_budgets = [median_value, 2.0 * median_value, 4.0 * median_value]
        positive_norm = update_norm[update_norm > 0.0]
        if len(positive_norm):
            radii = np.quantile(positive_norm, [0.5, 0.75, 0.9]).tolist()
        else:
            radii = [1.0]

        candidates = []
        for debt_lambda in lambdas:
            for harm_budget in harm_budgets:
                for radius in radii:
                    for max_mass in (0.25, 0.5, 1.0):
                        masses = []
                        for index in range(len(probes)):
                            mass, _, _, _, _ = allocate_mass(
                                value_hat[index], harm_hat[index], debt[index],
                                update_norm[index], debt_lambda, harm_budget,
                                radius, max_mass,
                            )
                            masses.append(mass)
                        masses = np.asarray(masses, dtype=np.float64)
                        safety = float(np.mean(masses * true_harm))
                        influence = float(np.mean(masses * debt))
                        utility = float(np.mean(masses * np.maximum(true_value, 0.0)))
                        candidates.append({
                            'debt_lambda': float(debt_lambda),
                            'harm_budget': float(harm_budget),
                            'radius': float(radius),
                            'max_mass': float(max_mass),
                            'safety': safety,
                            'influence': influence,
                            'utility': utility,
                        })

        if self.appr_args.rc_controller_rule == 'scalarized':
            tradeoff = float(self.appr_args.rc_tradeoff)
            chosen = max(candidates, key=lambda item: (
                item['influence'] + item['utility'] - tradeoff * item['safety'],
                -item['safety'], -item['max_mass']))
            selection = {'rule': 'scalarized', 'tradeoff': tradeoff}
        else:
            budget = float(self.appr_args.rc_safety_budget)
            if budget < 0.0:
                budget = (0.25 * float(np.median(positive_harm))
                          if len(positive_harm) else 0.0)
            feasible = [item for item in candidates if item['safety'] <= budget + 1e-12]
            if not feasible:
                minimum = min(item['safety'] for item in candidates)
                feasible = [item for item in candidates if item['safety'] <= minimum + 1e-12]
            chosen = max(feasible, key=lambda item: (
                item['influence'], item['utility'], -item['safety'], -item['max_mass']))
            selection = {'rule': 'lexicographic', 'safety_budget': budget,
                         'n_feasible': len(feasible)}
        return chosen, selection

    def _refresh_controller(self):
        minimum = max(2, int(self.appr_args.rc_min_probes))
        if len(self.completed_probes) < minimum:
            self.logger.info('ReplayCredit controller refresh skipped: %d/%d complete probes',
                             len(self.completed_probes), minimum)
            return
        train_indices, validation_indices = self._split_probes()
        if not train_indices or not validation_indices:
            return
        train = [self.completed_probes[index] for index in train_indices]
        validation = [self.completed_probes[index] for index in validation_indices]

        train_x = np.stack([probe.features for probe in train])
        validation_x = np.stack([probe.features for probe in validation])
        train_clients = [probe.client_id for probe in train]
        validation_clients = [probe.client_id for probe in validation]
        train_lags = [probe.features[0] for probe in train]
        validation_lags = [probe.features[0] for probe in validation]

        value_head, value_summary = self._fit_head_grid(
            train_x, [probe.value for probe in train], train_clients, train_lags,
            validation_x, [probe.value for probe in validation],
            validation_clients, validation_lags,
        )

        def harm_design(probes):
            rows = []
            for probe in probes:
                one_hot = np.zeros(len(self.q_values), dtype=np.float64)
                one_hot[self.q_values.index(probe.q)] = 1.0
                rows.append(np.concatenate([probe.features, one_hot]))
            return np.stack(rows)

        harm_head, harm_summary = self._fit_head_grid(
            harm_design(train), [probe.harm for probe in train],
            train_clients, train_lags,
            harm_design(validation), [probe.harm for probe in validation],
            validation_clients, validation_lags,
        )
        selected, selection = self._select_controller(value_head, harm_head, validation)
        self.controller_version += 1
        self.controller = {
            'model_version': self.controller_version,
            'value_head': value_head,
            'harm_head': harm_head,
            'debt_lambda': selected['debt_lambda'],
            'harm_budget': selected['harm_budget'],
            'radius': selected['radius'],
            'max_mass': selected['max_mass'],
        }
        artifact = {
            'model_version': self.controller_version,
            'feature_order': FEATURE_ORDER,
            'q_values': self.q_values,
            'value_head': value_head.as_dict(),
            'harm_head': harm_head.as_dict(),
            'controller': {key: self.controller[key] for key in
                           ('debt_lambda', 'harm_budget', 'radius', 'max_mass')},
            'value_selection': value_summary,
            'harm_selection': harm_summary,
            'controller_selection': selection,
            'validation_metrics': {key: selected[key] for key in
                                   ('safety', 'influence', 'utility')},
            'training_probe_ids': [probe.probe_id for probe in train],
            'validation_probe_ids': [probe.probe_id for probe in validation],
        }
        self._audit('controller_published', artifact)
        self.logger.info('ReplayCredit controller v%d: lambda=%.6g B=%.6g rho=%.6g amax=%.3f',
                         self.controller_version, selected['debt_lambda'],
                         selected['harm_budget'], selected['radius'], selected['max_mass'])

    def _process_arrival(self, job):
        self.arrival_id += 1
        self.virtual_time = job.arrival_time
        clipped, raw_norm, clipped_norm = clip_delta(job.update, self.clip_norm)
        update_digest = state_hash(clipped)
        features = self._build_features(job.source_version, clipped_norm, job.client_id)
        self._maybe_create_probe(job.client_id, features, clipped, update_digest)
        decision = self._allocation_decision(job.client_id, features, clipped_norm)
        before_state = clone_state(self.global_net.state_dict())
        before_hash = state_hash(before_state)
        production_increment = scale_delta(clipped, decision['mass'])
        after_state = apply_delta(before_state, production_increment)
        self.global_net.load_state_dict(after_state)
        self.server_step += 1
        after_hash = state_hash(after_state)
        self._last_calibration_loss = self._calibration_loss(after_state)

        tensor_path = None
        if (self.appr_args.rc_persist_update_tensors and
                not self.appr_args.rc_disable_audit and decision['mass'] > 0.0):
            tensor_path = os.path.join(self.update_dir, 'step_%06d.pt' % self.server_step)
            torch.save(production_increment, tensor_path)
        ledger_row = {
            'server_step': self.server_step,
            'arrival_id': self.arrival_id,
            'client_id': job.client_id,
            'source_version': job.source_version,
            'target_version': self.server_step,
            'lag': int(features[0]),
            'virtual_arrival_time': self.virtual_time,
            'raw_norm': raw_norm,
            'clipped_norm': clipped_norm,
            'update_hash': update_digest,
            'mass': decision['mass'],
            'zero_increment': decision['mass'] == 0.0,
            'before_hash': before_hash,
            'after_hash': after_hash,
            'tensor_path': tensor_path,
            'decision': decision,
            'features': features.tolist(),
            'controller_version': 0 if self.controller is None else self.controller_version,
        }
        self.production_ledger.append(ledger_row)
        self.decision_window.append({'arrival_id': self.arrival_id,
                                     'client_id': job.client_id,
                                     'mass': decision['mass']})
        self._audit('production_commit', ledger_row)
        self._advance_probes(production_increment)

        refresh_interval = max(1, int(self.appr_args.rc_refresh_interval))
        if self.arrival_id % refresh_interval == 0:
            self._refresh_controller()

        self.logger.info(
            'ReplayCredit arrival=%d client=%d source=%d lag=%d mass=%.6g '
            'Vhat=%.6g Zhat=%.6g debt=%.6g reason=%s active_probes=%d complete=%d',
            self.arrival_id, job.client_id, job.source_version, int(features[0]),
            decision['mass'], decision['value_hat'], decision['harm_hat'],
            decision['debt'], decision['reason'], len(self.active_probes),
            len(self.completed_probes))

    def _evaluate_and_checkpoint(self, arrival_index):
        eval_interval = max(1, int(getattr(self.args, 'eval_interval', 1)))
        do_eval = (arrival_index == 1 or arrival_index % eval_interval == 0 or
                   arrival_index == self.args.n_comm_round)
        if do_eval:
            self.global_net.cuda()
            train_acc, train_loss = compute_accuracy(self.global_net, self.global_train_dl)
            test_acc, test_loss = compute_accuracy(self.global_net, self.test_dl)
            self.global_net.to('cpu')
            self.logger.info('>> Global Model Train accuracy: %f', train_acc)
            self.logger.info('>> Global Model Test accuracy: %f', test_acc)
            self.logger.info('>> Global Model Train loss: %f', train_loss)
            self.logger.info('>> Global Model Test loss: %f', test_loss)
            if (arrival_index % self.args.print_interval == 0 or
                    arrival_index == self.args.n_comm_round):
                print('arrival: ', arrival_index)
                print('>> Global Model Train accuracy: %f' % train_acc)
                print('>> Global Model Test accuracy: %f' % test_acc)
        if arrival_index % self.args.save_interval == 0:
            torch.save(self.global_net.state_dict(), os.path.join(
                self.args.ckptdir, self.args.approach,
                'globalmodel_' + self.args.log_file_name + '.pth'))
            torch.save(self.party2nets[0].state_dict(), os.path.join(
                self.args.ckptdir, self.args.approach,
                'localmodel0_' + self.args.log_file_name + '.pth'))

    def run_fed(self):
        """Run ``n_comm_round`` asynchronous arrival events."""
        initial_state = clone_state(self.global_net.state_dict())
        for client_id in sorted(self.party2nets):
            self._train_job(client_id, initial_state, source_version=0, start_time=0.0)

        if self.clip_norm <= 0.0:
            initial_norms = [state_norm(job.update) for job in self.pending_jobs]
            self.clip_norm = max(float(np.percentile(initial_norms, 95)), 1e-12)
        self._audit('clip_norm_fixed', {'clip_norm': self.clip_norm,
                                        'source': 'configured' if self.appr_args.rc_clip_norm > 0
                                        else 'initial_jobs_p95'})
        self.logger.info('ReplayCredit fixed update clip norm C=%.6g', self.clip_norm)

        arrival_times = []
        for arrival_index in range(1, self.args.n_comm_round + 1):
            start = time.perf_counter()
            job = heapq.heappop(self.pending_jobs)
            self._process_arrival(job)
            self._evaluate_and_checkpoint(arrival_index)
            source_state = clone_state(self.global_net.state_dict())
            self._train_job(job.client_id, source_state, self.server_step,
                            start_time=self.virtual_time)
            if getattr(self.args, 'measure_time', False):
                elapsed = time.perf_counter() - start
                arrival_times.append(elapsed)
                self.logger.info('Asynchronous arrival %d wall time: %.4f seconds',
                                 arrival_index, elapsed)

        if getattr(self.args, 'measure_time', False) and arrival_times:
            mean = float(np.mean(arrival_times))
            std = float(np.std(arrival_times))
            self.logger.info('Average asynchronous arrival time: %.4f +/- %.4f seconds',
                             mean, std)
            print('Average asynchronous arrival time: %.4f +/- %.4f seconds' % (mean, std))
        self._audit('run_completed', {
            'arrivals': self.arrival_id,
            'server_steps': self.server_step,
            'completed_probes': len(self.completed_probes),
            'active_probes': len(self.active_probes),
            'controller_version': self.controller_version,
        })
