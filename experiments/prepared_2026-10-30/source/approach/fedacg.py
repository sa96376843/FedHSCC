"""FedACG: absent-client loss-response guarded aggregation.

FedACG only aggregates fresh updates.  A participating client evaluates a
fixed local probe at the broadcast model and uploads a fixed-coordinate sketch
of its validation gradient.  The server retains these response capsules and
uses still-calibrated capsules from absent clients to reweight the current
clients inside their update convex hull.

The implementation deliberately exposes the mechanism diagnostics.  A guard
is not activated until its response drift has at least ``acg_min_calibrations``
observations, and every round writes the chosen weights, predicted risks, and
fallback reason to a JSONL audit file.
"""

import json
import math
import os
import time
from argparse import ArgumentParser
from dataclasses import dataclass, field

import torch
import torch.nn as nn

from .fedavg import FedAvg


def project_simplex(vector):
    """Euclidean projection onto {x >= 0, sum(x) = 1}."""
    vector = torch.as_tensor(vector)
    if vector.ndim != 1 or vector.numel() == 0:
        raise ValueError('simplex projection expects a non-empty vector')
    ordered, _ = torch.sort(vector, descending=True)
    cssv = torch.cumsum(ordered, dim=0) - 1.0
    indices = torch.arange(
        1, vector.numel() + 1, dtype=vector.dtype, device=vector.device
    )
    support = ordered - cssv / indices > 0
    rho = int(torch.nonzero(support, as_tuple=False)[-1].item())
    theta = cssv[rho] / float(rho + 1)
    return torch.clamp(vector - theta, min=0.0)


class FixedProjector:
    """Stateless fixed CountSketch, Rademacher projection, or full oracle."""

    def __init__(self, dimension, sketch_dim=128, seed=0,
                 mode='countsketch', chunk_size=262144):
        self.dimension = int(dimension)
        self.mode = str(mode)
        self.sketch_dim = (
            self.dimension if self.mode == 'oracle' else int(sketch_dim)
        )
        self.seed = int(seed)
        self.chunk_size = max(1024, int(chunk_size))
        if self.dimension <= 0 or self.sketch_dim <= 0:
            raise ValueError('projection dimensions must be positive')
        if self.mode not in {'countsketch', 'rademacher', 'oracle'}:
            raise ValueError('unknown FedACG projection: %s' % self.mode)

    def project(self, vector):
        vector = torch.as_tensor(vector).detach().reshape(-1).to(
            device='cpu', dtype=torch.float32
        )
        if vector.numel() != self.dimension:
            raise ValueError(
                'projection dimension mismatch: expected %d, got %d' %
                (self.dimension, vector.numel())
            )
        if self.mode == 'oracle':
            return vector.clone()
        if self.mode == 'rademacher':
            output = torch.empty(self.sketch_dim, dtype=torch.float32)
            scale = 1.0 / math.sqrt(float(self.sketch_dim))
            for row in range(self.sketch_dim):
                generator = torch.Generator(device='cpu')
                generator.manual_seed(
                    (self.seed + 104729 * (row + 1)) % (2 ** 63 - 1)
                )
                total = 0.0
                for start in range(0, self.dimension, self.chunk_size):
                    end = min(start + self.chunk_size, self.dimension)
                    signs = torch.randint(
                        0, 2, (end - start,), generator=generator,
                        dtype=torch.int8
                    ).to(torch.float32).mul_(2.0).sub_(1.0)
                    total += float(torch.dot(vector[start:end], signs).item())
                output[row] = total * scale
            return output

        # Two deterministic universal hashes avoid storing an O(d) projection
        # matrix.  CountSketch has one signed non-zero per input coordinate.
        output = torch.zeros(self.sketch_dim, dtype=torch.float32)
        prime = 2147483647
        bucket_bias = (self.seed * 48271 + 1) % prime
        sign_bias = (self.seed * 69621 + 7) % prime
        for start in range(0, self.dimension, self.chunk_size):
            end = min(start + self.chunk_size, self.dimension)
            index = torch.arange(start, end, dtype=torch.int64)
            buckets = (
                (index * 1103515245 + bucket_bias) % prime
            ) % self.sketch_dim
            parity = (
                (index * 214013 + sign_bias) % prime
            ) % 2
            signs = parity.to(torch.float32).mul_(2.0).sub_(1.0)
            output.index_add_(0, buckets, vector[start:end] * signs)
        return output


@dataclass
class ResponseCapsule:
    sketch: torch.Tensor
    loss: float
    round_index: int
    path_position: float
    position_sketch: torch.Tensor
    sample_count: int
    drift_rates: list = field(default_factory=list)
    residual_rates: list = field(default_factory=list)

    def as_dict(self):
        return {
            'sketch': self.sketch.detach().cpu(),
            'loss': float(self.loss),
            'round_index': int(self.round_index),
            'path_position': float(self.path_position),
            'position_sketch': self.position_sketch.detach().cpu(),
            'sample_count': int(self.sample_count),
            'drift_rates': [float(value) for value in self.drift_rates],
            'residual_rates': [float(value) for value in self.residual_rates],
        }

    @classmethod
    def from_dict(cls, payload):
        return cls(
            sketch=payload['sketch'].detach().cpu(),
            loss=float(payload['loss']),
            round_index=int(payload['round_index']),
            path_position=float(payload['path_position']),
            position_sketch=payload['position_sketch'].detach().cpu(),
            sample_count=int(payload['sample_count']),
            drift_rates=list(payload.get('drift_rates', [])),
            residual_rates=list(payload.get('residual_rates', [])),
        )


def _quantile(values, quantile, default=0.0):
    if not values:
        return float(default)
    tensor = torch.tensor(values, dtype=torch.float64)
    return float(torch.quantile(tensor, float(quantile)).item())


def solve_guard_weights(updates, update_sketches, fedavg_weights, guards,
                        active_responses=None, server_lr=1.0, gamma=10.0,
                        active_gamma=10.0, active_tolerance=0.0,
                        steps=200, learning_rate=0.05):
    """Solve FedACG's small convex soft-guard problem by projected Adam.

    ``updates`` is K x d, ``update_sketches`` is K x m, and each guard is a
    dictionary containing ``sketch``, ``rho``, ``projection_error``,
    ``residual_rate``, ``budget``, and ``weight``.
    """
    updates = torch.as_tensor(updates, dtype=torch.float64)
    sketches = torch.as_tensor(update_sketches, dtype=torch.float64)
    baseline = project_simplex(
        torch.as_tensor(fedavg_weights, dtype=torch.float64)
    )
    if updates.ndim != 2 or sketches.ndim != 2:
        raise ValueError('FedACG updates and sketches must be matrices')
    if updates.shape[0] != sketches.shape[0] or updates.shape[0] != baseline.numel():
        raise ValueError('FedACG active-client dimensions do not match')
    if not guards:
        return baseline, {
            'objective': 0.0,
            'risks': [],
            'active_excess': 0.0,
            'iterations': 0,
        }

    gram = updates.mm(updates.t())
    sketch_gram = sketches.mm(sketches.t())
    parameter = baseline.clone().requires_grad_(True)
    active_responses_tensor = (
        None if active_responses is None
        else torch.as_tensor(active_responses, dtype=torch.float64)
    )

    def terms(alpha):
        displacement = alpha - baseline
        proximity = displacement.dot(gram.mv(displacement))
        z = sketches.t().mv(alpha)
        z_norm = torch.linalg.vector_norm(z)
        update_norm_sq = torch.clamp(alpha.dot(gram.mv(alpha)), min=0.0)
        risks = []
        slack_penalty = alpha.new_tensor(0.0)
        for guard in guards:
            response = torch.as_tensor(
                guard['sketch'], dtype=torch.float64
            )
            uncertainty = (
                float(guard.get('rho', 0.0)) +
                float(guard.get('projection_error', 0.0)) *
                float(torch.linalg.vector_norm(response).item())
            ) * z_norm
            risk = float(server_lr) * (response.dot(z) + uncertainty)
            risk = risk + (
                float(guard.get('residual_rate', 0.0)) *
                float(server_lr) ** 2 * update_norm_sq
            )
            risks.append(risk)
            slack_penalty = slack_penalty + (
                float(guard.get('weight', 1.0)) *
                torch.relu(risk - float(guard.get('budget', 0.0)))
            )

        active_excess = alpha.new_tensor(0.0)
        if active_responses_tensor is not None:
            active_gradient = baseline.matmul(active_responses_tensor)
            active_risk = float(server_lr) * active_gradient.dot(z)
            baseline_z = sketches.t().mv(baseline)
            baseline_risk = float(server_lr) * active_gradient.dot(baseline_z)
            active_excess = torch.relu(
                active_risk - baseline_risk - float(active_tolerance)
            )
        objective = (
            proximity + float(gamma) * slack_penalty +
            float(active_gamma) * active_excess
        )
        return objective, risks, active_excess

    best_alpha = baseline.clone()
    best_value = float(terms(baseline)[0].item())
    completed_steps = 0
    for step in range(max(1, int(steps))):
        if parameter.grad is not None:
            parameter.grad.zero_()
        objective, _, _ = terms(parameter)
        if not torch.isfinite(objective):
            break
        objective.backward()
        with torch.no_grad():
            gradient = parameter.grad
            gradient_norm = float(torch.linalg.vector_norm(gradient).item())
            step_size = float(learning_rate) / math.sqrt(float(step + 1))
            parameter.copy_(project_simplex(
                parameter - step_size * gradient / max(1.0, gradient_norm)
            ))
            value = float(terms(parameter)[0].item())
            if value < best_value:
                best_value = value
                best_alpha = parameter.detach().clone()
        completed_steps = step + 1

    objective, risks, active_excess = terms(best_alpha)
    return best_alpha, {
        'objective': float(objective.item()),
        'risks': [float(value.item()) for value in risks],
        'active_excess': float(active_excess.item()),
        'iterations': completed_steps,
        'sketch_gram_trace': float(torch.trace(sketch_gram).item()),
    }


class FedACG(FedAvg):
    """Federated Absent-Client Guard."""

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser(add_help=False)
        parser.add_argument('--acg_projection', type=str, default='countsketch',
                            choices=['countsketch', 'rademacher', 'oracle'])
        parser.add_argument('--acg_sketch_dim', type=int, default=128)
        parser.add_argument('--acg_projection_seed', type=int, default=20260731)
        parser.add_argument('--acg_probe_batch_size', type=int, default=64)
        parser.add_argument('--acg_server_lr', type=float, default=1.0)
        parser.add_argument('--acg_guard_gamma', type=float, default=10.0)
        parser.add_argument('--acg_active_gamma', type=float, default=10.0)
        parser.add_argument('--acg_active_tolerance', type=float, default=0.0)
        parser.add_argument('--acg_guard_budget', type=float, default=0.0)
        parser.add_argument('--acg_projection_error', type=float, default=0.0)
        parser.add_argument('--acg_drift_quantile', type=float, default=0.9)
        parser.add_argument('--acg_residual_quantile', type=float, default=0.9)
        parser.add_argument('--acg_min_calibrations', type=int, default=1)
        parser.add_argument('--acg_max_age', type=int, default=50)
        parser.add_argument('--acg_max_path', type=float, default=0.0,
                            help='maximum calibrated model path; 0 disables')
        parser.add_argument('--acg_history_size', type=int, default=32)
        parser.add_argument('--acg_solver_steps', type=int, default=200)
        parser.add_argument('--acg_solver_lr', type=float, default=0.05)
        parser.add_argument('--acg_audit_output', type=str, default=None)
        acg_args, remaining = parser.parse_known_args(extra_args)
        base_args = FedAvg.extra_parser(remaining)
        for name, value in vars(acg_args).items():
            setattr(base_args, name, value)
        return base_args

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super().__init__(
            args, appr_args, logger, party_list_rounds, party2nets, global_net,
            party2loaders, global_train_dl, test_dl
        )
        self.parameter_names = [
            name for name, parameter in self.global_net.named_parameters()
            if parameter.requires_grad and name not in self.bn_state_keys
        ]
        dimension = sum(
            parameter.numel() for name, parameter
            in self.global_net.named_parameters()
            if name in self.parameter_names
        )
        self.projector = FixedProjector(
            dimension=dimension,
            sketch_dim=self.appr_args.acg_sketch_dim,
            seed=self.appr_args.acg_projection_seed,
            mode=self.appr_args.acg_projection,
        )
        self.response_batches = {}
        self.round_responses = {}
        self.capsules = {}
        self.path_position = 0.0
        self.position_sketch = torch.zeros(
            self.projector.sketch_dim, dtype=torch.float32
        )
        self.current_round = 0
        self.last_guard_diagnostics = None
        self.audit_output = (
            self.appr_args.acg_audit_output or os.path.join(
                self.args.logdir,
                'fedacg_audit_%s.jsonl' % self.args.log_file_name,
            )
        )
        if self.resume_payload is not None:
            self._restore_acg_state(self.resume_payload.get('fedacg_state'))
        self.logger.info(
            'FedACG config: projection=%s sketch_dim=%d gamma=%.6f '
            'active_gamma=%.6f min_calibrations=%d max_age=%d' %
            (
                self.projector.mode, self.projector.sketch_dim,
                float(self.appr_args.acg_guard_gamma),
                float(self.appr_args.acg_active_gamma),
                int(self.appr_args.acg_min_calibrations),
                int(self.appr_args.acg_max_age),
            )
        )

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature.update({
            'acg_projection': str(self.appr_args.acg_projection),
            'acg_sketch_dim': int(self.appr_args.acg_sketch_dim),
            'acg_projection_seed': int(self.appr_args.acg_projection_seed),
        })
        return signature

    def _serialize_acg_state(self):
        return {
            'capsules': {
                int(client_id): capsule.as_dict()
                for client_id, capsule in self.capsules.items()
            },
            'path_position': float(self.path_position),
            'position_sketch': self.position_sketch.detach().cpu(),
        }

    def _restore_acg_state(self, payload):
        if payload is None:
            if self.start_comm_round > 0:
                raise ValueError(
                    'FedACG resume checkpoint lacks response-memory state'
                )
            return
        self.capsules = {
            int(client_id): ResponseCapsule.from_dict(capsule)
            for client_id, capsule in payload.get('capsules', {}).items()
        }
        self.path_position = float(payload.get('path_position', 0.0))
        self.position_sketch = payload.get(
            'position_sketch', self.position_sketch
        ).detach().cpu()

    def _save_resume_checkpoint(self, next_round):
        super()._save_resume_checkpoint(next_round)
        interval = max(1, int(self.appr_args.checkpoint_interval))
        if (
            next_round % interval != 0 and
            next_round != self.args.n_comm_round
        ):
            return
        payload = self._load_checkpoint(self.resume_path)
        payload['fedacg_state'] = self._serialize_acg_state()
        temporary_path = self.resume_path + '.acg.tmp'
        torch.save(payload, temporary_path)
        os.replace(temporary_path, self.resume_path)

    def _parameter_vector(self, net):
        named = dict(net.named_parameters())
        return torch.cat([
            named[name].detach().reshape(-1).to(
                device='cpu', dtype=torch.float32
            )
            for name in self.parameter_names
        ])

    def _probe_batch(self, party_id):
        if party_id not in self.response_batches:
            x, target = next(iter(self.party2loaders[party_id]))
            limit = max(1, int(self.appr_args.acg_probe_batch_size))
            self.response_batches[party_id] = (
                x[:limit].detach().cpu().clone(),
                target[:limit].detach().cpu().clone().long(),
            )
        return self.response_batches[party_id]

    def _validation_response(self, net, party_id):
        was_training = net.training
        net.to(self.train_device)
        net.eval()
        x, target = self._probe_batch(party_id)
        x = x.to(self.train_device)
        target = target.to(self.train_device)
        named = dict(net.named_parameters())
        parameters = [named[name] for name in self.parameter_names]
        net.zero_grad(set_to_none=True)
        logits = net(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        loss = nn.functional.cross_entropy(logits, target)
        gradients = torch.autograd.grad(
            loss, parameters, allow_unused=True
        )
        flat = torch.cat([
            (
                torch.zeros_like(parameter).reshape(-1)
                if gradient is None else gradient.detach().reshape(-1)
            ).to(device='cpu', dtype=torch.float32)
            for parameter, gradient in zip(parameters, gradients)
        ])
        sketch = self.projector.project(flat)
        net.zero_grad(set_to_none=True)
        if was_training:
            net.train()
        if not self.keep_models_on_train_device:
            net.to('cpu')
        return {
            'sketch': sketch,
            'loss': float(loss.detach().item()),
            'sample_count': int(target.numel()),
            'gradient_norm': float(torch.linalg.vector_norm(flat).item()),
        }

    def _refresh_capsule(self, party_id, response):
        previous = self.capsules.get(party_id)
        drift_rates = [] if previous is None else list(previous.drift_rates)
        residual_rates = (
            [] if previous is None else list(previous.residual_rates)
        )
        if previous is not None:
            distance = self.path_position - previous.path_position
            if distance > 1e-12:
                drift = float(torch.linalg.vector_norm(
                    response['sketch'] - previous.sketch
                ).item()) / distance
                displacement = (
                    self.position_sketch - previous.position_sketch
                )
                prediction = float(
                    torch.dot(previous.sketch, displacement).item()
                )
                actual = float(response['loss']) - previous.loss
                residual = abs(actual - prediction) / max(
                    distance * distance, 1e-12
                )
                drift_rates.append(drift)
                residual_rates.append(residual)
        history_size = max(1, int(self.appr_args.acg_history_size))
        self.capsules[party_id] = ResponseCapsule(
            sketch=response['sketch'].detach().cpu().clone(),
            loss=float(response['loss']),
            round_index=int(self.current_round),
            path_position=float(self.path_position),
            position_sketch=self.position_sketch.detach().cpu().clone(),
            sample_count=int(response['sample_count']),
            drift_rates=drift_rates[-history_size:],
            residual_rates=residual_rates[-history_size:],
        )

    def _eligible_guards(self, active_clients):
        guards = []
        metadata = []
        minimum = max(0, int(self.appr_args.acg_min_calibrations))
        quantile = float(self.appr_args.acg_drift_quantile)
        residual_quantile = float(self.appr_args.acg_residual_quantile)
        max_age = max(0, int(self.appr_args.acg_max_age))
        max_path = float(self.appr_args.acg_max_path)
        for client_id, capsule in sorted(self.capsules.items()):
            if client_id in active_clients:
                continue
            age = int(self.current_round - capsule.round_index)
            distance = float(self.path_position - capsule.path_position)
            if max_age > 0 and age > max_age:
                continue
            if max_path > 0.0 and distance > max_path:
                continue
            if len(capsule.drift_rates) < minimum:
                continue
            drift_rate = _quantile(capsule.drift_rates, quantile)
            residual_rate = _quantile(
                capsule.residual_rates, residual_quantile
            )
            guards.append({
                'sketch': capsule.sketch,
                'rho': drift_rate * distance,
                'projection_error': float(
                    self.appr_args.acg_projection_error
                ),
                'residual_rate': residual_rate,
                'budget': float(self.appr_args.acg_guard_budget),
                'weight': float(capsule.sample_count),
            })
            metadata.append({
                'client_id': int(client_id),
                'age': age,
                'path_distance': distance,
                'drift_rate': drift_rate,
                'residual_rate': residual_rate,
            })
        if guards:
            total = sum(guard['weight'] for guard in guards)
            for guard in guards:
                guard['weight'] /= max(total, 1.0)
        return guards, metadata

    def _audit(self, payload):
        payload = dict(payload)
        payload['round'] = int(self.current_round)
        os.makedirs(
            os.path.dirname(os.path.abspath(self.audit_output)),
            exist_ok=True
        )
        with open(self.audit_output, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(payload, sort_keys=True) + '\n')

    def local_training(self, comm_round):
        self.current_round = int(comm_round)
        self.round_responses = {}
        active = self.party_list_rounds[comm_round]
        nets_this_round = {client_id: self.party2nets[client_id]
                           for client_id in active}
        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            if self.keep_models_on_train_device:
                net.to(self.train_device)
            if self.fedbn:
                local_state = net.state_dict()
                for key in local_state:
                    if key not in self.bn_state_keys:
                        local_state[key] = global_w[key]
                net.load_state_dict(local_state)
            else:
                net.load_state_dict(global_w)

        total = len(nets_this_round)
        for index, (party_id, net) in enumerate(nets_this_round.items()):
            response = self._validation_response(net, party_id)
            self.round_responses[party_id] = response
            self._refresh_capsule(party_id, response)
            client_start = time.perf_counter()
            self._local_training(party_id)
            interval = self.appr_args.progress_interval
            if interval > 0 and (
                (index + 1) % interval == 0 or index + 1 == total
            ):
                print(
                    '[progress] round %d FedACG local training %d/%d '
                    '(last %.1fs)' %
                    (comm_round + 1, index + 1, total,
                     time.perf_counter() - client_start),
                    flush=True,
                )
        return nets_this_round

    def global_aggregation(self, nets_this_round):
        client_ids = list(nets_this_round)
        fedavg_map = self._fedavg_weights(nets_this_round)
        baseline = torch.tensor(
            [fedavg_map[client_id] for client_id in client_ids],
            dtype=torch.float64,
        )
        global_vector = self._parameter_vector(self.global_net)
        updates = torch.stack([
            self._parameter_vector(nets_this_round[client_id]) - global_vector
            for client_id in client_ids
        ])
        update_sketches = torch.stack([
            self.projector.project(update) for update in updates
        ])
        active_responses = torch.stack([
            self.round_responses[client_id]['sketch']
            for client_id in client_ids
        ])
        guards, guard_metadata = self._eligible_guards(set(client_ids))
        weights, diagnostics = solve_guard_weights(
            updates=updates,
            update_sketches=update_sketches,
            fedavg_weights=baseline,
            guards=guards,
            active_responses=active_responses,
            server_lr=float(self.appr_args.acg_server_lr),
            gamma=float(self.appr_args.acg_guard_gamma),
            active_gamma=float(self.appr_args.acg_active_gamma),
            active_tolerance=float(self.appr_args.acg_active_tolerance),
            steps=int(self.appr_args.acg_solver_steps),
            learning_rate=float(self.appr_args.acg_solver_lr),
        )
        old_state = {
            key: value.detach().clone()
            for key, value in self.global_net.state_dict().items()
        }
        next_state = self._weighted_model_average(
            nets_this_round, weights.tolist()
        )
        server_lr = float(self.appr_args.acg_server_lr)
        for key, old_value in old_state.items():
            if self.fedbn and key in self.bn_state_keys:
                next_state[key] = old_value
            elif torch.is_floating_point(old_value) and server_lr != 1.0:
                next_state[key] = old_value + server_lr * (
                    next_state[key].to(old_value.device) - old_value
                )
        self.global_net.load_state_dict(next_state)

        chosen_update = weights.to(updates.dtype).matmul(updates)
        chosen_update = chosen_update * server_lr
        chosen_sketch = self.projector.project(chosen_update)
        update_norm = float(torch.linalg.vector_norm(chosen_update).item())
        self.path_position += update_norm
        self.position_sketch = self.position_sketch + chosen_sketch

        diagnostics.update({
            'record_type': 'round_aggregation',
            'active_clients': [int(value) for value in client_ids],
            'fedavg_weights': [float(value) for value in baseline.tolist()],
            'fedacg_weights': [float(value) for value in weights.tolist()],
            'guard_clients': guard_metadata,
            'guard_count': len(guards),
            'update_norm': update_norm,
            'path_position': float(self.path_position),
            'response_gradient_norms': {
                str(client_id): float(
                    self.round_responses[client_id]['gradient_norm']
                )
                for client_id in client_ids
            },
        })
        self.last_guard_diagnostics = diagnostics
        self._audit(diagnostics)
        self.logger.info(
            'FedACG round=%d guards=%d weights=%s update_norm=%.6f '
            'active_excess=%.6f' %
            (
                self.current_round, len(guards),
                ','.join('%.6f' % value for value in weights.tolist()),
                update_norm, diagnostics['active_excess'],
            )
        )
