"""Task-aligned, collapse-aware HSCC for heterogeneous federated learning.

The diagnostic mode intentionally reproduces the original penultimate-layer
FedHSCC update while measuring task/HSCC gradient alignment at the last
MobileNetV2 block and at the penultimate representation.  The other modes are
kept behind explicit flags so the diagnostic gate can be evaluated before the
new optimization rule is credited with any gain.
"""

import json
import os
from collections import defaultdict

import torch

from .fedavg import FedAvg


def pool_representation(features):
    """Convert an N x C x ... activation to the N x C form used by HSCC."""
    if features.ndim < 2:
        raise ValueError('a monitored representation must have at least 2 dimensions')
    if features.ndim == 2:
        return features
    return features.flatten(start_dim=2).mean(dim=2)


def effective_rank_statistics(features, normalizer='batch', eps=1e-12):
    """Compute Renyi-2 effective rank and a normalized collapse risk.

    The N x N sample Gram matrix is much cheaper than materializing a
    320/1280-channel covariance.  The default rank ceiling corrects for the
    mini-batch rank limit; ``ambient`` implements the literal 1-erank/d
    definition from the research proposal.
    """
    representation = pool_representation(features).detach()
    sample_count, channels = representation.shape
    if sample_count <= 1 or channels <= 1:
        return {
            'effective_rank': 1.0,
            'rank_ceiling': 1.0,
            'collapse_risk': 0.0,
            'channels': int(channels),
            'samples': int(sample_count),
        }

    centered = representation - representation.mean(dim=0, keepdim=True)
    gram = centered.matmul(centered.t()) / float(sample_count - 1)
    # Renyi-2 effective rank, (tr Sigma)^2 / ||Sigma||_F^2, avoids an
    # eigendecomposition and matches the stable spectral diagnostic already
    # used elsewhere in this repository.
    trace = torch.diagonal(gram).sum()
    frobenius_squared = (gram * gram).sum()
    if (not torch.isfinite(trace) or not torch.isfinite(frobenius_squared) or
            float(frobenius_squared.item()) <= eps):
        effective_rank = 1.0
    else:
        effective_rank = float(((trace * trace) /
                                frobenius_squared.clamp_min(eps)).item())

    if normalizer == 'batch':
        rank_ceiling = float(min(channels, sample_count - 1))
    elif normalizer == 'ambient':
        rank_ceiling = float(channels)
    else:
        raise ValueError('unknown effective-rank normalizer: %s' % normalizer)
    risk = 1.0 - effective_rank / max(rank_ceiling, 1.0)
    return {
        'effective_rank': effective_rank,
        'rank_ceiling': rank_ceiling,
        'collapse_risk': min(1.0, max(0.0, risk)),
        'channels': int(channels),
        'samples': int(sample_count),
    }


def _gradient_geometry(task_grads, auxiliary_grads, eps=1e-12):
    common = [
        (task_grad, auxiliary_grad)
        for task_grad, auxiliary_grad in zip(task_grads, auxiliary_grads)
        if task_grad is not None and auxiliary_grad is not None
    ]
    if not common:
        return {
            'dot': 0.0,
            'task_norm': 0.0,
            'aux_norm': 0.0,
            'cosine': 0.0,
            'conflict': False,
            'projected_grads': auxiliary_grads,
            'post_projection_dot': 0.0,
        }

    dot_tensor = sum((task * auxiliary).sum() for task, auxiliary in common)
    task_sq = sum((task * task).sum() for task, _ in common)
    auxiliary_sq = sum((auxiliary * auxiliary).sum() for _, auxiliary in common)
    task_norm_tensor = task_sq.clamp_min(0.0).sqrt()
    auxiliary_norm_tensor = auxiliary_sq.clamp_min(0.0).sqrt()
    cosine_tensor = dot_tensor / (task_norm_tensor * auxiliary_norm_tensor + eps)
    conflict = bool(dot_tensor.detach().item() < 0.0)

    if conflict:
        coefficient = dot_tensor / (task_sq + eps)
        projected = tuple(
            None if auxiliary is None else (
                auxiliary - coefficient * task
                if task is not None else auxiliary
            )
            for task, auxiliary in zip(task_grads, auxiliary_grads)
        )
    else:
        projected = auxiliary_grads

    post_dot = sum(
        (task * auxiliary).sum()
        for task, auxiliary in zip(task_grads, projected)
        if task is not None and auxiliary is not None
    )
    return {
        'dot': float(dot_tensor.detach().item()),
        'task_norm': float(task_norm_tensor.detach().item()),
        'aux_norm': float(auxiliary_norm_tensor.detach().item()),
        'cosine': float(cosine_tensor.detach().clamp(-1.0, 1.0).item()),
        'conflict': conflict,
        'projected_grads': projected,
        'post_projection_dot': float(post_dot.detach().item()),
    }


def task_aligned_gradient_step(parameters, optimizer, task_loss, layer_losses,
                               layer_risks, applied_layers, mode='full',
                               base_lambda=1.0, lambda_min=0.0,
                               lambda_max=10.0, gate_floor=0.0,
                               gate_power=1.0, eps=1e-12):
    """Apply one task-priority update and return per-layer diagnostics."""
    if mode not in {'diagnose', 'fixed', 'gate', 'project', 'full'}:
        raise ValueError('unsupported FedTAC-HSCC mode: %s' % mode)
    parameters = list(parameters)
    monitor_names = list(layer_losses)
    missing = set(applied_layers) - set(monitor_names)
    if missing:
        raise ValueError('applied TAC layers were not monitored: %s' % sorted(missing))

    task_grads = torch.autograd.grad(
        task_loss,
        parameters,
        retain_graph=bool(monitor_names),
        allow_unused=True,
    )
    layer_gradients = {}
    geometries = {}
    for layer_index, layer_name in enumerate(monitor_names):
        loss = layer_losses[layer_name]
        if not loss.requires_grad:
            gradients = tuple(None for _ in parameters)
        else:
            gradients = torch.autograd.grad(
                loss,
                parameters,
                retain_graph=(layer_index + 1 < len(monitor_names)),
                allow_unused=True,
            )
        layer_gradients[layer_name] = gradients
        geometries[layer_name] = _gradient_geometry(task_grads, gradients, eps)

    combined = [
        None if gradient is None else gradient.detach().clone()
        for gradient in task_grads
    ]
    applied_count = max(1, len(applied_layers))
    diagnostics = {}
    for layer_name in monitor_names:
        geometry = geometries[layer_name]
        risk = float(layer_risks[layer_name])
        normalized_risk = max(0.0, risk - gate_floor) / max(1.0 - gate_floor, eps)
        gate = min(1.0, max(0.0, normalized_risk)) ** gate_power

        if mode in {'diagnose', 'fixed', 'project'}:
            multiplier = base_lambda
        elif mode == 'gate':
            multiplier = base_lambda * gate
        else:
            balance = geometry['task_norm'] / max(geometry['aux_norm'], eps)
            multiplier = base_lambda * gate * balance
        multiplier = min(lambda_max, max(lambda_min, multiplier))
        if layer_name not in applied_layers:
            multiplier = 0.0
        else:
            multiplier /= applied_count

        use_projection = mode in {'project', 'full'}
        auxiliary_grads = (
            geometry['projected_grads']
            if use_projection else layer_gradients[layer_name]
        )
        if multiplier != 0.0:
            for parameter_index, auxiliary_grad in enumerate(auxiliary_grads):
                if auxiliary_grad is None:
                    continue
                addition = multiplier * auxiliary_grad.detach()
                if combined[parameter_index] is None:
                    combined[parameter_index] = addition.clone()
                else:
                    combined[parameter_index].add_(addition)

        diagnostics[layer_name] = {
            'task_hscc_dot': geometry['dot'],
            'task_grad_norm': geometry['task_norm'],
            'hscc_grad_norm': geometry['aux_norm'],
            'cosine': geometry['cosine'],
            'conflict': geometry['conflict'],
            'post_projection_dot': geometry['post_projection_dot'],
            'collapse_risk': risk,
            'risk_gate': gate,
            'lambda': multiplier,
            'projected': bool(use_projection and geometry['conflict']),
            'applied': layer_name in applied_layers,
        }

    task_combined_dot = 0.0
    for task_grad, combined_grad in zip(task_grads, combined):
        if task_grad is not None and combined_grad is not None:
            task_combined_dot += float((task_grad * combined_grad).sum().detach().item())
    for parameter, gradient in zip(parameters, combined):
        parameter.grad = gradient
    optimizer.step()
    for values in diagnostics.values():
        values['first_order_task_delta_no_momentum'] = (
            -float(optimizer.param_groups[0]['lr']) * task_combined_dot
        )
    return diagnostics


class FedTACHSCC(FedAvg):
    """FedAvg with task-aligned, collapse-aware local HSCC optimization."""

    @staticmethod
    def extra_parser(extra_args):
        parsed = FedAvg.extra_parser(extra_args)
        parsed.hscc = True
        return parsed

    def __init__(self, args, appr_args, *fedavg_args, **fedavg_kwargs):
        if getattr(appr_args, 'feddecorr', False):
            raise ValueError('FedTAC-HSCC cannot be combined with --feddecorr')
        appr_args.hscc = True
        self.tac_mode = appr_args.tac_mode
        self.tac_monitor_layers = self._parse_layers(appr_args.tac_monitor_layers)
        apply_layers = appr_args.tac_apply_layers
        if apply_layers is None:
            apply_layers = (
                'penultimate'
                if self.tac_mode == 'diagnose'
                else appr_args.tac_monitor_layers
            )
        self.tac_apply_layers = self._parse_layers(apply_layers)
        if 'penultimate' not in self.tac_monitor_layers:
            raise ValueError('--tac_monitor_layers must include penultimate')
        missing = set(self.tac_apply_layers) - set(self.tac_monitor_layers)
        if missing:
            raise ValueError('--tac_apply_layers are not monitored: %s' % sorted(missing))
        self._tac_activations = {}
        self._tac_monitor_losses = {}
        self._tac_monitor_stats = {}
        self._tac_pending = {}
        self._tac_epoch_values = defaultdict(list)
        self._tac_comm_round = -1
        super().__init__(args, appr_args, *fedavg_args, **fedavg_kwargs)
        self.tac_output_path = (
            appr_args.tac_diagnostics_output or
            os.path.join(args.logdir, 'fedtac_diagnostics_%s.jsonl' % args.log_file_name)
        )
        output_directory = os.path.dirname(os.path.abspath(self.tac_output_path))
        os.makedirs(output_directory, exist_ok=True)
        append = bool(getattr(appr_args, 'auto_resume', False) and
                      os.path.isfile(self.tac_output_path))
        if not append:
            with open(self.tac_output_path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps({
                    'record_type': 'experiment',
                    'approach': 'fedtac_hscc',
                    'mode': self.tac_mode,
                    'dataset': args.dataset,
                    'model': args.model,
                    'partition': args.partition,
                    'alpha': ('infinity' if args.partition == 'homo' else float(args.alpha)),
                    'seed': int(args.init_seed),
                    'communication_rounds': int(args.n_comm_round),
                    'local_epochs': int(args.epochs),
                    'monitor_layers': self.tac_monitor_layers,
                    'apply_layers': self.tac_apply_layers,
                    'rank_normalizer': appr_args.tac_rank_normalizer,
                }) + '\n')

    @staticmethod
    def _parse_layers(value):
        layers = [item.strip() for item in value.split(',') if item.strip()]
        if not layers or len(layers) != len(set(layers)):
            raise ValueError('TAC layer lists must be non-empty and contain no duplicates')
        return layers

    def local_training(self, comm_round):
        self._tac_comm_round = int(comm_round)
        return super().local_training(comm_round)

    @staticmethod
    def _module_by_name(model, name):
        modules = dict(model.named_modules())
        if name not in modules:
            raise ValueError(
                'monitored layer %r does not exist; available examples: %s' %
                (name, ', '.join(list(modules)[:12]))
            )
        return modules[name]

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        handles = []
        self._tac_activations = {}
        for layer_name in self.tac_monitor_layers:
            if layer_name == 'penultimate':
                continue

            def capture(_module, _inputs, output, name=layer_name):
                self._tac_activations[name] = output

            handles.append(self._module_by_name(net, layer_name).register_forward_hook(capture))
        try:
            return super()._local_training(party_id)
        finally:
            for handle in handles:
                handle.remove()
            self._tac_activations = {}

    def _compute_hscc_losses(self, features, fedhscc, batch_context=None):
        diagnostic_limit = int(self.appr_args.tac_diagnostic_batches_per_epoch)
        self._tac_sampled = (
            self.tac_mode != 'diagnose' or
            diagnostic_limit == 0 or
            int(batch_context['batch']) < diagnostic_limit
        )
        if not self._tac_sampled:
            penultimate_loss = fedhscc(features)
            self._tac_monitor_losses = {'penultimate': penultimate_loss}
            self._tac_monitor_stats = {}
            return {'penultimate': penultimate_loss}

        representations = {'penultimate': features}
        for layer_name in self.tac_monitor_layers:
            if layer_name == 'penultimate':
                continue
            if layer_name not in self._tac_activations:
                raise RuntimeError('forward hook did not capture layer %s' % layer_name)
            representations[layer_name] = pool_representation(
                self._tac_activations[layer_name]
            )

        self._tac_monitor_losses = {}
        self._tac_monitor_stats = {}
        for layer_name in self.tac_monitor_layers:
            representation = representations[layer_name]
            self._tac_monitor_losses[layer_name] = fedhscc(representation)
            self._tac_monitor_stats[layer_name] = effective_rank_statistics(
                representation,
                normalizer=self.appr_args.tac_rank_normalizer,
            )
        return {
            layer_name: self._tac_monitor_losses[layer_name]
            for layer_name in self.tac_apply_layers
        }

    def _local_optimizer_step(self, optimizer, trainable_parameters,
                              task_loss, hscc_losses, total_loss,
                              batch_context):
        if not self._tac_sampled:
            total_loss.backward()
            optimizer.step()
            return {}
        diagnostics = task_aligned_gradient_step(
            parameters=trainable_parameters,
            optimizer=optimizer,
            task_loss=task_loss,
            layer_losses=self._tac_monitor_losses,
            layer_risks={
                name: values['collapse_risk']
                for name, values in self._tac_monitor_stats.items()
            },
            applied_layers=self.tac_apply_layers,
            mode=self.tac_mode,
            base_lambda=float(self.appr_args.tac_lambda),
            lambda_min=float(self.appr_args.tac_lambda_min),
            lambda_max=float(self.appr_args.tac_lambda_max),
            gate_floor=float(self.appr_args.tac_gate_floor),
            gate_power=float(self.appr_args.tac_gate_power),
        )
        for layer_name, values in diagnostics.items():
            values.update(self._tac_monitor_stats[layer_name])
        return diagnostics

    def _write_record(self, record):
        with open(self.tac_output_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')

    def _after_local_batch(self, batch_context, step_stats):
        current_loss = float(batch_context['task_loss_value'])
        # Flush a sampled diagnostic with the loss on the immediately following
        # optimization batch, even when that following batch is not sampled.
        for layer_name in self.tac_monitor_layers:
            pending_key = (batch_context['party_id'], layer_name)
            if pending_key in self._tac_pending:
                previous = self._tac_pending.pop(pending_key)
                previous['next_task_loss_delta'] = current_loss - previous['task_loss']
                self._write_record(previous)

        for layer_name, values in step_stats.items():
            pending_key = (batch_context['party_id'], layer_name)
            record = {
                'record_type': 'batch',
                'round': self._tac_comm_round,
                'client': batch_context['party_id'],
                'epoch': batch_context['epoch'],
                'batch': batch_context['batch'],
                'layer': layer_name,
                'mode': self.tac_mode,
                'task_loss': current_loss,
            }
            record.update(values)
            self._tac_pending[pending_key] = record
            self._tac_epoch_values[(batch_context['party_id'],
                                    batch_context['epoch'], layer_name)].append(values)

    def _after_local_epoch(self, party_id, epoch):
        for layer_name in self.tac_monitor_layers:
            key = (int(party_id), int(epoch), layer_name)
            values = self._tac_epoch_values.pop(key, [])
            if not values:
                continue
            self._write_record({
                'record_type': 'epoch',
                'round': self._tac_comm_round,
                'client': int(party_id),
                'epoch': int(epoch),
                'layer': layer_name,
                'batches': len(values),
                'mean_cosine': sum(item['cosine'] for item in values) / len(values),
                'conflict_rate': sum(item['conflict'] for item in values) / len(values),
                'mean_collapse_risk': sum(item['collapse_risk'] for item in values) / len(values),
                'mean_lambda': sum(item['lambda'] for item in values) / len(values),
            })

    def _after_local_client(self, party_id):
        for layer_name in self.tac_monitor_layers:
            key = (int(party_id), layer_name)
            if key in self._tac_pending:
                record = self._tac_pending.pop(key)
                record['next_task_loss_delta'] = None
                self._write_record(record)
