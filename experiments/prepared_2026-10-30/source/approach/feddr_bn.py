"""FedDR-BN: federated detect-and-repair Batch Normalization.

Client BN running statistics produced by ordinary local training are used only
to estimate a round-level mismatch risk.  When the configured scheduler fires,
the aggregated global model is evaluated on a small, fixed, unlabeled subset
from every client.  Pre-BN activation moments collected under that shared model
are merged at the server and used to replace only ``running_mean`` and
``running_var``.

The module also implements the controls needed by the proposed 15-round
mechanism experiment: no repair, every-round repair, fixed/random equal-budget
repair, offline top-risk repair, causal online repair, and direct aggregation
of local-model BN statistics.
"""

import json
import os
import random
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .fedavg import FedAvg


def _bn_modules(model):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, nn.modules.batchnorm._BatchNorm)
    }


def extract_bn_statistics(model):
    """Return CPU float64 running statistics for every tracked BN layer."""
    statistics = {}
    for name, module in _bn_modules(model).items():
        if not module.track_running_stats:
            raise ValueError(
                'FedDR-BN requires tracked running statistics: %s' % name
            )
        if module.running_mean is None or module.running_var is None:
            raise ValueError('BN layer lacks running statistics: %s' % name)
        statistics[name] = {
            'mean': module.running_mean.detach().to(
                device='cpu', dtype=torch.float64
            ).clone(),
            'var': module.running_var.detach().to(
                device='cpu', dtype=torch.float64
            ).clone(),
        }
    if not statistics:
        raise ValueError('FedDR-BN requires at least one BatchNorm layer')
    return statistics


def compute_bn_mismatch_risk(client_statistics, client_weights, eps=1e-5):
    """Compute the FedDR-BN risk and total-variance mixture statistics.

    Args:
        client_statistics: ``client -> layer -> {'mean', 'var'}``.
        client_weights: mapping from client id to non-negative aggregation
            weight.  Weights are normalized inside this function.
        eps: numerical stabilizer used by the normalized mismatch.

    Returns:
        ``(risk, layer_risks, mixed_statistics)``.  Layer risks are averaged
        uniformly to form the round risk, as specified by the first version of
        FedDR-BN.
    """
    if not client_statistics:
        raise ValueError('cannot compute BN risk without client statistics')
    client_ids = list(client_statistics)
    if set(client_ids) != set(client_weights):
        raise ValueError('BN statistics and client weights use different ids')
    raw_weights = torch.tensor(
        [float(client_weights[client_id]) for client_id in client_ids],
        dtype=torch.float64,
    )
    if torch.any(raw_weights < 0) or float(raw_weights.sum().item()) <= 0:
        raise ValueError('client weights must be non-negative with positive sum')
    weights = raw_weights / raw_weights.sum()

    reference_layers = set(client_statistics[client_ids[0]])
    if not reference_layers:
        raise ValueError('client BN statistics are empty')
    for client_id in client_ids[1:]:
        if set(client_statistics[client_id]) != reference_layers:
            raise ValueError('clients expose different BatchNorm layers')

    layer_risks = {}
    mixed_statistics = {}
    eps = float(eps)
    if eps <= 0:
        raise ValueError('FedDR-BN epsilon must be positive')

    for layer_name in sorted(reference_layers):
        means = torch.stack([
            torch.as_tensor(
                client_statistics[client_id][layer_name]['mean'],
                dtype=torch.float64,
            ).reshape(-1)
            for client_id in client_ids
        ])
        variances = torch.stack([
            torch.as_tensor(
                client_statistics[client_id][layer_name]['var'],
                dtype=torch.float64,
            ).reshape(-1).clamp_min(0.0)
            for client_id in client_ids
        ])
        if means.shape != variances.shape:
            raise ValueError('BN mean/variance shapes differ at %s' % layer_name)
        mixed_mean = (weights[:, None] * means).sum(dim=0)
        mixed_var = (
            weights[:, None] *
            (variances + (means - mixed_mean[None, :]).pow(2))
        ).sum(dim=0).clamp_min(0.0)

        normalized_location = (
            (means - mixed_mean[None, :]).pow(2) /
            (mixed_var[None, :] + eps)
        )
        normalized_scale = (
            torch.sqrt(
                (variances + eps) / (mixed_var[None, :] + eps)
            ) - 1.0
        ).pow(2)
        per_client = (normalized_location + normalized_scale).mean(dim=1)
        layer_risk = float(weights.dot(per_client).item())
        layer_risks[layer_name] = layer_risk
        mixed_statistics[layer_name] = {
            'mean': mixed_mean,
            'var': mixed_var,
        }

    risk = float(sum(layer_risks.values()) / len(layer_risks))
    return risk, layer_risks, mixed_statistics


def collect_bn_moments(model, batches, device):
    """Collect per-channel pre-BN count, sum, and sum-of-squares.

    The model is kept in evaluation mode so every client observes the same
    aggregated model and the same pre-existing BN state while moments are
    collected.  Labels are neither read nor required.
    """
    modules = _bn_modules(model)
    if not modules:
        raise ValueError('cannot collect BN moments from a model without BN')
    device = torch.device(device)
    accumulators = {
        name: {'count': 0, 'sum': None, 'sum_sq': None}
        for name in modules
    }
    handles = []

    def make_hook(layer_name):
        def hook(_module, inputs):
            activation = inputs[0].detach()
            if activation.ndim < 2:
                raise ValueError(
                    'pre-BN activation must have a channel dimension'
                )
            reduce_dims = [0] + list(range(2, activation.ndim))
            channel_count = int(activation.shape[0])
            for dimension in activation.shape[2:]:
                channel_count *= int(dimension)
            values = activation.to(dtype=torch.float64)
            batch_sum = values.sum(dim=reduce_dims)
            batch_sum_sq = values.pow(2).sum(dim=reduce_dims)
            accumulator = accumulators[layer_name]
            accumulator['count'] += channel_count
            if accumulator['sum'] is None:
                accumulator['sum'] = batch_sum
                accumulator['sum_sq'] = batch_sum_sq
            else:
                accumulator['sum'].add_(batch_sum)
                accumulator['sum_sq'].add_(batch_sum_sq)
        return hook

    for name, module in modules.items():
        handles.append(module.register_forward_pre_hook(make_hook(name)))

    was_training = model.training
    model.to(device)
    model.eval()
    batch_count = 0
    try:
        with torch.inference_mode():
            for batch in batches:
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                if not torch.is_tensor(inputs):
                    raise TypeError('FedDR-BN calibration inputs must be tensors')
                model(inputs.to(device))
                batch_count += 1
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)

    if batch_count == 0:
        raise ValueError('FedDR-BN calibration received no batches')
    result = {}
    for name, accumulator in accumulators.items():
        if accumulator['count'] <= 0:
            raise ValueError('BN layer was not executed during calibration: %s' % name)
        result[name] = {
            'count': int(accumulator['count']),
            'sum': accumulator['sum'].detach().cpu(),
            'sum_sq': accumulator['sum_sq'].detach().cpu(),
        }
    return result


def merge_bn_moments(client_moments):
    """Merge client sufficient statistics and return population moments."""
    if not client_moments:
        raise ValueError('cannot merge an empty BN moment collection')
    reference_layers = set(client_moments[0])
    merged = {}
    for moments in client_moments[1:]:
        if set(moments) != reference_layers:
            raise ValueError('clients collected different BatchNorm layers')
    for layer_name in sorted(reference_layers):
        count = sum(
            int(moments[layer_name]['count'])
            for moments in client_moments
        )
        if count <= 0:
            raise ValueError('non-positive BN activation count at %s' % layer_name)
        total_sum = sum(
            (
                torch.as_tensor(
                    moments[layer_name]['sum'], dtype=torch.float64
                )
                for moments in client_moments
            ),
            torch.zeros_like(torch.as_tensor(
                client_moments[0][layer_name]['sum'], dtype=torch.float64
            )),
        )
        total_sum_sq = sum(
            (
                torch.as_tensor(
                    moments[layer_name]['sum_sq'], dtype=torch.float64
                )
                for moments in client_moments
            ),
            torch.zeros_like(torch.as_tensor(
                client_moments[0][layer_name]['sum_sq'], dtype=torch.float64
            )),
        )
        mean = total_sum / float(count)
        variance = (total_sum_sq / float(count) - mean.pow(2)).clamp_min(0.0)
        merged[layer_name] = {
            'mean': mean,
            'var': variance,
            'count': count,
        }
    return merged


def apply_bn_statistics(model, statistics):
    """Overwrite only running mean/variance and return changed layer names."""
    modules = _bn_modules(model)
    if set(statistics) != set(modules):
        missing = sorted(set(modules) - set(statistics))
        extra = sorted(set(statistics) - set(modules))
        raise ValueError(
            'BN statistics/model mismatch: missing=%s extra=%s' %
            (missing, extra)
        )
    with torch.no_grad():
        for name, module in modules.items():
            mean = torch.as_tensor(statistics[name]['mean']).reshape_as(
                module.running_mean
            )
            variance = torch.as_tensor(statistics[name]['var']).reshape_as(
                module.running_var
            ).clamp_min(0.0)
            module.running_mean.copy_(
                mean.to(
                    device=module.running_mean.device,
                    dtype=module.running_mean.dtype,
                )
            )
            module.running_var.copy_(
                variance.to(
                    device=module.running_var.device,
                    dtype=module.running_var.dtype,
                )
            )
    return sorted(modules)


def load_top_risk_rounds(path, budget, total_rounds):
    """Load a detection audit and choose the exact highest-risk round budget."""
    if not path or not os.path.isfile(path):
        raise ValueError('--feddr_risk_file must name an existing detection audit')
    risks = {}
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except (TypeError, ValueError):
                continue
            if record.get('record_type') != 'round':
                continue
            round_index = int(record['round'])
            if 0 <= round_index < int(total_rounds):
                risks[round_index] = float(record['risk_score'])
    if len(risks) < int(total_rounds):
        missing = sorted(set(range(int(total_rounds))) - set(risks))
        raise ValueError(
            'detection audit lacks risk records for rounds: %s' % missing
        )
    ordered = sorted(risks, key=lambda index: (-risks[index], index))
    return set(ordered[:max(0, min(int(budget), int(total_rounds)))])


def _parse_one_based_rounds(value, total_rounds):
    if value is None or not str(value).strip():
        return set()
    result = set()
    for token in str(value).split(','):
        round_number = int(token.strip())
        if round_number < 1 or round_number > int(total_rounds):
            raise ValueError(
                'FedDR-BN round %d is outside 1..%d' %
                (round_number, int(total_rounds))
            )
        result.add(round_number - 1)
    return result


class FedDRBN(FedAvg):
    """Federated Detect-and-Repair Batch Normalization."""

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser(add_help=False)
        parser.add_argument(
            '--feddr_schedule', type=str, default='online',
            choices=['online', 'top-risk', 'fixed', 'random', 'every', 'none'],
        )
        parser.add_argument('--feddr_budget', type=int, default=5)
        parser.add_argument('--feddr_calibration_batches', type=int, default=1)
        parser.add_argument(
            '--feddr_repair_source', type=str, default='aligned',
            choices=['aligned', 'local', 'server-oracle'],
            help=(
                'aligned client moments, direct local-BN mixture control, or '
                'central server-data oracle'
            ),
        )
        parser.add_argument('--feddr_fixed_rounds', type=str, default=None,
                            help='comma-separated 1-based rounds')
        parser.add_argument('--feddr_risk_file', type=str, default=None)
        parser.add_argument('--feddr_schedule_seed', type=int, default=20260731)
        parser.add_argument('--feddr_online_quantile', type=float, default=2.0 / 3.0)
        parser.add_argument('--feddr_online_warmup', type=int, default=2)
        parser.add_argument('--feddr_eps', type=float, default=1e-5)
        parser.add_argument('--feddr_audit_output', type=str, default=None)
        feddr_args, remaining = parser.parse_known_args(extra_args)
        base_args = FedAvg.extra_parser(remaining)
        for name, value in vars(feddr_args).items():
            setattr(base_args, name, value)
        return base_args

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super().__init__(
            args, appr_args, logger, party_list_rounds, party2nets, global_net,
            party2loaders, global_train_dl, test_dl
        )
        if self.fedbn:
            raise ValueError('FedDR-BN and personalized --fedbn are incompatible')
        if not self.bn_state_keys:
            raise ValueError('FedDR-BN requires a model containing BatchNorm')
        if any(len(parties) != int(self.args.n_parties)
               for parties in self.party_list_rounds):
            raise ValueError(
                'FedDR-BN v1 is defined for full client participation'
            )
        if int(self.appr_args.feddr_budget) < 0:
            raise ValueError('--feddr_budget must be non-negative')
        if int(self.appr_args.feddr_calibration_batches) <= 0:
            raise ValueError('--feddr_calibration_batches must be positive')
        if not 0.0 <= float(self.appr_args.feddr_online_quantile) <= 1.0:
            raise ValueError('--feddr_online_quantile must be in [0, 1]')

        self.current_round = int(self.start_comm_round)
        self.risk_history = []
        self.repaired_rounds = []
        self.static_rounds = self._build_static_schedule()
        self.audit_output = (
            self.appr_args.feddr_audit_output or os.path.join(
                self.args.logdir,
                'feddr_bn_audit_%s.jsonl' % self.args.log_file_name,
            )
        )
        if self.resume_payload is not None:
            self._restore_feddr_state(
                self.resume_payload.get('feddr_bn_state')
            )
            self._truncate_audit(self.start_comm_round)
        else:
            os.makedirs(
                os.path.dirname(os.path.abspath(self.audit_output)),
                exist_ok=True,
            )
            with open(self.audit_output, 'w', encoding='utf-8'):
                pass

        self.calibration_batches = {}
        self.server_calibration_batches = []
        if (
            self.appr_args.feddr_repair_source == 'aligned' and
            self.appr_args.feddr_schedule != 'none' and
            (
                self.appr_args.feddr_schedule == 'every' or
                int(self.appr_args.feddr_budget) > 0
            )
        ):
            self.calibration_batches = self._build_calibration_batches()
        if (
            self.appr_args.feddr_repair_source == 'server-oracle' and
            self.appr_args.feddr_schedule != 'none' and
            (
                self.appr_args.feddr_schedule == 'every' or
                int(self.appr_args.feddr_budget) > 0
            )
        ):
            self.server_calibration_batches = (
                self._build_server_calibration_batches()
            )

        self._audit({
            'record_type': 'experiment',
            'schedule': str(self.appr_args.feddr_schedule),
            'budget': int(self.appr_args.feddr_budget),
            'repair_source': str(self.appr_args.feddr_repair_source),
            'calibration_batches': int(
                self.appr_args.feddr_calibration_batches
            ),
            'static_rounds': [
                int(index) for index in sorted(self.static_rounds)
            ],
            'resume_from_round': int(self.start_comm_round),
        })
        self.logger.info(
            'FedDR-BN config: schedule=%s budget=%d source=%s '
            'calibration_batches=%d static_rounds=%s audit=%s' %
            (
                self.appr_args.feddr_schedule,
                int(self.appr_args.feddr_budget),
                self.appr_args.feddr_repair_source,
                int(self.appr_args.feddr_calibration_batches),
                ','.join(str(index + 1) for index in sorted(self.static_rounds)),
                self.audit_output,
            )
        )

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature.update({
            'feddr_schedule': str(self.appr_args.feddr_schedule),
            'feddr_budget': int(self.appr_args.feddr_budget),
            'feddr_calibration_batches': int(
                self.appr_args.feddr_calibration_batches
            ),
            'feddr_repair_source': str(self.appr_args.feddr_repair_source),
            'feddr_fixed_rounds': self.appr_args.feddr_fixed_rounds,
            'feddr_risk_file': self.appr_args.feddr_risk_file,
            'feddr_schedule_seed': int(self.appr_args.feddr_schedule_seed),
            'feddr_online_quantile': float(
                self.appr_args.feddr_online_quantile
            ),
            'feddr_online_warmup': int(self.appr_args.feddr_online_warmup),
            'feddr_eps': float(self.appr_args.feddr_eps),
        })
        return signature

    def _serialize_feddr_state(self):
        return {
            'risk_history': [float(value) for value in self.risk_history],
            'repaired_rounds': [
                int(value) for value in self.repaired_rounds
            ],
        }

    def _restore_feddr_state(self, payload):
        if payload is None:
            if self.start_comm_round > 0:
                raise ValueError(
                    'FedDR-BN resume checkpoint lacks scheduler state'
                )
            return
        self.risk_history = [
            float(value) for value in payload.get('risk_history', [])
        ]
        self.repaired_rounds = [
            int(value) for value in payload.get('repaired_rounds', [])
        ]
        if len(self.risk_history) != self.start_comm_round:
            raise ValueError(
                'FedDR-BN resume risk history does not match next round'
            )

    def _save_resume_checkpoint(self, next_round):
        super()._save_resume_checkpoint(next_round)
        interval = max(1, int(self.appr_args.checkpoint_interval))
        if (
            next_round % interval != 0 and
            next_round != self.args.n_comm_round
        ):
            return
        payload = self._load_checkpoint(self.resume_path)
        payload['feddr_bn_state'] = self._serialize_feddr_state()
        temporary_path = self.resume_path + '.feddr.tmp'
        torch.save(payload, temporary_path)
        os.replace(temporary_path, self.resume_path)

    def _build_static_schedule(self):
        schedule = str(self.appr_args.feddr_schedule)
        total = int(self.args.n_comm_round)
        budget = min(max(0, int(self.appr_args.feddr_budget)), total)
        if schedule == 'every':
            return set(range(total))
        if schedule == 'fixed':
            explicit = _parse_one_based_rounds(
                self.appr_args.feddr_fixed_rounds, total
            )
            if explicit:
                if len(explicit) > budget:
                    raise ValueError(
                        'fixed rounds exceed --feddr_budget'
                    )
                return explicit
            return set(range(budget))
        if schedule == 'random':
            generator = random.Random(
                int(self.appr_args.feddr_schedule_seed) +
                int(self.args.init_seed)
            )
            return set(generator.sample(range(total), budget))
        if schedule == 'top-risk':
            return load_top_risk_rounds(
                self.appr_args.feddr_risk_file, budget, total
            )
        return set()

    def _build_calibration_batches(self):
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        batches = {}
        try:
            for client_id, loader in sorted(self.party2loaders.items()):
                seed = (
                    int(self.args.init_seed) * 1000003 +
                    int(client_id) * 9176 +
                    20260731
                ) % (2 ** 32)
                random.seed(seed)
                np.random.seed(seed)
                torch.manual_seed(seed)
                deterministic_loader = DataLoader(
                    dataset=loader.dataset,
                    batch_size=loader.batch_size,
                    shuffle=False,
                    num_workers=0,
                    drop_last=False,
                    collate_fn=loader.collate_fn,
                )
                client_batches = []
                for batch_index, batch in enumerate(deterministic_loader):
                    inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                    client_batches.append(inputs.detach().cpu().clone())
                    if (
                        batch_index + 1 >=
                        int(self.appr_args.feddr_calibration_batches)
                    ):
                        break
                if not client_batches:
                    raise ValueError(
                        'client %s has no FedDR-BN calibration samples' %
                        str(client_id)
                    )
                batches[int(client_id)] = client_batches
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
        return batches

    def _build_server_calibration_batches(self):
        """Cache a deterministic labeled-server-data oracle without labels."""
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state()
        batches = []
        try:
            seed = (
                int(self.args.init_seed) * 1000003 + 20260731
            ) % (2 ** 32)
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            loader = self.global_train_dl
            deterministic_loader = DataLoader(
                dataset=loader.dataset,
                batch_size=loader.batch_size,
                shuffle=False,
                num_workers=0,
                drop_last=False,
                collate_fn=loader.collate_fn,
            )
            for batch_index, batch in enumerate(deterministic_loader):
                inputs = batch[0] if isinstance(batch, (tuple, list)) else batch
                batches.append(inputs.detach().cpu().clone())
                if (
                    batch_index + 1 >=
                    int(self.appr_args.feddr_calibration_batches)
                ):
                    break
            if not batches:
                raise ValueError(
                    'server oracle has no FedDR-BN calibration samples'
                )
        finally:
            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.set_rng_state(torch_state)
        return batches

    def _truncate_audit(self, first_removed_round):
        if not os.path.isfile(self.audit_output):
            return
        kept = []
        with open(self.audit_output, 'r', encoding='utf-8') as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except (TypeError, ValueError):
                    continue
                round_index = record.get('round')
                if (
                    round_index is None or
                    int(round_index) < int(first_removed_round)
                ):
                    kept.append(record)
        with open(self.audit_output, 'w', encoding='utf-8') as handle:
            for record in kept:
                handle.write(json.dumps(record, sort_keys=True) + '\n')

    def _audit(self, record):
        os.makedirs(
            os.path.dirname(os.path.abspath(self.audit_output)),
            exist_ok=True,
        )
        with open(self.audit_output, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')

    def _trigger_decision(self, risk):
        schedule = str(self.appr_args.feddr_schedule)
        if schedule == 'none':
            return False, 'detection_only', None
        if schedule in {'fixed', 'random', 'top-risk', 'every'}:
            triggered = self.current_round in self.static_rounds
            return triggered, (
                'selected_by_%s' % schedule if triggered
                else 'not_selected_by_%s' % schedule
            ), None

        budget = min(
            max(0, int(self.appr_args.feddr_budget)),
            int(self.args.n_comm_round),
        )
        budget_remaining = budget - len(self.repaired_rounds)
        rounds_remaining = int(self.args.n_comm_round) - self.current_round
        if budget_remaining <= 0:
            return False, 'budget_exhausted', None
        if rounds_remaining <= budget_remaining:
            return True, 'online_budget_fill', None
        warmup = max(1, int(self.appr_args.feddr_online_warmup))
        if len(self.risk_history) < warmup:
            return False, 'online_warmup', None
        threshold = float(np.quantile(
            np.asarray(self.risk_history, dtype=np.float64),
            float(self.appr_args.feddr_online_quantile),
        ))
        return (
            float(risk) >= threshold,
            'online_above_threshold'
            if float(risk) >= threshold else 'online_below_threshold',
            threshold,
        )

    def _aligned_repair(self, client_ids):
        client_moments = []
        image_counts = {}
        for client_id in client_ids:
            batches = self.calibration_batches[int(client_id)]
            image_counts[str(client_id)] = sum(
                int(batch.shape[0]) for batch in batches
            )
            client_moments.append(collect_bn_moments(
                self.global_net, batches, self.train_device
            ))
        merged = merge_bn_moments(client_moments)
        layers = apply_bn_statistics(self.global_net, merged)
        scalar_upload = sum(
            1 + 2 * int(merged[layer_name]['mean'].numel())
            for layer_name in layers
        ) * len(client_ids)
        return {
            'layers_repaired': layers,
            'calibration_images_by_client': image_counts,
            'uploaded_moment_scalars': int(scalar_upload),
            'merged_activation_counts': {
                name: int(values['count'])
                for name, values in merged.items()
            },
        }

    def _server_oracle_repair(self):
        """Repair from central data; this is an upper-bound control only."""
        moments = collect_bn_moments(
            self.global_net,
            self.server_calibration_batches,
            self.train_device,
        )
        merged = merge_bn_moments([moments])
        layers = apply_bn_statistics(self.global_net, merged)
        return {
            'layers_repaired': layers,
            'calibration_images_by_client': {},
            'calibration_images_server': sum(
                int(batch.shape[0])
                for batch in self.server_calibration_batches
            ),
            'uploaded_moment_scalars': 0,
            'merged_activation_counts': {
                name: int(values['count'])
                for name, values in merged.items()
            },
        }

    def local_training(self, comm_round):
        self.current_round = int(comm_round)
        return super().local_training(comm_round)

    def global_aggregation(self, nets_this_round):
        weights = self._fedavg_weights(nets_this_round)
        client_statistics = {
            client_id: extract_bn_statistics(net)
            for client_id, net in nets_this_round.items()
        }
        risk, layer_risks, mixed_statistics = compute_bn_mismatch_risk(
            client_statistics, weights, eps=float(self.appr_args.feddr_eps)
        )

        super().global_aggregation(nets_this_round)
        triggered, trigger_reason, threshold = self._trigger_decision(risk)
        repair_record = {}
        if triggered:
            if self.appr_args.feddr_repair_source == 'aligned':
                repair_record = self._aligned_repair(list(nets_this_round))
            elif self.appr_args.feddr_repair_source == 'server-oracle':
                repair_record = self._server_oracle_repair()
            else:
                layers = apply_bn_statistics(
                    self.global_net, mixed_statistics
                )
                repair_record = {
                    'layers_repaired': layers,
                    'calibration_images_by_client': {},
                    'uploaded_moment_scalars': 0,
                    'merged_activation_counts': {},
                }
            self.repaired_rounds.append(int(self.current_round))
            if not self.keep_models_on_train_device:
                self.global_net.to('cpu')

        self.risk_history.append(float(risk))
        effective_budget = (
            int(self.args.n_comm_round)
            if self.appr_args.feddr_schedule == 'every'
            else int(self.appr_args.feddr_budget)
        )
        record = {
            'record_type': 'round',
            'round': int(self.current_round),
            'round_number': int(self.current_round + 1),
            'risk_score': float(risk),
            'layer_risks': {
                name: float(value) for name, value in layer_risks.items()
            },
            'triggered': bool(triggered),
            'trigger_reason': trigger_reason,
            'trigger_threshold': (
                None if threshold is None else float(threshold)
            ),
            'repair_source': str(self.appr_args.feddr_repair_source),
            'repairs_used': len(self.repaired_rounds),
            'budget': effective_budget,
        }
        record.update(repair_record)
        self._audit(record)
        self.logger.info(
            'FedDR-BN round=%d risk=%.8f triggered=%s reason=%s '
            'repairs=%d/%d' %
            (
                self.current_round, risk, str(bool(triggered)),
                trigger_reason, len(self.repaired_rounds),
                effective_budget,
            )
        )
