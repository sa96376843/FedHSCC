"""Task-First Hodge-Gated FedHSCC.

Local optimization is the repository's original FedHSCC training.  This class
only changes server aggregation and uses deterministic client-held validation
probes; the test loader is never consulted when aggregation weights are made.
"""

import copy
import json
import math
import os
from argparse import ArgumentParser

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from .fedavg import FedAvg
from .thg_core import (
    THGError,
    aggregate_edge_reports,
    assign_edge_targets,
    build_comparison_graph,
    direct_divergence_scores,
    hodge_decompose,
    select_task_first_weights,
)


def _cpu_state_dict(model):
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def _finite_number(value):
    return value is not None and math.isfinite(float(value))


class THGFedHSCC(FedAvg):
    """FedHSCC local training plus task-first Hodge server aggregation."""

    @staticmethod
    def extra_parser(extra_args):
        # Parse THG-only flags first, then let FedAvg own all of its existing
        # runtime/HSCC/diagnostic flags.  This avoids copying a long parent
        # parser that has historically drifted across approaches.
        parser = ArgumentParser(add_help=False)
        parser.add_argument('--thg_validation_fraction', type=float, default=0.1)
        parser.add_argument('--thg_validation_min_size', type=int, default=16)
        parser.add_argument('--thg_probe_batches', type=int, default=2,
                            help='fixed client-validation batches per THG probe; 0 uses the full holdout')
        parser.add_argument('--thg_probe_device', type=str, default='auto',
                            help='auto, cpu, cuda, or a torch device string')
        parser.add_argument('--thg_graph_degree', type=int, default=4)
        parser.add_argument('--thg_reports_per_edge', type=int, default=5)
        parser.add_argument('--thg_min_edge_reports', type=int, default=2)
        parser.add_argument('--thg_gate_threshold', type=float, default=0.5)
        parser.add_argument('--thg_anchor_gamma', type=float, default=1.0)
        parser.add_argument('--thg_spectral_delta', type=float, default=0.0)
        parser.add_argument('--thg_spectral_dim', type=int, default=64,
                            help='deterministic feature projection dimension; 0 keeps all feature coordinates')
        parser.add_argument('--thg_server_lr', type=float, default=1.0)
        parser.add_argument('--thg_output', type=str, default=None)
        parser.add_argument('--thg_diagnostic_only', action='store_true',
                            help='measure THG evidence but aggregate with FedAvg')
        parser.add_argument('--thg_disable_hodge', action='store_true')
        parser.add_argument('--thg_disable_cycle_gate', action='store_true')
        parser.add_argument('--thg_disable_spectral_constraint',
                            action='store_true')
        parser.add_argument('--thg_disable_no_update', action='store_true')
        parser.add_argument('--thg_disable_hscc', action='store_true',
                            help='2x2 ablation only; THG-FedHSCC enables local HSCC by default')
        thg_args, remaining = parser.parse_known_args(extra_args)
        base_args = FedAvg.extra_parser(remaining)
        for key, value in vars(thg_args).items():
            setattr(base_args, key, value)
        if not base_args.thg_disable_hscc:
            base_args.hscc = True
        return base_args

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net, party2loaders, global_train_dl,
                 test_dl):
        self.thg_round_index = -1
        self.last_thg_client_weights = None
        self.last_thg_no_update_weight = 0.0
        self._validate_thg_arguments(appr_args)
        if bool(getattr(appr_args, 'fedbn', False)):
            raise ValueError(
                'THG-FedHSCC does not silently combine candidate-client updates '
                'with target-client BN states; --fedbn is unsupported in this '
                'first implementation'
            )
        super(THGFedHSCC, self).__init__(
            args, appr_args, logger, party_list_rounds, party2nets, global_net,
            party2loaders, global_train_dl, test_dl
        )
        self.thg_probe_device = self._resolve_probe_device(
            appr_args.thg_probe_device
        )
        self.party2validation_loaders = {}
        self.party2probe_batches = {}
        self._projection_cache = {}
        self._build_validation_holdouts()
        self.thg_shadow_model = copy.deepcopy(self.global_net)
        self.thg_shadow_model.to(self.thg_probe_device)
        self.thg_shadow_model.eval()
        self.thg_output_path = (
            appr_args.thg_output or
            os.path.join(
                self.args.logdir,
                'thg_%s.jsonl' % self.args.log_file_name,
            )
        )
        self._prepare_thg_output()

    @staticmethod
    def _validate_thg_arguments(appr_args):
        if not 0 < appr_args.thg_validation_fraction < 1:
            raise ValueError('--thg_validation_fraction must be in (0, 1)')
        if appr_args.thg_validation_min_size < 1:
            raise ValueError('--thg_validation_min_size must be positive')
        if appr_args.thg_probe_batches < 0:
            raise ValueError('--thg_probe_batches cannot be negative')
        if appr_args.thg_graph_degree < 1:
            raise ValueError('--thg_graph_degree must be positive')
        if appr_args.thg_reports_per_edge < 1:
            raise ValueError('--thg_reports_per_edge must be positive')
        if appr_args.thg_min_edge_reports < 1:
            raise ValueError('--thg_min_edge_reports must be positive')
        if appr_args.thg_gate_threshold <= 0:
            raise ValueError('--thg_gate_threshold must be positive')
        if appr_args.thg_anchor_gamma <= 0:
            raise ValueError('--thg_anchor_gamma must be positive')
        if appr_args.thg_spectral_delta < 0:
            raise ValueError('--thg_spectral_delta cannot be negative')
        if appr_args.thg_spectral_dim < 0:
            raise ValueError('--thg_spectral_dim cannot be negative')
        if not 0 < appr_args.thg_server_lr <= 1:
            raise ValueError('--thg_server_lr must be in (0, 1]')

    def _resolve_probe_device(self, requested):
        if requested == 'auto':
            return self.train_device
        return self._resolve_train_device(requested)

    def _checkpoint_signature(self):
        signature = super(THGFedHSCC, self)._checkpoint_signature()
        fields = (
            'thg_validation_fraction',
            'thg_validation_min_size',
            'thg_probe_batches',
            'thg_graph_degree',
            'thg_reports_per_edge',
            'thg_min_edge_reports',
            'thg_gate_threshold',
            'thg_anchor_gamma',
            'thg_spectral_delta',
            'thg_spectral_dim',
            'thg_server_lr',
            'thg_diagnostic_only',
            'thg_disable_hodge',
            'thg_disable_cycle_gate',
            'thg_disable_spectral_constraint',
            'thg_disable_no_update',
            'thg_disable_hscc',
        )
        signature['thg'] = {
            field: getattr(self.appr_args, field) for field in fields
        }
        return signature

    def _build_validation_holdouts(self):
        """Remove a deterministic holdout from every local training dataset."""
        test_transform = getattr(self.test_dl.dataset, 'transform', None)
        split_summary = {}
        for party_id, old_loader in list(self.party2loaders.items()):
            dataset = old_loader.dataset
            n_total = len(dataset)
            if n_total < 2:
                raise ValueError(
                    'client %s needs at least two local samples for THG' %
                    str(party_id)
                )
            n_validation = max(
                int(math.floor(
                    n_total * self.appr_args.thg_validation_fraction
                )),
                int(self.appr_args.thg_validation_min_size),
            )
            n_validation = min(n_validation, n_total - 1)
            rng = np.random.RandomState(
                (int(self.args.init_seed) * 1000003 + int(party_id)) %
                (2 ** 32)
            )
            permutation = rng.permutation(n_total)
            validation_indices = permutation[:n_validation].tolist()
            training_indices = permutation[n_validation:].tolist()

            # The held-out view gets the deterministic test-time transform,
            # but it still references this client's training examples.
            validation_dataset = copy.copy(dataset)
            if hasattr(validation_dataset, 'transform'):
                validation_dataset.transform = copy.deepcopy(test_transform)
            train_subset = Subset(dataset, training_indices)
            validation_subset = Subset(
                validation_dataset, validation_indices
            )
            self.party2loaders[party_id] = DataLoader(
                train_subset,
                batch_size=old_loader.batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=old_loader.num_workers,
                pin_memory=getattr(old_loader, 'pin_memory', False),
            )
            validation_loader = DataLoader(
                validation_subset,
                batch_size=old_loader.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=0,
                pin_memory=False,
            )
            self.party2validation_loaders[party_id] = validation_loader
            self.party2probe_batches[party_id] = self._cache_probe_batches(
                validation_loader
            )
            split_summary[int(party_id)] = {
                'train': len(train_subset),
                'validation': len(validation_subset),
                'probe_samples': sum(
                    int(target.numel())
                    for _, target in self.party2probe_batches[party_id]
                ),
            }
        self.logger.info(
            'THG deterministic local holdouts: %s' % str(split_summary)
        )

    def _cache_probe_batches(self, loader):
        batches = []
        limit = int(self.appr_args.thg_probe_batches)
        for batch_index, (inputs, targets) in enumerate(loader):
            if limit > 0 and batch_index >= limit:
                break
            batches.append((
                inputs.detach().cpu().clone(),
                targets.detach().cpu().long().clone(),
            ))
        if not batches:
            raise ValueError('THG validation holdout produced no probe batch')
        return tuple(batches)

    def _prepare_thg_output(self):
        os.makedirs(
            os.path.dirname(os.path.abspath(self.thg_output_path)),
            exist_ok=True,
        )
        if self.resume_payload is None:
            with open(self.thg_output_path, 'w', encoding='utf-8') as handle:
                handle.write('')
            self._write_thg_record({
                'record_type': 'experiment',
                'method': 'THG-FedHSCC',
                'task_metric_role': 'optimization_evidence',
                'spectral_metric_role': 'risk_constraint_only',
                'test_loader_used_for_weights': False,
                'spectral_feature': 'model_return_features',
                'spectral_projection_dim':
                    int(self.appr_args.thg_spectral_dim),
                'config': self._checkpoint_signature()['thg'],
            })
            return

        retained = []
        if os.path.isfile(self.thg_output_path):
            with open(self.thg_output_path, 'r', encoding='utf-8') as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except (TypeError, ValueError):
                        continue
                    if (
                        record.get('record_type') != 'round' or
                        int(record.get('round', -1)) < self.start_comm_round
                    ):
                        retained.append(record)
        temporary_path = self.thg_output_path + '.tmp'
        with open(temporary_path, 'w', encoding='utf-8') as handle:
            for record in retained:
                handle.write(json.dumps(record, sort_keys=True) + '\n')
        os.replace(temporary_path, self.thg_output_path)

    def _write_thg_record(self, record):
        with open(self.thg_output_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')

    def local_training(self, comm_round):
        self.thg_round_index = int(comm_round)
        self.last_thg_client_weights = None
        self.last_thg_no_update_weight = 0.0
        return super(THGFedHSCC, self).local_training(comm_round)

    def _fedavg_weights(self, nets_this_round):
        # Activation-support summaries should use the actual relative client
        # masses after THG.  The no-update mass is logged separately because
        # that monitor's schema only accepts client weights.
        if (
            self.last_thg_client_weights is not None and
            set(self.last_thg_client_weights) == set(nets_this_round) and
            sum(self.last_thg_client_weights.values()) > 0
        ):
            return dict(self.last_thg_client_weights)
        return super(THGFedHSCC, self)._fedavg_weights(nets_this_round)

    def _nominal_fedavg_weights(self, nets_this_round):
        return FedAvg._fedavg_weights(self, nets_this_round)

    @staticmethod
    def _validate_candidate_state(global_state, candidate_state):
        if set(global_state) != set(candidate_state):
            return False, 'state_keys'
        for key, global_value in global_state.items():
            candidate_value = candidate_state[key]
            if (
                global_value.shape != candidate_value.shape or
                global_value.dtype != candidate_value.dtype
            ):
                return False, 'state_schema:%s' % key
            if (
                torch.is_floating_point(candidate_value) and
                not bool(torch.isfinite(candidate_value).all().item())
            ):
                return False, 'non_finite:%s' % key
        return True, None

    def _candidate_state(self, global_state, client_state):
        rate = float(self.appr_args.thg_server_lr)
        candidate = {}
        for key, global_value in global_state.items():
            local_value = client_state[key].detach().cpu()
            if torch.is_floating_point(global_value):
                candidate[key] = (
                    global_value +
                    rate * (
                        local_value.to(dtype=global_value.dtype) - global_value
                    )
                )
            else:
                # Integer counters are neither model parameters nor meaningful
                # convex updates.  Keeping the server value makes candidate
                # evaluation match the final aggregator.
                candidate[key] = global_value.clone()
        return candidate

    def _projection(self, input_dim, output_dim):
        key = (int(input_dim), int(output_dim))
        if key not in self._projection_cache:
            rng = np.random.RandomState(
                (int(self.args.init_seed) * 2654435761 +
                 input_dim * 8191 + output_dim) % (2 ** 32)
            )
            matrix = rng.normal(
                size=(input_dim, output_dim)
            ).astype(np.float64)
            norms = np.linalg.norm(matrix, axis=0, keepdims=True)
            self._projection_cache[key] = (
                matrix / np.maximum(norms, 1e-12)
            )
        return self._projection_cache[key]

    def _feature_statistics(self, features):
        features = features.detach().cpu()
        if features.ndim > 2:
            features = features.flatten(start_dim=1)
        if features.ndim != 2 or features.shape[0] < 2:
            raise THGError('spectral probe needs at least two feature samples')
        # ``Tensor.numpy()`` is intentionally avoided.  Some supported
        # experiment environments combine a PyTorch wheel built against
        # NumPy 1.x with NumPy 2.x, where that zero-copy bridge is unavailable.
        # Probe batches are small, so a list conversion is a safe portable
        # boundary and all spectral linear algebra remains in NumPy.
        features = np.asarray(features.tolist(), dtype=np.float64)
        max_dimension = int(self.appr_args.thg_spectral_dim)
        output_dimension = int(features.shape[1])
        if max_dimension > 0:
            output_dimension = min(
                output_dimension, max_dimension, int(features.shape[0]) - 1
            )
        if output_dimension < features.shape[1]:
            features = features.dot(
                self._projection(features.shape[1], output_dimension)
            )
        centered = features - features.mean(axis=0, keepdims=True)
        covariance = centered.T.dot(centered)
        covariance /= float(features.shape[0] - 1)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        total = float(eigenvalues.sum())
        if total <= 1e-15:
            effective_rank = 0.0
        else:
            probabilities = eigenvalues / total
            positive = probabilities[probabilities > 0]
            entropy = -np.sum(positive * np.log(positive))
            effective_rank = float(np.exp(entropy))
        return {
            'covariance': covariance,
            'direction': eigenvectors[:, 0],
            'min_eigenvalue': float(eigenvalues[0]),
            'effective_rank': effective_rank,
            'dimension': int(covariance.shape[0]),
            'samples': int(features.shape[0]),
        }

    def _evaluate_state(self, state, target_ids):
        model = self.thg_shadow_model
        model.load_state_dict(state, strict=True)
        model.to(self.thg_probe_device)
        model.eval()
        criterion = nn.CrossEntropyLoss(reduction='sum')
        results = {}
        with torch.no_grad():
            for target_id in target_ids:
                total_loss = 0.0
                total_samples = 0
                feature_batches = []
                for inputs, targets in self.party2probe_batches[target_id]:
                    inputs = inputs.to(self.thg_probe_device)
                    targets = targets.to(self.thg_probe_device)
                    output = model(inputs, return_features=True)
                    if not isinstance(output, (tuple, list)) or len(output) < 2:
                        raise THGError(
                            'model must return (logits, features) for THG'
                        )
                    logits, features = output[0], output[1]
                    loss = criterion(logits, targets)
                    if not bool(torch.isfinite(loss).item()):
                        raise THGError(
                            'non-finite task probe for client %s' %
                            str(target_id)
                        )
                    total_loss += float(loss.item())
                    total_samples += int(targets.numel())
                    feature_batches.append(features.detach().cpu())
                statistics = self._feature_statistics(
                    torch.cat(feature_batches, dim=0)
                )
                statistics['loss'] = total_loss / float(total_samples)
                results[int(target_id)] = statistics
        return results

    @staticmethod
    def _rayleigh_change(candidate_stats, baseline_stats):
        direction = baseline_stats['direction']
        difference = (
            candidate_stats['covariance'] -
            baseline_stats['covariance']
        )
        return float(direction.dot(difference).dot(direction))

    def _apply_client_weights(self, global_state, client_states, client_ids,
                              client_weights):
        next_state = {}
        rate = float(self.appr_args.thg_server_lr)
        for key, global_value in global_state.items():
            if not torch.is_floating_point(global_value):
                next_state[key] = global_value.clone()
                continue
            update = torch.zeros_like(global_value)
            for client_id, weight in zip(client_ids, client_weights):
                local_value = client_states[client_id][key].detach().cpu()
                update.add_(
                    local_value.to(dtype=global_value.dtype) - global_value,
                    alpha=float(weight),
                )
            next_state[key] = global_value + rate * update
        self.global_net.load_state_dict(next_state, strict=True)

    def _fallback(self, valid_nets, global_state, reason):
        if not valid_nets:
            self.last_thg_client_weights = {}
            self.last_thg_no_update_weight = 1.0
            self._write_thg_record({
                'record_type': 'round',
                'round': self.thg_round_index,
                'mode': 'no_update_fallback',
                'reason': reason,
                'client_weights': {},
                'no_update_weight': 1.0,
            })
            return
        nominal = self._nominal_fedavg_weights(valid_nets)
        client_ids = tuple(valid_nets)
        client_states = {
            client_id: _cpu_state_dict(valid_nets[client_id])
            for client_id in client_ids
        }
        weights = np.asarray(
            [nominal[client_id] for client_id in client_ids],
            dtype=np.float64,
        )
        self._apply_client_weights(
            global_state, client_states, client_ids, weights
        )
        self.last_thg_client_weights = {
            client_id: float(weight)
            for client_id, weight in zip(client_ids, weights)
        }
        self.last_thg_no_update_weight = 0.0
        self._write_thg_record({
            'record_type': 'round',
            'round': self.thg_round_index,
            'mode': 'fedavg_fallback',
            'reason': reason,
            'client_weights': {
                str(key): value
                for key, value in self.last_thg_client_weights.items()
            },
            'no_update_weight': 0.0,
        })
        self.logger.warning(
            'THG round=%d fallback=FedAvg reason=%s' %
            (self.thg_round_index, reason)
        )

    def global_aggregation(self, nets_this_round):
        global_state = _cpu_state_dict(self.global_net)
        valid_nets = {}
        invalid_clients = {}
        client_states = {}
        for client_id, net in nets_this_round.items():
            state = _cpu_state_dict(net)
            valid, reason = self._validate_candidate_state(
                global_state, state
            )
            if valid:
                valid_nets[client_id] = net
                client_states[client_id] = state
            else:
                invalid_clients[int(client_id)] = reason

        if len(valid_nets) < 2:
            reason = (
                'fewer_than_two_valid_clients invalid=%s' %
                str(invalid_clients)
            )
            self._fallback(valid_nets, global_state, reason)
            return

        try:
            self._thg_aggregation(
                valid_nets, client_states, global_state, invalid_clients
            )
        except (THGError, np.linalg.LinAlgError, FloatingPointError) as error:
            self._fallback(
                valid_nets,
                global_state,
                '%s: %s' % (type(error).__name__, str(error)),
            )

    def _thg_aggregation(self, valid_nets, client_states, global_state,
                         invalid_clients):
        client_ids = tuple(valid_nets)
        seed = (
            int(self.args.init_seed) * 1000003 +
            max(int(self.thg_round_index), 0) * 9176 +
            53
        )
        edges = build_comparison_graph(
            client_ids,
            degree=self.appr_args.thg_graph_degree,
            seed=seed,
        )
        assignments = assign_edge_targets(
            edges,
            client_ids,
            reports_per_edge=self.appr_args.thg_reports_per_edge,
            seed=seed,
        )
        target_ids = tuple(sorted({
            target_id
            for edge_targets in assignments.values()
            for target_id in edge_targets
        }))
        if not target_ids:
            raise THGError('comparison schedule has no target client')

        baseline = self._evaluate_state(global_state, target_ids)
        candidate_results = {}
        spectral_reports = {client_id: [] for client_id in client_ids}
        for client_id in client_ids:
            candidate_state = self._candidate_state(
                global_state, client_states[client_id]
            )
            candidate_results[client_id] = self._evaluate_state(
                candidate_state, target_ids
            )
            for target_id in target_ids:
                spectral_reports[client_id].append(
                    self._rayleigh_change(
                        candidate_results[client_id][target_id],
                        baseline[target_id],
                    )
                )

        edge_reports = {}
        for edge in edges:
            source, target = edge
            values = []
            for evaluator in assignments[edge]:
                source_loss = candidate_results[source][evaluator]['loss']
                target_loss = candidate_results[target][evaluator]['loss']
                difference = target_loss - source_loss
                values.append(difference if _finite_number(difference) else None)
            edge_reports[edge] = values

        minimum_reports = min(
            int(self.appr_args.thg_min_edge_reports),
            int(self.appr_args.thg_reports_per_edge),
            len(client_ids),
        )
        edge_flow, edge_weights, valid_counts = aggregate_edge_reports(
            edges, edge_reports, min_reports=minimum_reports
        )
        decomposition = hodge_decompose(
            client_ids, edges, edge_flow, edge_weights
        )
        if self.appr_args.thg_disable_hodge:
            scores = direct_divergence_scores(
                client_ids, edges, edge_flow, edge_weights
            )
        else:
            scores = decomposition['scores']
        spectral_probe = np.asarray([
            float(np.median(spectral_reports[client_id]))
            for client_id in client_ids
        ], dtype=np.float64)
        nominal_map = self._nominal_fedavg_weights(valid_nets)
        nominal = np.asarray(
            [nominal_map[client_id] for client_id in client_ids],
            dtype=np.float64,
        )
        decision = select_task_first_weights(
            nominal,
            scores,
            decomposition['kappa'],
            self.appr_args.thg_gate_threshold,
            self.appr_args.thg_anchor_gamma,
            spectral_probe,
            self.appr_args.thg_spectral_delta,
            use_cycle_gate=not self.appr_args.thg_disable_cycle_gate,
            use_spectral_constraint=not
                self.appr_args.thg_disable_spectral_constraint,
            allow_no_update=not self.appr_args.thg_disable_no_update,
        )
        if self.appr_args.thg_diagnostic_only:
            applied_weights = nominal
            applied_no_update = 0.0
            mode = 'diagnostic_fedavg'
        else:
            applied_weights = decision['client_weights']
            applied_no_update = decision['no_update_weight']
            mode = 'thg'

        self._apply_client_weights(
            global_state, client_states, client_ids, applied_weights
        )
        self.last_thg_client_weights = {
            client_id: float(weight)
            for client_id, weight in zip(client_ids, applied_weights)
        }
        self.last_thg_no_update_weight = float(applied_no_update)

        aggregated_state = _cpu_state_dict(self.global_net)
        aggregated = self._evaluate_state(aggregated_state, target_ids)
        actual_rayleigh = []
        actual_minimum = []
        actual_effective_rank = []
        task_loss_change = []
        for target_id in target_ids:
            actual_rayleigh.append(
                self._rayleigh_change(
                    aggregated[target_id], baseline[target_id]
                )
            )
            actual_minimum.append(
                aggregated[target_id]['min_eigenvalue'] -
                baseline[target_id]['min_eigenvalue']
            )
            actual_effective_rank.append(
                aggregated[target_id]['effective_rank'] -
                baseline[target_id]['effective_rank']
            )
            task_loss_change.append(
                aggregated[target_id]['loss'] - baseline[target_id]['loss']
            )

        record = {
            'record_type': 'round',
            'round': int(self.thg_round_index),
            'mode': mode,
            'invalid_clients': invalid_clients,
            'client_ids': [int(value) for value in client_ids],
            'edges': [[int(left), int(right)] for left, right in edges],
            'edge_targets': {
                '%s>%s' % edge: [int(value) for value in assignments[edge]]
                for edge in edges
            },
            'edge_flow': edge_flow.tolist(),
            'edge_weights': edge_weights.tolist(),
            'edge_valid_reports': valid_counts.tolist(),
            'scores': scores.tolist(),
            'hodge_scores': decomposition['scores'].tolist(),
            'cyclic_residual': decomposition['residual'].tolist(),
            'kappa': float(decomposition['kappa']),
            'hodge_orthogonality_error':
                float(decomposition['orthogonality_error']),
            'gate': float(decision['gate']),
            'beta': float(decision['beta']),
            'nominal_fedavg_weights': nominal.tolist(),
            'optimized_client_weights':
                decision['client_weights'].tolist(),
            'optimized_no_update_weight':
                float(decision['no_update_weight']),
            'applied_client_weights': applied_weights.tolist(),
            'applied_no_update_weight': float(applied_no_update),
            'spectral_probe': spectral_probe.tolist(),
            'spectral_constraint_active':
                bool(decision['spectral_active']),
            'predicted_spectral_change':
                float(decision['predicted_spectral_change']),
            'actual_median_rayleigh_change':
                float(np.median(actual_rayleigh)),
            'actual_median_min_eigenvalue_change':
                float(np.median(actual_minimum)),
            'actual_median_effective_rank_change':
                float(np.median(actual_effective_rank)),
            'validation_median_task_loss_change':
                float(np.median(task_loss_change)),
            'task_loss_changes': [float(value) for value in task_loss_change],
            'probe_batch_key': {
                'seed': int(self.args.init_seed),
                'round': int(self.thg_round_index),
                'split': 'fixed_client_train_holdout',
            },
            'test_loader_used_for_weights': False,
        }
        self._write_thg_record(record)
        self.logger.info(
            'THG round=%d mode=%s kappa=%.6f gate=%.6f '
            'val_task_loss_delta=%+.6f predicted_spectral=%+.6e '
            'actual_spectral=%+.6e no_update=%.6f weights=%s' %
            (
                self.thg_round_index,
                mode,
                decomposition['kappa'],
                decision['gate'],
                record['validation_median_task_loss_change'],
                decision['predicted_spectral_change'],
                record['actual_median_rayleigh_change'],
                applied_no_update,
                str(self.last_thg_client_weights),
            )
        )


# Short alias used by some experiment scripts.
THG = THGFedHSCC
