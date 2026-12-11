"""Read-only activation-support monitoring for federated experiments.

The monitor evaluates every checkpoint on one cached probe set.  It never
participates in back-propagation and therefore does not change the training
objective.  For a monitored convolutional layer, channel energy and its
normalized distribution are

    e_j = E_x ||h_j(x)||_2^2,       q_j = e_j / sum_i e_i.

We report H(q) and N_eff = exp(H(q)).  These are diagnostic quantities only;
their invariance and causal meaning must be tested separately.
"""

import copy
import json
import math
import os
from collections import OrderedDict

import torch
import torch.nn as nn


class ActivationSupportMonitor:
    """Measure layer-wise activation support on a deterministic probe set."""

    def __init__(self, dataloader, output_path, max_batches=4,
                 device='auto', layer_names=None, eps=1e-12, logger=None,
                 include_q_distribution=True, append=False,
                 functional_layer=None, functional_bn=None,
                 functional_downstream=None, calibration_dataloader=None,
                 calibration_batches=0, post_bn_functional=False,
                 frozen_reference_functional=False):
        if max_batches < 0:
            raise ValueError('max_batches must be non-negative')
        if eps <= 0:
            raise ValueError('eps must be positive')

        self.output_path = output_path
        self.eps = float(eps)
        self.logger = logger
        self.device = self._resolve_device(device)
        self.layer_names = self._parse_layer_names(layer_names)
        self.include_q_distribution = bool(include_q_distribution)
        self.functional_spec = self._parse_functional_spec(
            functional_layer, functional_bn, functional_downstream
        )
        self.post_bn_functional = bool(post_bn_functional)
        self.frozen_reference_functional = bool(
            frozen_reference_functional
        )
        if (
            (self.post_bn_functional or self.frozen_reference_functional) and
            self.functional_spec is None
        ):
            raise ValueError(
                'post-BN/frozen-reference metrics require functional support modules'
            )
        self._shadow_model = None
        self.probe_batches = self._cache_probe_batches(dataloader, max_batches)
        if not self.probe_batches:
            raise ValueError('the activation-support probe set is empty')
        self.calibration_batches = (
            self._cache_probe_batches(calibration_dataloader, calibration_batches)
            if calibration_dataloader is not None and calibration_batches != 0
            else []
        )

        output_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(output_dir, exist_ok=True)
        existing_output = (
            append and os.path.isfile(self.output_path) and
            os.path.getsize(self.output_path) > 0
        )
        if not existing_output:
            # Start a fresh audit trail for a new training run.
            with open(self.output_path, 'w', encoding='utf-8') as handle:
                handle.write('')
            self.write({
                'record_type': 'metadata',
                'metric': 'activation_energy_support',
                'energy_definition': 'sum_over_probe_and_spatial_dims(h_j^2)',
                'q_definition': 'energy_j / sum_j energy_j',
                'n_eff_definition': 'exp(-sum_j q_j log(q_j))',
                'layer_selection': self.layer_names or 'all_conv2d',
                'device': str(self.device),
                'probe_batches': len(self.probe_batches),
                'probe_examples': sum(int(target.shape[0]) for _, target in self.probe_batches),
                'include_q_distribution': self.include_q_distribution,
                'functional_support': self.functional_spec,
                'post_bn_functional': self.post_bn_functional,
                'frozen_reference_functional': (
                    self.frozen_reference_functional
                ),
                'bn_calibration_batches': len(self.calibration_batches),
            })

    def truncate_from_round(self, start_round):
        """Discard partial/duplicate records at and after a resume boundary."""
        start_round = int(start_round)
        retained = []
        if os.path.isfile(self.output_path):
            with open(self.output_path, 'r', encoding='utf-8') as handle:
                for line in handle:
                    try:
                        record = json.loads(line)
                    except (TypeError, ValueError):
                        continue
                    record_round = record.get('round')
                    if record_round is None or int(record_round) < start_round:
                        retained.append(record)
        temporary_path = self.output_path + '.resume_tmp'
        with open(temporary_path, 'w', encoding='utf-8') as handle:
            for record in retained:
                json.dump(record, handle, ensure_ascii=False, allow_nan=False)
                handle.write('\n')
        os.replace(temporary_path, self.output_path)

    @staticmethod
    def _resolve_device(device):
        if device == 'auto':
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        resolved = torch.device(device)
        if resolved.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA was requested for activation monitoring but is unavailable')
        return resolved

    @staticmethod
    def _parse_layer_names(layer_names):
        if layer_names is None:
            return None
        if isinstance(layer_names, str):
            values = [value.strip() for value in layer_names.split(',') if value.strip()]
        else:
            values = [str(value).strip() for value in layer_names if str(value).strip()]
        return tuple(values) if values else None

    @staticmethod
    def _parse_functional_spec(layer, bn, downstream):
        values = (layer, bn, downstream)
        if all(value is None for value in values):
            return None
        if any(value is None or not str(value).strip() for value in values):
            raise ValueError(
                'functional support requires layer, normalization, and downstream module names'
            )
        return {
            'layer': str(layer).strip(),
            'bn': str(bn).strip(),
            'normalization': str(bn).strip(),
            'downstream': str(downstream).strip(),
            'definition': 'resolved_from_normalization_type_at_evaluation',
        }

    @staticmethod
    def _cache_probe_batches(dataloader, max_batches):
        batches = []
        for batch_index, (inputs, targets) in enumerate(dataloader):
            if max_batches and batch_index >= max_batches:
                break
            # Clone on CPU so every model sees exactly the same tensors even if
            # the source loader or its transforms are stateful.
            batches.append((inputs.detach().cpu().clone(), targets.detach().cpu().clone()))
        return batches

    def _selected_modules(self, model):
        named_modules = dict(model.named_modules())
        if self.layer_names is not None:
            missing = [name for name in self.layer_names if name not in named_modules]
            if missing:
                raise ValueError('unknown activation-support layers: %s' % ', '.join(missing))
            selected = OrderedDict((name, named_modules[name]) for name in self.layer_names)
        else:
            selected = OrderedDict(
                (name, module) for name, module in model.named_modules()
                if name and isinstance(module, nn.Conv2d)
            )
        if not selected:
            raise ValueError('no layers were selected for activation-support monitoring')
        return selected

    def _load_shadow_model(self, model):
        """Load a checkpoint into one reusable evaluation-only model.

        Moving the production model CPU -> CUDA -> CPU at every measurement is
        both invasive and unstable with some WSL/CUDA combinations.  A single
        resident shadow model leaves the production model's device, training
        mode, hooks, and optimizer-facing parameter objects untouched.
        """
        if self._shadow_model is None:
            self._shadow_model = copy.deepcopy(model).to(self.device)
            self._shadow_model.requires_grad_(False)
        # load_state_dict copies values into the resident shadow model.  An
        # additional clone here only creates a second full-model CUDA
        # allocation for every client measurement (20 times per FedBN round),
        # which can destabilize WSL's dxg bridge during long runs.
        state_dict = {
            key: value.detach().to(self.device)
            for key, value in model.state_dict().items()
        }
        try:
            self._shadow_model.load_state_dict(state_dict, strict=True)
        except (RuntimeError, ValueError):
            # This monitor normally sees one architecture. Recreate the shadow
            # defensively if a caller switches to another compatible run-time
            # model within the same process.
            self._shadow_model = copy.deepcopy(model).to(self.device)
            self._shadow_model.requires_grad_(False)
            self._shadow_model.load_state_dict(state_dict, strict=True)
        self._shadow_model.eval()
        return self._shadow_model

    def _recalibrate_batch_norm(self, model):
        if not self.calibration_batches:
            raise ValueError('BN recalibration was requested without calibration batches')
        batch_norms = [
            module for module in model.modules()
            if isinstance(module, nn.modules.batchnorm._BatchNorm)
        ]
        if not batch_norms:
            raise ValueError('BN recalibration requires at least one BatchNorm module')

        model.eval()
        original_momenta = {}
        for module in batch_norms:
            original_momenta[module] = module.momentum
            module.reset_running_stats()
            module.momentum = None
            module.train()
        try:
            with torch.no_grad():
                for inputs, _targets in self.calibration_batches:
                    model(inputs.to(self.device))
        finally:
            for module in batch_norms:
                module.momentum = original_momenta[module]
            model.eval()

    def _functional_distribution(self, model, layer_name, energy):
        if self.functional_spec is None:
            return None
        if layer_name != self.functional_spec['layer']:
            return None
        modules = dict(model.named_modules())
        missing = [
            name for name in (
                self.functional_spec['bn'],
                self.functional_spec['downstream'],
            )
            if name not in modules
        ]
        if missing:
            raise ValueError(
                'unknown functional-support modules: %s' % ', '.join(missing)
            )
        bn = modules[self.functional_spec['bn']]
        downstream = modules[self.functional_spec['downstream']]
        if not isinstance(
            bn, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm)
        ):
            raise TypeError(
                'functional-support normalization must be BatchNorm or GroupNorm'
            )
        if not isinstance(downstream, (nn.Linear, nn.Conv2d)):
            raise TypeError('functional-support downstream must be Linear or Conv2d')

        energy = energy.to(dtype=torch.float64)
        gamma_sq = (
            bn.weight.detach().to(device=energy.device, dtype=torch.float64).square()
            if bn.affine else torch.ones_like(energy)
        )
        weight = downstream.weight.detach().to(
            device=energy.device, dtype=torch.float64
        )
        if isinstance(downstream, nn.Linear):
            downstream_sq = weight.square().sum(dim=0)
        else:
            downstream_sq = weight.square().sum(dim=(0, 2, 3))
        if not (energy.numel() == gamma_sq.numel() == downstream_sq.numel()):
            raise ValueError('functional-support channel dimensions do not match')
        if isinstance(bn, nn.modules.batchnorm._BatchNorm):
            if not bn.track_running_stats:
                raise TypeError(
                    'functional-support BatchNorm must track running statistics'
                )
            variance = bn.running_var.detach().to(
                device=energy.device, dtype=torch.float64
            )
            scores = (
                energy * gamma_sq / (variance + float(bn.eps)) * downstream_sq
            )
            definition = (
                'activation_energy * bn_gamma^2 / (running_var + eps) '
                '* downstream_input_weight_l2^2'
            )
        else:
            # GroupNorm has no running statistics.  Its direct post-normalization
            # metric below is primary; this pre-normalization score preserves the
            # same affine/downstream weighting for a descriptive comparison.
            scores = energy * gamma_sq * downstream_sq
            definition = (
                'activation_energy * group_norm_gamma^2 '
                '* downstream_input_weight_l2^2'
            )
        return self._distribution_record(
            scores, score_name='score_sum',
            definition=definition,
        )

    def _downstream_squared_weight(self, model, device):
        modules = dict(model.named_modules())
        downstream_name = self.functional_spec['downstream']
        if downstream_name not in modules:
            raise ValueError(
                'unknown functional-support downstream module: %s' %
                downstream_name
            )
        downstream = modules[downstream_name]
        if not isinstance(downstream, (nn.Linear, nn.Conv2d)):
            raise TypeError('functional-support downstream must be Linear or Conv2d')
        weight = downstream.weight.detach().to(
            device=device, dtype=torch.float64
        )
        if isinstance(downstream, nn.Linear):
            return weight.square().sum(dim=0)
        return weight.square().sum(dim=(0, 2, 3))

    def _frozen_reference_factor(self, model):
        if not self.frozen_reference_functional:
            return None
        modules = dict(model.named_modules())
        bn_name = self.functional_spec['bn']
        if bn_name not in modules:
            raise ValueError('unknown functional-support BN module: %s' % bn_name)
        bn = modules[bn_name]
        if not isinstance(
            bn, (nn.modules.batchnorm._BatchNorm, nn.GroupNorm)
        ):
            raise TypeError(
                'functional-support normalization must be BatchNorm or GroupNorm'
            )
        channels = (
            int(bn.num_features)
            if isinstance(bn, nn.modules.batchnorm._BatchNorm)
            else int(bn.num_channels)
        )
        gamma_sq = (
            bn.weight.detach().to(dtype=torch.float64, device='cpu').square()
            if bn.affine else torch.ones(channels, dtype=torch.float64)
        )
        downstream_sq = self._downstream_squared_weight(
            model, torch.device('cpu')
        )
        if isinstance(bn, nn.modules.batchnorm._BatchNorm):
            variance = bn.running_var.detach().to(
                dtype=torch.float64, device='cpu'
            )
            gamma_sq = gamma_sq / (variance + float(bn.eps))
        return gamma_sq * downstream_sq

    def _post_bn_distribution(self, model, energy):
        if not self.post_bn_functional:
            return None
        energy = energy.to(dtype=torch.float64)
        downstream_sq = self._downstream_squared_weight(
            model, energy.device
        )
        if energy.numel() != downstream_sq.numel():
            raise ValueError('post-BN and downstream channel dimensions do not match')
        return self._distribution_record(
            energy * downstream_sq,
            score_name='score_sum',
            definition=(
                'energy(relu(normalization_output)) '
                '* downstream_input_weight_l2^2'
            ),
        )

    def _distribution_record(self, energy, score_name='energy_sum',
                             definition=None):
        energy = energy.to(dtype=torch.float64)
        energy_total = float(energy.sum().item())
        if not math.isfinite(energy_total) or energy_total <= self.eps:
            q = torch.full_like(energy, 1.0 / max(int(energy.numel()), 1))
            degenerate = True
        else:
            q = energy / energy.sum()
            degenerate = False
        entropy = float((-(q * q.clamp_min(self.eps).log()).sum()).item())
        record = {
            'channels': int(q.numel()),
            score_name: energy_total if math.isfinite(energy_total) else None,
            'entropy': entropy,
            'n_eff': math.exp(entropy),
            'degenerate_energy': degenerate,
        }
        if definition is not None:
            record['definition'] = definition
        if self.include_q_distribution:
            record['q'] = q.detach().cpu().tolist()
        return record

    @staticmethod
    def _output_tensor(output):
        if torch.is_tensor(output):
            return output
        if isinstance(output, (tuple, list)):
            for value in output:
                if torch.is_tensor(value):
                    return value
        raise TypeError('a monitored layer did not return a tensor')

    def evaluate(self, model, round_index, phase, model_id,
                 recovery_from_round=None, bn_recalibrate=False):
        """Evaluate ``model`` and append a measurement record to JSONL."""
        frozen_reference_factor = self._frozen_reference_factor(model)
        evaluation_model = self._load_shadow_model(model)
        if bn_recalibrate:
            self._recalibrate_batch_norm(evaluation_model)
        selected = self._selected_modules(evaluation_model)
        energy_sums = OrderedDict((name, None) for name in selected)
        post_bn_energy = None
        handles = []

        def make_hook(name):
            def hook(_module, _inputs, output):
                activation = self._output_tensor(output).detach().float()
                if activation.ndim < 2:
                    raise ValueError(
                        'monitored layer %s has output rank %d; expected [N, C, ...]' %
                        (name, activation.ndim))
                reduce_dims = (0,) + tuple(range(2, activation.ndim))
                # Keep reductions on the monitor device.  Copying one channel
                # vector to CPU from every hook invocation creates hundreds of
                # WSL GPU mappings per checkpoint and can wedge dxgkrnl during
                # long runs.  Only final scalar diagnostics cross devices.
                batch_energy = activation.square().sum(dim=reduce_dims)
                if energy_sums[name] is None:
                    energy_sums[name] = batch_energy
                else:
                    energy_sums[name].add_(batch_energy)
            return hook

        def post_bn_hook(_module, _inputs, output):
            nonlocal post_bn_energy
            activation = torch.relu(
                self._output_tensor(output).detach().float()
            )
            reduce_dims = (0,) + tuple(range(2, activation.ndim))
            batch_energy = activation.square().sum(dim=reduce_dims)
            if post_bn_energy is None:
                post_bn_energy = batch_energy
            else:
                post_bn_energy.add_(batch_energy)

        correct = 0
        total = 0
        try:
            for name, module in selected.items():
                handles.append(module.register_forward_hook(make_hook(name)))
            if self.post_bn_functional:
                modules = dict(evaluation_model.named_modules())
                bn_name = self.functional_spec['bn']
                if bn_name not in modules:
                    raise ValueError(
                        'unknown post-BN functional module: %s' % bn_name
                    )
                handles.append(
                    modules[bn_name].register_forward_hook(post_bn_hook)
                )

            with torch.no_grad():
                for inputs, targets in self.probe_batches:
                    inputs = inputs.to(self.device)
                    targets = targets.to(device=self.device, dtype=torch.int64)
                    logits = evaluation_model(inputs)
                    if isinstance(logits, (tuple, list)):
                        logits = logits[0]
                    predictions = logits.argmax(dim=1)
                    correct += int((predictions == targets).sum().item())
                    total += int(targets.shape[0])
        finally:
            for handle in handles:
                handle.remove()

        layers = OrderedDict()
        for name, energy in energy_sums.items():
            if energy is None:
                raise RuntimeError('monitored layer %s was not executed' % name)
            layer_record = self._distribution_record(energy)
            functional = self._functional_distribution(
                evaluation_model, name, energy
            )
            if functional is not None:
                layer_record['functional'] = functional
                if self.frozen_reference_functional:
                    factor = frozen_reference_factor.to(
                        device=energy.device, dtype=torch.float64
                    )
                    if factor.numel() != energy.numel():
                        raise ValueError(
                            'frozen-reference channel dimensions do not match'
                        )
                    layer_record['frozen_reference_functional'] = (
                        self._distribution_record(
                            energy.to(dtype=torch.float64) * factor,
                            score_name='score_sum',
                            definition=(
                                'activation_energy * frozen_source_norm_gain^2 '
                                '* frozen_source_downstream_weight_l2^2'
                            ),
                        )
                    )
                if self.post_bn_functional:
                    if post_bn_energy is None:
                        raise RuntimeError(
                            'post-BN functional module was not executed'
                        )
                    layer_record['post_bn_functional'] = (
                        self._post_bn_distribution(
                            evaluation_model, post_bn_energy
                        )
                    )
            layers[name] = layer_record

        record = {
            'record_type': 'measurement',
            'round': int(round_index),
            'phase': phase,
            'model_id': str(model_id),
            'recovery_from_round': (
                None if recovery_from_round is None else int(recovery_from_round)
            ),
            'probe_accuracy': correct / float(total),
            'probe_examples': total,
            'bn_recalibrated': bool(bn_recalibrate),
            'layers': layers,
        }
        self.write(record)
        return record

    def write(self, record):
        with open(self.output_path, 'a', encoding='utf-8') as handle:
            json.dump(record, handle, ensure_ascii=False, allow_nan=False)
            handle.write('\n')

    def write_round_summary(self, round_index, client_records, global_record,
                            client_weights, pre_global_record=None):
        """Write the aggregation support-collapse gap and recovery deltas."""
        if set(client_records) != set(client_weights):
            raise ValueError('client records and aggregation weights do not match')
        weight_sum = sum(float(value) for value in client_weights.values())
        if weight_sum <= 0:
            raise ValueError('aggregation weights must have positive sum')
        weights = {key: float(value) / weight_sum for key, value in client_weights.items()}

        layer_names = list(global_record['layers'])
        gap_by_layer = OrderedDict()
        for layer_name in layer_names:
            weighted_local = sum(
                weights[client_id] * client_records[client_id]['layers'][layer_name]['n_eff']
                for client_id in client_records
            )
            global_n_eff = global_record['layers'][layer_name]['n_eff']
            gap_by_layer[layer_name] = {
                'weighted_local_n_eff': weighted_local,
                'global_n_eff': global_n_eff,
                'g_asc': weighted_local - global_n_eff,
            }
            metric_names = (
                ('functional', 'functional'),
                ('post_bn_functional', 'post_bn_functional'),
                (
                    'frozen_reference_functional',
                    'frozen_reference_functional',
                ),
            )
            for record_key, output_prefix in metric_names:
                client_values = [
                    client_records[client_id]['layers'][layer_name].get(
                        record_key
                    )
                    for client_id in client_records
                ]
                global_value = global_record['layers'][layer_name].get(record_key)
                if global_value is None or not all(
                    value is not None for value in client_values
                ):
                    continue
                weighted_local_value = sum(
                    weights[client_id] *
                    client_records[client_id]['layers'][layer_name][record_key]['n_eff']
                    for client_id in client_records
                )
                gap_by_layer[layer_name].update({
                    'weighted_local_%s_n_eff' % output_prefix:
                        weighted_local_value,
                    'global_%s_n_eff' % output_prefix:
                        global_value['n_eff'],
                    '%s_g_asc' % output_prefix:
                        weighted_local_value - global_value['n_eff'],
                })

        recovery_by_client = OrderedDict()
        if pre_global_record is not None:
            for client_id, client_record in client_records.items():
                recovery_by_client[str(client_id)] = {
                    'probe_accuracy_delta': (
                        client_record['probe_accuracy'] - pre_global_record['probe_accuracy']
                    ),
                    'n_eff_delta': {
                        layer_name: (
                            client_record['layers'][layer_name]['n_eff'] -
                            pre_global_record['layers'][layer_name]['n_eff']
                        )
                        for layer_name in layer_names
                    },
                }

        weighted_local_probe_accuracy = sum(
            weights[client_id] *
            float(client_records[client_id]['probe_accuracy'])
            for client_id in client_records
        )
        post_aggregation_probe_accuracy = float(
            global_record['probe_accuracy']
        )
        summary = {
            'record_type': 'round_summary',
            'round': int(round_index),
            'client_weights': {str(key): value for key, value in weights.items()},
            'aggregation_accuracy': {
                'evaluation_distribution': 'fixed_probe',
                'probe_examples': int(global_record['probe_examples']),
                'weighted_local_probe_accuracy':
                    weighted_local_probe_accuracy,
                'post_aggregation_probe_accuracy':
                    post_aggregation_probe_accuracy,
                # Positive means that parameter aggregation reduced accuracy
                # relative to the weighted post-local client checkpoints.
                'aggregation_probe_accuracy_drop': (
                    weighted_local_probe_accuracy -
                    post_aggregation_probe_accuracy
                ),
            },
            'g_asc_by_layer': gap_by_layer,
            'recovery_from_pre_local_global': recovery_by_client,
        }
        self.write(summary)
        return summary

    def write_bn_recalibration_summary(self, round_index, raw_record,
                                       recalibrated_record,
                                       round_summary=None):
        if list(raw_record['layers']) != list(recalibrated_record['layers']):
            raise ValueError('raw and recalibrated records use different layers')
        layer_deltas = OrderedDict()
        for layer_name in raw_record['layers']:
            raw_layer = raw_record['layers'][layer_name]
            recal_layer = recalibrated_record['layers'][layer_name]
            layer_delta = {
                'raw_n_eff_before': raw_layer['n_eff'],
                'raw_n_eff_after': recal_layer['n_eff'],
                'raw_n_eff_delta': recal_layer['n_eff'] - raw_layer['n_eff'],
            }
            if (
                raw_layer.get('functional') is not None and
                recal_layer.get('functional') is not None
            ):
                raw_functional = raw_layer['functional']['n_eff']
                recal_functional = recal_layer['functional']['n_eff']
                layer_delta.update({
                    'functional_n_eff_before': raw_functional,
                    'functional_n_eff_after': recal_functional,
                    'functional_n_eff_delta': recal_functional - raw_functional,
                })
            for record_key, output_prefix in (
                ('post_bn_functional', 'post_bn_functional'),
                (
                    'frozen_reference_functional',
                    'frozen_reference_functional',
                ),
            ):
                if (
                    raw_layer.get(record_key) is None or
                    recal_layer.get(record_key) is None
                ):
                    continue
                before = raw_layer[record_key]['n_eff']
                after = recal_layer[record_key]['n_eff']
                layer_delta.update({
                    '%s_n_eff_before' % output_prefix: before,
                    '%s_n_eff_after' % output_prefix: after,
                    '%s_n_eff_delta' % output_prefix: after - before,
                })
            layer_deltas[layer_name] = layer_delta
        summary = {
            'record_type': 'bn_recalibration_summary',
            'round': int(round_index),
            'probe_accuracy_before': raw_record['probe_accuracy'],
            'probe_accuracy_after': recalibrated_record['probe_accuracy'],
            'probe_accuracy_delta': (
                recalibrated_record['probe_accuracy'] -
                raw_record['probe_accuracy']
            ),
            'layers': layer_deltas,
        }
        if round_summary is not None:
            aggregation_accuracy = round_summary.get(
                'aggregation_accuracy'
            )
            if aggregation_accuracy is None:
                raise ValueError(
                    'round summary is missing aggregation_accuracy'
                )
            weighted_local = float(
                aggregation_accuracy['weighted_local_probe_accuracy']
            )
            before_drop = weighted_local - float(
                raw_record['probe_accuracy']
            )
            after_drop = weighted_local - float(
                recalibrated_record['probe_accuracy']
            )
            summary['aggregation_accuracy'] = {
                'evaluation_distribution': 'fixed_probe',
                'probe_examples': int(raw_record['probe_examples']),
                'weighted_local_probe_accuracy': weighted_local,
                'aggregation_probe_accuracy_drop_before': before_drop,
                'aggregation_probe_accuracy_drop_after': after_drop,
                # Positive means recalibration recovered aggregation damage.
                'aggregation_probe_accuracy_drop_recovery':
                    before_drop - after_drop,
            }
        self.write(summary)
        return summary
