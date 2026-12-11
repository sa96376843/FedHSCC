# *************************************************************************
# This file may have been modified by Bytedance Inc. (鈥淏ytedance Inc.'s Mo-
# difications鈥?. All Bytedance Inc.'s Modifications are Copyright (2023) B-
# ytedance Inc..  
# *************************************************************************

# Code ported from https://github.com/QinbinLi/MOON/blob/main/main.py

# =========================================================================
# MODIFICATIONS by Jianhang Feng on 2026-04-05
# - Added timing functionality to measure per-round communication time
# - Integrated FedHSCC loss functions into local training
# - Added command-line arguments for FedHSCC
# =========================================================================

import os
import time  # Added: import time module for timing
import gc
import json
import copy
import random
import numpy as np
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.optim as optim

from .activation_support import ActivationSupportMonitor

import sys

sys.path.insert(0, '../')
from utils import compute_accuracy
from loss import FedDecorrLoss
from loss import FedHSCCLoss


class FedAvg:

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        self.args = args
        self.appr_args = appr_args
        self.logger = logger
        self.party_list_rounds = party_list_rounds
        self.party2nets = party2nets
        self.global_net = global_net
        self.party2loaders = party2loaders
        self.global_train_dl = global_train_dl
        self.test_dl = test_dl
        self.fedbn = bool(getattr(self.appr_args, 'fedbn', False))
        self.bn_state_keys = self._batch_norm_state_keys(self.global_net)
        if self.fedbn and not self.bn_state_keys:
            raise ValueError('--fedbn requires a model containing BatchNorm')
        if (
            self.fedbn and
            getattr(self.appr_args, 'as_bn_recalibration', False)
        ):
            raise ValueError(
                'FedBN control must not combine personalized BN with '
                '--as_bn_recalibration'
            )
        self.train_device = self._resolve_train_device(
            getattr(self.appr_args, 'train_device', 'cuda')
        )
        self.resume_path = (
            getattr(self.appr_args, 'resume_path', None) or
            os.path.join(
                self.args.ckptdir, self.args.approach,
                'resume_' + self.args.log_file_name + '.pth',
            )
        )
        self.start_comm_round = 0
        self.resume_kind = None
        self.resume_payload = self._discover_resume()
        self.keep_models_on_train_device = (
            getattr(self.appr_args, 'keep_clients_cuda', False) and
            self.train_device.type == 'cuda'
        )
        if self.keep_models_on_train_device:
            # Establish and synchronize a tiny CUDA allocation before moving
            # eleven complete models.  On WSL this avoids making the first
            # large model transfer double as dxg/CUDA context initialization.
            warmup = torch.ones(1, device=self.train_device)
            warmup.add_(1)
            torch.cuda.synchronize(self.train_device)
            del warmup
            self.global_net.to(self.train_device)
            for net in self.party2nets.values():
                net.to(self.train_device)
        self.activation_monitor = self._build_activation_monitor()
        self._apply_resume()

    # function that processing the special arguments of current method
    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--feddecorr', action='store_true',
                            help='whether to use FedDecorr')
        parser.add_argument('--feddecorr_coef', type=float, default=0.1,
                            help='coefficient of the FedDecorr loss')
        parser.add_argument('--fedbn', action='store_true',
                            help='keep BatchNorm parameters and running statistics local')
        parser.add_argument('--hscc', action='store_true',
                            help='whether to use HSCC regularization')
        parser.add_argument('--hscc_beta', type=float, default=5,
                            help='weight for weak-correlation L1 penalty')
        parser.add_argument('--hscc_gamma', type=float, default=10,
                            help='weight for strong-correlation squared penalty')
        parser.add_argument('--hscc_tau', type=float, default=0.75,
                            help='tau of the FedHSCC loss')
        parser.add_argument('--tac_mode', type=str, default='full',
                            choices=('diagnose', 'fixed', 'gate', 'project', 'full'),
                            help='FedTAC-HSCC update: diagnostic FedHSCC, fixed, risk gate, projection, or gate+projection')
        parser.add_argument('--tac_monitor_layers', type=str,
                            default='layers.16,penultimate',
                            help='comma-separated representations used for task-HSCC conflict diagnostics')
        parser.add_argument('--tac_apply_layers', type=str,
                            default=None,
                            help='comma-separated monitored representations whose HSCC gradients update the model; diagnose defaults to penultimate, other modes default to all monitored layers')
        parser.add_argument('--tac_lambda', type=float, default=1.0,
                            help='base strength of the applied HSCC gradient')
        parser.add_argument('--tac_lambda_min', type=float, default=0.0,
                            help='minimum adaptive HSCC gradient multiplier')
        parser.add_argument('--tac_lambda_max', type=float, default=10.0,
                            help='maximum adaptive HSCC gradient multiplier')
        parser.add_argument('--tac_gate_floor', type=float, default=0.0,
                            help='collapse risk below this value disables HSCC')
        parser.add_argument('--tac_gate_power', type=float, default=1.0,
                            help='power applied to normalized collapse risk')
        parser.add_argument('--tac_rank_normalizer', type=str, default='batch',
                            choices=('batch', 'ambient'),
                            help='normalize effective rank by min(channels,batch-1) or channels')
        parser.add_argument('--tac_diagnostics_output', type=str, default=None,
                            help='FedTAC-HSCC batch diagnostic JSONL path')
        parser.add_argument('--tac_diagnostic_batches_per_epoch', type=int,
                            default=1,
                            help='number of leading batches diagnosed per client epoch; 0 diagnoses every batch')
        parser.add_argument('--skip_local_eval', action='store_true',
                            help='skip per-client pre/post local accuracy evaluation to reduce CUDA/native memory pressure')
        parser.add_argument('--quiet_client_logs', action='store_true',
                            help='suppress repetitive per-client local-training log lines')
        parser.add_argument('--progress_interval', type=int, default=0,
                            help='emit one concise progress heartbeat every N clients; 0 disables it')
        parser.add_argument('--auto_resume', action='store_true',
                            help='resume this run automatically from its latest atomic checkpoint')
        parser.add_argument('--resume_path', type=str, default=None,
                            help='override the per-run atomic resume checkpoint path')
        parser.add_argument('--checkpoint_interval', type=int, default=10,
                            help='save an atomic resume checkpoint every N completed rounds')
        parser.add_argument('--safe_local_eval', action='store_true',
                            help='run per-client pre/post local accuracy evaluation on CPU for native stability')
        parser.add_argument('--train_device', type=str, default='cuda',
                            help='device used for local training and global evaluation: cuda, cpu, or auto')
        parser.add_argument('--keep_clients_cuda', action='store_true',
                            help='keep client models resident on CUDA to reduce repeated WSL CPU/GPU model transfers')
        parser.add_argument('--cuda_diagnostics', action='store_true',
                            help='log CUDA memory around clients and rounds')
        parser.add_argument('--cuda_gc_each_client', action='store_true',
                            help='run Python GC and empty CUDA cache after each local client')
        parser.add_argument('--cuda_gc_each_round', action='store_true',
                            help='run Python GC and empty CUDA cache after each communication round')
        parser.add_argument('--cuda_sync_debug', action='store_true',
                            help='synchronize CUDA before memory diagnostics for easier crash localization')
        parser.add_argument('--activation_support_monitor', action='store_true',
                            help='record read-only channel activation-support diagnostics on a fixed probe set')
        parser.add_argument('--as_probe_batches', type=int, default=4,
                            help='number of fixed test-loader batches used as the public probe set; 0 uses all batches')
        parser.add_argument('--as_device', type=str, default='auto',
                            help='device for activation-support evaluation: auto, cpu, cuda, or a torch device string')
        parser.add_argument('--as_layers', type=str, default=None,
                            help='comma-separated module names to monitor; default monitors every Conv2d output')
        parser.add_argument('--as_output', type=str, default=None,
                            help='activation-support JSONL path; defaults inside --logdir')
        parser.add_argument('--as_store_q', action='store_true',
                            help='store full per-channel q distributions in JSONL; off by default to keep long runs compact')
        parser.add_argument('--as_functional_layer', type=str, default=None,
                            help='layer whose activation energy is converted to functional support')
        parser.add_argument('--as_functional_bn', type=str, default=None,
                            help='BatchNorm module following --as_functional_layer')
        parser.add_argument('--as_functional_downstream', type=str, default=None,
                            help='Linear/Conv2d module consuming the functional channel')
        parser.add_argument('--as_post_bn_functional', action='store_true',
                            help='measure downstream-weighted ReLU(BN output) support directly')
        parser.add_argument('--as_frozen_reference_functional',
                            action='store_true',
                            help='also score pre-BN energy with source-model BN/downstream factors frozen')
        parser.add_argument('--as_bn_recalibration', action='store_true',
                            help='evaluate an isolated BN-recalibrated shadow model after aggregation')
        parser.add_argument('--as_bn_calibration_batches', type=int, default=8,
                            help='fixed global-train batches used only for shadow-model BN recalibration')

        return parser.parse_args(extra_args)

    @staticmethod
    def _resolve_train_device(device):
        if device == 'auto':
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        resolved = torch.device(device)
        if resolved.type == 'cuda' and not torch.cuda.is_available():
            raise ValueError('CUDA was requested for training but is unavailable')
        if resolved.type == 'cuda' and resolved.index is None:
            resolved = torch.device('cuda', torch.cuda.current_device())
        return resolved

    def _build_activation_monitor(self):
        if not getattr(self.appr_args, 'activation_support_monitor', False):
            return None
        output_path = getattr(self.appr_args, 'as_output', None)
        if output_path is None:
            output_path = os.path.join(
                self.args.logdir,
                'activation_support_%s.jsonl' % self.args.log_file_name,
            )
        monitor = ActivationSupportMonitor(
            dataloader=self.test_dl,
            output_path=output_path,
            max_batches=int(self.appr_args.as_probe_batches),
            device=self.appr_args.as_device,
            layer_names=self.appr_args.as_layers,
            logger=self.logger,
            include_q_distribution=getattr(self.appr_args, 'as_store_q', False),
            append=(self.resume_payload is not None),
            functional_layer=getattr(
                self.appr_args, 'as_functional_layer', None
            ),
            functional_bn=getattr(self.appr_args, 'as_functional_bn', None),
            functional_downstream=getattr(
                self.appr_args, 'as_functional_downstream', None
            ),
            post_bn_functional=getattr(
                self.appr_args, 'as_post_bn_functional', False
            ),
            frozen_reference_functional=getattr(
                self.appr_args, 'as_frozen_reference_functional', False
            ),
            calibration_dataloader=(
                self.global_train_dl
                if getattr(self.appr_args, 'as_bn_recalibration', False)
                else None
            ),
            calibration_batches=(
                int(self.appr_args.as_bn_calibration_batches)
                if getattr(self.appr_args, 'as_bn_recalibration', False)
                else 0
            ),
        )
        if self.resume_payload is None:
            monitor.write({
                'record_type': 'experiment',
                'dataset': self.args.dataset,
                'model': self.args.model,
                'approach': self.args.approach,
                'partition': self.args.partition,
                'alpha': float(self.args.alpha),
                'local_epochs': int(self.args.epochs),
                'communication_rounds': int(self.args.n_comm_round),
                'parties': int(self.args.n_parties),
                'sample_fraction': float(self.args.sample_fraction),
                'seed': int(self.args.init_seed),
                'fedbn': self.fedbn,
                'functional_support': monitor.functional_spec,
                'bn_recalibration': bool(
                    getattr(self.appr_args, 'as_bn_recalibration', False)
                ),
            })
        self.logger.info(
            'Activation-support monitor enabled: output=%s probe_batches=%d device=%s layers=%s store_q=%s' %
            (output_path, len(monitor.probe_batches), str(monitor.device),
             str(monitor.layer_names or 'all_conv2d'),
             str(getattr(self.appr_args, 'as_store_q', False)))
        )
        return monitor

    def _activation_output_path(self):
        output_path = getattr(self.appr_args, 'as_output', None)
        if output_path is not None:
            return output_path
        return os.path.join(
            self.args.logdir,
            'activation_support_%s.jsonl' % self.args.log_file_name,
        )

    @staticmethod
    def _load_checkpoint(path):
        try:
            return torch.load(path, map_location='cpu', weights_only=False)
        except TypeError:
            return torch.load(path, map_location='cpu')

    def _checkpoint_signature(self):
        signature = {
            'dataset': self.args.dataset,
            'model': self.args.model,
            'approach': self.args.approach,
            'partition': self.args.partition,
            'alpha': float(self.args.alpha),
            'local_epochs': int(self.args.epochs),
            'parties': int(self.args.n_parties),
            'sample_fraction': float(self.args.sample_fraction),
            'seed': int(self.args.init_seed),
            'original_hscc_no_half': True,
            'hscc': bool(self.appr_args.hscc),
            'feddecorr': bool(self.appr_args.feddecorr),
            'hscc_beta': float(self.appr_args.hscc_beta),
            'hscc_gamma': float(self.appr_args.hscc_gamma),
            'hscc_percentile': float(self.appr_args.hscc_tau),
            'feddecorr_coef': float(self.appr_args.feddecorr_coef),
            'learning_rate': float(self.args.lr),
            'weight_decay': float(self.args.weight_decay),
            'momentum': float(self.args.rho),
            'batch_size': int(self.args.batch_size),
            'auto_aug': bool(self.args.auto_aug),
        }
        if self.fedbn:
            signature['fedbn'] = True
        return signature

    def _extra_resume_state(self):
        """Return method-specific state stored in the atomic checkpoint."""
        return None

    def _restore_extra_resume_state(self, state):
        """Restore method-specific state after the global model is loaded."""
        return

    @staticmethod
    def _batch_norm_state_keys(model):
        keys = set()
        for name, module in model.named_modules():
            if not isinstance(module, nn.modules.batchnorm._BatchNorm):
                continue
            prefix = name + '.' if name else ''
            for key in module.state_dict():
                keys.add(prefix + key)
        return keys

    def _load_global_non_bn(self, net):
        local_state = net.state_dict()
        global_state = self.global_net.state_dict()
        for key in local_state:
            if key not in self.bn_state_keys:
                local_state[key] = global_state[key]
        net.load_state_dict(local_state)

    def _sync_global_non_bn(self, nets):
        for net in nets.values():
            self._load_global_non_bn(net)

    def _client_bn_states(self):
        return {
            int(party_id): {
                key: value.detach().cpu().clone()
                for key, value in net.state_dict().items()
                if key in self.bn_state_keys
            }
            for party_id, net in self.party2nets.items()
        }

    def _restore_client_bn_states(self, client_states):
        if client_states is None:
            raise ValueError('FedBN resume checkpoint lacks client_bn_states')
        for party_id, net in self.party2nets.items():
            if int(party_id) not in client_states:
                raise ValueError(
                    'FedBN resume checkpoint lacks BN state for client %s' %
                    str(party_id)
                )
            state = net.state_dict()
            state.update(client_states[int(party_id)])
            net.load_state_dict(state)

    @staticmethod
    def _last_complete_round(output_path):
        last_round = -1
        if not os.path.isfile(output_path):
            return last_round
        with open(output_path, 'r', encoding='utf-8') as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except (TypeError, ValueError):
                    continue
                if record.get('record_type') == 'round_summary':
                    last_round = max(last_round, int(record['round']))
        return last_round

    def _discover_resume(self):
        if not getattr(self.appr_args, 'auto_resume', False):
            return None
        if os.path.isfile(self.resume_path):
            payload = self._load_checkpoint(self.resume_path)
            self.resume_kind = 'atomic'
            return payload

        legacy_path = os.path.join(
            self.args.ckptdir, self.args.approach,
            'globalmodel_' + self.args.log_file_name + '.pth',
        )
        if self.fedbn:
            # A legacy global-only checkpoint cannot reconstruct personalized
            # client BN states.
            return None
        if not os.path.isfile(legacy_path):
            return None
        last_complete = self._last_complete_round(self._activation_output_path())
        save_interval = max(1, int(self.args.save_interval))
        next_round = ((last_complete + 1) // save_interval) * save_interval
        if next_round <= 0:
            return None
        self.resume_kind = 'legacy'
        return {
            'format_version': 0,
            'next_round': next_round,
            'global_model': self._load_checkpoint(legacy_path),
            'signature': self._checkpoint_signature(),
        }

    def _apply_resume(self):
        if self.resume_payload is None:
            return
        expected = self._checkpoint_signature()
        actual = self.resume_payload.get('signature', expected)
        if actual != expected:
            raise ValueError(
                'resume checkpoint configuration mismatch: expected=%s actual=%s' %
                (expected, actual)
            )
        self.global_net.load_state_dict(self.resume_payload['global_model'])
        if self.fedbn:
            self._restore_client_bn_states(
                self.resume_payload.get('client_bn_states')
            )
        self.start_comm_round = int(self.resume_payload['next_round'])
        self._restore_extra_resume_state(
            self.resume_payload.get('extra_state')
        )
        if self.activation_monitor is not None:
            self.activation_monitor.truncate_from_round(self.start_comm_round)
            self.activation_monitor.write({
                'record_type': 'resume',
                'resume_kind': self.resume_kind,
                'next_round': self.start_comm_round,
                'target_rounds': int(self.args.n_comm_round),
            })

        if self.resume_kind == 'atomic':
            random.setstate(self.resume_payload['python_rng_state'])
            np.random.set_state(self.resume_payload['numpy_rng_state'])
            torch.set_rng_state(self.resume_payload['torch_rng_state'])
            cuda_rng_state = self.resume_payload.get('cuda_rng_state')
            if cuda_rng_state is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(cuda_rng_state)
        if self.start_comm_round >= self.args.n_comm_round:
            message = (
                '[resume] %s checkpoint shows this configuration is already '
                'complete (%d/%d rounds)' %
                (self.resume_kind, self.start_comm_round,
                 self.args.n_comm_round)
            )
        else:
            message = (
                '[resume] %s checkpoint loaded; continuing at round %d/%d' %
                (self.resume_kind, self.start_comm_round + 1,
                 self.args.n_comm_round)
            )
        self.logger.info(message)
        print(message, flush=True)

    def _save_resume_checkpoint(self, next_round):
        interval = max(1, int(self.appr_args.checkpoint_interval))
        if next_round % interval != 0 and next_round != self.args.n_comm_round:
            return
        cpu_state = {
            key: value.detach().cpu().clone()
            for key, value in self.global_net.state_dict().items()
        }
        payload = {
            'format_version': 1,
            'next_round': int(next_round),
            'global_model': cpu_state,
            'signature': self._checkpoint_signature(),
            'python_rng_state': random.getstate(),
            'numpy_rng_state': np.random.get_state(),
            'torch_rng_state': torch.get_rng_state(),
            'cuda_rng_state': (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available() else None
            ),
        }
        if self.fedbn:
            payload['client_bn_states'] = self._client_bn_states()
        extra_state = self._extra_resume_state()
        if extra_state is not None:
            payload['extra_state'] = extra_state
        os.makedirs(os.path.dirname(os.path.abspath(self.resume_path)), exist_ok=True)
        temporary_path = self.resume_path + '.tmp'
        torch.save(payload, temporary_path)
        os.replace(temporary_path, self.resume_path)
        self.logger.info(
            'Atomic resume checkpoint saved: next_round=%d path=%s' %
            (next_round, self.resume_path)
        )

    def _measure_activation_support(self, model, comm_round, phase, model_id,
                                    recovery_from_round=None):
        if self.activation_monitor is None:
            return None
        record = self.activation_monitor.evaluate(
            model=model,
            round_index=comm_round,
            phase=phase,
            model_id=model_id,
            recovery_from_round=recovery_from_round,
        )
        mean_n_eff = sum(
            layer['n_eff'] for layer in record['layers'].values()
        ) / len(record['layers'])
        functional_values = [
            layer['functional']['n_eff']
            for layer in record['layers'].values()
            if layer.get('functional') is not None
        ]
        functional_log = (
            ' functional_n_eff=%.6f' %
            (sum(functional_values) / len(functional_values))
            if functional_values else ''
        )
        post_bn_values = [
            layer['post_bn_functional']['n_eff']
            for layer in record['layers'].values()
            if layer.get('post_bn_functional') is not None
        ]
        post_bn_log = (
            ' post_bn_functional_n_eff=%.6f' %
            (sum(post_bn_values) / len(post_bn_values))
            if post_bn_values else ''
        )
        self.logger.info(
            'Activation support round=%d phase=%s model=%s probe_acc=%.6f '
            'mean_n_eff=%.6f%s%s' %
            (comm_round, phase, str(model_id), record['probe_accuracy'],
             mean_n_eff, functional_log, post_bn_log)
        )
        return record

    def _fedavg_weights(self, nets_this_round):
        total_data_points = sum(
            len(self.party2loaders[party_id].dataset) for party_id in nets_this_round
        )
        return {
            party_id: len(self.party2loaders[party_id].dataset) / float(total_data_points)
            for party_id in nets_this_round
        }

    def _extra_local_loss(self, net, out, features, target, party_id):
        return None

    def _compute_local_accuracy(self, net, dataloader, restore_cuda):
        if getattr(self.appr_args, 'safe_local_eval', False):
            net.to('cpu')
            acc, loss = compute_accuracy(net, dataloader)
            if restore_cuda:
                net.to(self.train_device)
            return acc, loss
        return compute_accuracy(net, dataloader)

    def _maybe_cuda_sync(self):
        if getattr(self.appr_args, 'cuda_sync_debug', False) and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _log_cuda_memory(self, tag):
        if not getattr(self.appr_args, 'cuda_diagnostics', False):
            return
        if not torch.cuda.is_available():
            self.logger.info('CUDA memory %s: cuda_unavailable' % tag)
            return
        self._maybe_cuda_sync()
        allocated = torch.cuda.memory_allocated() / (1024 ** 2)
        reserved = torch.cuda.memory_reserved() / (1024 ** 2)
        max_allocated = torch.cuda.max_memory_allocated() / (1024 ** 2)
        max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 2)
        self.logger.info(
            'CUDA memory %s: allocated_mb=%.2f reserved_mb=%.2f '
            'max_allocated_mb=%.2f max_reserved_mb=%.2f' %
            (tag, allocated, reserved, max_allocated, max_reserved)
        )

    def _release_cuda_memory(self, tag=None):
        gc.collect()
        if torch.cuda.is_available():
            self._maybe_cuda_sync()
            torch.cuda.empty_cache()
        if tag is not None:
            self._log_cuda_memory(tag)

    def _weighted_support_record(self, records, weights, round_index, phase):
        """Represent FedBN's set of personalized global models by weighted means."""
        if not records:
            raise ValueError('cannot aggregate empty activation-support records')
        first = next(iter(records.values()))
        combined = copy.deepcopy(first)
        combined['record_type'] = 'fedbn_personalized_aggregate'
        combined['round'] = int(round_index)
        combined['phase'] = phase
        combined['model_id'] = 'weighted_personalized_clients'
        combined['probe_accuracy'] = sum(
            weights[party_id] * records[party_id]['probe_accuracy']
            for party_id in records
        )
        metric_names = (
            'functional',
            'post_bn_functional',
            'frozen_reference_functional',
        )
        for layer_name, layer in combined['layers'].items():
            layer['n_eff'] = sum(
                weights[party_id] *
                records[party_id]['layers'][layer_name]['n_eff']
                for party_id in records
            )
            for metric_name in metric_names:
                if metric_name not in layer:
                    continue
                layer[metric_name]['n_eff'] = sum(
                    weights[party_id] *
                    records[party_id]['layers'][layer_name][metric_name]['n_eff']
                    for party_id in records
                )
        if self.activation_monitor is not None:
            self.activation_monitor.write(combined)
        return combined

    def _measure_fedbn_personalized(self, nets, comm_round):
        records = {}
        for party_id, net in nets.items():
            records[party_id] = self._measure_activation_support(
                net,
                comm_round,
                'post_aggregation_personalized_client',
                party_id,
            )
        weights = self._fedavg_weights(nets)
        return self._weighted_support_record(
            records,
            weights,
            comm_round,
            'post_aggregation_personalized_weighted',
        )

    def _evaluate_fedbn_personalized(self, nets):
        weights = self._fedavg_weights(nets)
        train_acc = 0.0
        train_loss = 0.0
        test_acc = 0.0
        test_loss = 0.0
        for party_id, net in nets.items():
            local_acc, local_loss = compute_accuracy(
                net, self.party2loaders[party_id]
            )
            global_acc, global_loss = compute_accuracy(net, self.test_dl)
            weight = weights[party_id]
            train_acc += weight * local_acc
            train_loss += weight * local_loss
            test_acc += weight * global_acc
            test_loss += weight * global_loss
        return train_acc, train_loss, test_acc, test_loss

    # function that executing the federated training
    def run_fed(self):
        # Added: list to store per-round time
        round_times = []

        for comm_round in range(self.start_comm_round, self.args.n_comm_round):
            execution_limit = getattr(self.args, 'execution_round_limit', None)
            if execution_limit is not None and comm_round >= execution_limit:
                print('[paused] execution limit reached; resume checkpoint retained', flush=True)
                break
            # Added: if timing is enabled, record start time of this round
            if getattr(self.args, 'measure_time', False):
                round_start = time.perf_counter()

            self.logger.info("in comm round:" + str(comm_round))
            if self.appr_args.progress_interval > 0:
                print('[progress] round %d/%d started' %
                      (comm_round + 1, self.args.n_comm_round), flush=True)
            self._log_cuda_memory('round_%d_start' % comm_round)

            # Time point 1: the global checkpoint immediately before it is sent
            # to clients.  All support measurements use the same cached probe.
            pre_global_support = (
                None if self.fedbn else self._measure_activation_support(
                    self.global_net, comm_round, 'pre_local_global', 'global'
                )
            )

            # do local training on each party
            nets_this_round = self.local_training(comm_round)
            self._log_cuda_memory('round_%d_after_local' % comm_round)

            # Time points 2 and 4: post-local client checkpoints.  From round 1
            # onward the same record is also the recovery state from the
            # preceding round's aggregated global checkpoint.
            client_support = {}
            if self.activation_monitor is not None:
                support_total = len(nets_this_round)
                for support_index, (party_id, net) in enumerate(nets_this_round.items()):
                    client_support[party_id] = self._measure_activation_support(
                        net, comm_round, 'post_local_client', party_id,
                        recovery_from_round=(comm_round - 1 if comm_round > 0 else None),
                    )
                    progress_interval = self.appr_args.progress_interval
                    if (
                        progress_interval > 0 and
                        ((support_index + 1) % progress_interval == 0 or
                         support_index + 1 == support_total)
                    ):
                        print('[progress] round %d activation support %d/%d clients' %
                              (comm_round + 1, support_index + 1, support_total),
                              flush=True)

            # conduct global aggregation
            self.global_aggregation(nets_this_round)
            if self.fedbn:
                # Personalized FedBN inference combines the newly aggregated
                # non-BN weights with every client's retained local BN state.
                self._sync_global_non_bn(nets_this_round)
            self._log_cuda_memory('round_%d_after_aggregation' % comm_round)

            # Time point 3: the checkpoint immediately after parameter
            # averaging, before any further training or BN recalibration.
            post_global_support = (
                self._measure_fedbn_personalized(
                    nets_this_round, comm_round
                )
                if self.fedbn and self.activation_monitor is not None
                else self._measure_activation_support(
                    self.global_net,
                    comm_round,
                    'post_aggregation_global',
                    'global',
                )
            )
            if self.activation_monitor is not None:
                summary = self.activation_monitor.write_round_summary(
                    round_index=comm_round,
                    client_records=client_support,
                    global_record=post_global_support,
                    client_weights=self._fedavg_weights(nets_this_round),
                    pre_global_record=(
                        pre_global_support
                        if comm_round > 0 and pre_global_support is not None
                        else None
                    ),
                )
                mean_gap = sum(
                    layer['g_asc'] for layer in summary['g_asc_by_layer'].values()
                ) / len(summary['g_asc_by_layer'])
                self.logger.info(
                    'Activation support round=%d mean_G_ASC=%.6f' %
                    (comm_round, mean_gap)
                )
                if (
                    getattr(self.appr_args, 'as_bn_recalibration', False) and
                    not self.fedbn
                ):
                    bn_recalibrated_support = self.activation_monitor.evaluate(
                        model=self.global_net,
                        round_index=comm_round,
                        phase='post_aggregation_bn_recalibrated',
                        model_id='global',
                        bn_recalibrate=True,
                    )
                    bn_summary = (
                        self.activation_monitor.write_bn_recalibration_summary(
                            round_index=comm_round,
                            raw_record=post_global_support,
                            recalibrated_record=bn_recalibrated_support,
                            round_summary=summary,
                        )
                    )
                    self.logger.info(
                        'BN recalibration round=%d probe_acc_delta=%+.6f '
                        'aggregation_probe_drop=%+.6f->%+.6f' %
                        (
                            comm_round,
                            bn_summary['probe_accuracy_delta'],
                            bn_summary['aggregation_accuracy']
                            ['aggregation_probe_accuracy_drop_before'],
                            bn_summary['aggregation_accuracy']
                            ['aggregation_probe_accuracy_drop_after'],
                        )
                    )

            eval_interval = max(1, int(getattr(self.args, 'eval_interval', 1)))
            do_eval = (
                comm_round == 0 or
                (comm_round + 1) % eval_interval == 0 or
                (comm_round + 1) == self.args.n_comm_round
            )
            if do_eval:
                if self.fedbn:
                    train_acc, train_loss, test_acc, test_loss = (
                        self._evaluate_fedbn_personalized(nets_this_round)
                    )
                else:
                    self.global_net.to(self.train_device)
                    train_acc, train_loss = compute_accuracy(
                        self.global_net, self.global_train_dl
                    )
                    test_acc, test_loss = compute_accuracy(
                        self.global_net, self.test_dl
                    )
                    if not self.keep_models_on_train_device:
                        self.global_net.to('cpu')
                if getattr(self.appr_args, 'cuda_gc_each_round', False):
                    self._release_cuda_memory('round_%d_after_eval_gc' % comm_round)
                else:
                    self._log_cuda_memory('round_%d_after_eval' % comm_round)

                # logging numbers
                evaluation_name = (
                    'FedBN Personalized' if self.fedbn else 'Global Model'
                )
                self.logger.info(
                    '>> %s Train accuracy: %f' %
                    (evaluation_name, train_acc)
                )
                self.logger.info(
                    '>> %s Test accuracy: %f' %
                    (evaluation_name, test_acc)
                )
                self.logger.info(
                    '>> %s Train loss: %f' %
                    (evaluation_name, train_loss)
                )

                if (comm_round + 1) % self.args.print_interval == 0 or (comm_round + 1) == self.args.n_comm_round:
                    print('round: ', str(comm_round))
                    print('>> %s Train accuracy: %f' %
                          (evaluation_name, train_acc))
                    print('>> %s Test accuracy: %f' %
                          (evaluation_name, test_acc))
                    print('>> %s Train loss: %f' %
                          (evaluation_name, train_loss))
            else:
                self.logger.info('>> Global Model evaluation skipped at round: %d' % comm_round)

            if (comm_round + 1) % self.args.save_interval == 0:
                torch.save(self.global_net.state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'globalmodel_' + self.args.log_file_name + '.pth'))
                torch.save(self.party2nets[0].state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'localmodel0_' + self.args.log_file_name + '.pth'))

            # Added: if timing is enabled, compute and record round duration
            if getattr(self.args, 'measure_time', False):
                round_time = time.perf_counter() - round_start
                round_times.append(round_time)
                self.logger.info(f"Communication round {comm_round + 1} time: {round_time:.4f} seconds")

            if getattr(self.appr_args, 'cuda_gc_each_round', False):
                self._release_cuda_memory('round_%d_end_gc' % comm_round)
            else:
                self._log_cuda_memory('round_%d_end' % comm_round)
            self._save_resume_checkpoint(comm_round + 1)
            if do_eval:
                record = {'round': comm_round + 1,
                          'test_accuracy': float(test_acc),
                          'train_accuracy': float(train_acc),
                          'test_loss_batch_mean': float(test_loss),
                          'train_loss_batch_mean': float(train_loss),
                          'round_seconds_including_eval': float(time.perf_counter() - round_start) if getattr(self.args, 'measure_time', False) else None,
                          'cuda_peak_allocated_bytes': int(torch.cuda.max_memory_allocated())}
                with open(os.path.join(self.args.logdir, 'metrics.jsonl'), 'a') as handle:
                    handle.write(json.dumps(record) + '\n')
                print('[metrics] ' + json.dumps(record), flush=True)
            if self.appr_args.progress_interval > 0:
                print('[progress] round %d/%d completed' %
                      (comm_round + 1, self.args.n_comm_round), flush=True)

        # Added: after all rounds, output average time and standard deviation
        if getattr(self.args, 'measure_time', False) and len(round_times) > 0:
            avg_time = sum(round_times) / len(round_times)
            var = sum((t - avg_time) ** 2 for t in round_times) / len(round_times)
            std_time = var ** 0.5
            self.logger.info(f"Average communication time per round: {avg_time:.4f} 卤 {std_time:.4f} seconds")
            print(f"Average communication time per round: {avg_time:.4f} 卤 {std_time:.4f} seconds")

    def global_aggregation(self, nets_this_round):
        weights = self._fedavg_weights(nets_this_round)
        fed_avg_freqs = [weights[party_id] for party_id in nets_this_round]

        next_w = self._weighted_model_average(nets_this_round, fed_avg_freqs)
        if self.fedbn:
            current_global = self.global_net.state_dict()
            for key in self.bn_state_keys:
                next_w[key] = current_global[key]
        self.global_net.load_state_dict(next_w)

    def _weighted_model_average(self, nets_this_round, fed_avg_freqs):
        avg_w = {}
        average_device = (
            self.train_device if self.keep_models_on_train_device
            else torch.device('cpu')
        )
        for net_id, net in enumerate(nets_this_round.values()):
            net_para = net.state_dict()
            if net_id == 0:
                for key in net_para:
                    avg_w[key] = (
                        net_para[key].detach().to(average_device) *
                        fed_avg_freqs[net_id]
                    )
            else:
                for key in net_para:
                    avg_w[key] += (
                        net_para[key].detach().to(average_device) *
                        fed_avg_freqs[net_id]
                    )
        return avg_w

    def local_training(self, comm_round):
        # conduct local training on all selected clients
        party_list_this_round = self.party_list_rounds[comm_round]
        nets_this_round = {k: self.party2nets[k] for k in party_list_this_round}

        # send global model to all selected clients
        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            if (
                getattr(self.appr_args, 'keep_clients_cuda', False) and
                self.train_device.type == 'cuda'
            ):
                net.to(self.train_device)
            if self.fedbn:
                local_state = net.state_dict()
                for key in local_state:
                    if key not in self.bn_state_keys:
                        local_state[key] = global_w[key]
                net.load_state_dict(local_state)
            else:
                net.load_state_dict(global_w)

        # enumerate all clients and train locally
        client_total = len(nets_this_round)
        for client_index, party_id in enumerate(nets_this_round):
            client_start = time.perf_counter()
            self._log_cuda_memory('client_%s_before_local' % str(party_id))
            self._local_training(party_id)
            if getattr(self.appr_args, 'cuda_gc_each_client', False):
                self._release_cuda_memory('client_%s_after_local_gc' % str(party_id))
            else:
                self._log_cuda_memory('client_%s_after_local' % str(party_id))
            progress_interval = self.appr_args.progress_interval
            if (
                progress_interval > 0 and
                ((client_index + 1) % progress_interval == 0 or
                 client_index + 1 == client_total)
            ):
                print('[progress] round %d local training %d/%d clients '
                      '(last %.1fs)' %
                      (comm_round + 1, client_index + 1, client_total,
                       time.perf_counter() - client_start),
                      flush=True)

        return nets_this_round

    def _compute_hscc_losses(self, features, fedhscc, batch_context=None):
        """Return named HSCC losses; subclasses may expose more feature layers."""
        return {'penultimate': fedhscc(features)}

    def _local_optimizer_step(self, optimizer, trainable_parameters,
                              task_loss, hscc_losses, total_loss,
                              batch_context):
        """Apply one local step and optionally return method diagnostics."""
        if not bool(torch.isfinite(total_loss).all()):
            raise FloatingPointError('Non-finite training loss; run stopped and logs retained')
        total_loss.backward()
        optimizer.step()
        return {}

    def _after_local_batch(self, batch_context, step_stats):
        return

    def _after_local_epoch(self, party_id, epoch):
        return

    def _after_local_client(self, party_id):
        return

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        net.train()
        if next(net.parameters()).device != self.train_device:
            net.to(self.train_device)

        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.test_dl
        quiet_client_logs = getattr(self.appr_args, 'quiet_client_logs', False)

        if not quiet_client_logs:
            self.logger.info('Training network %s' % str(party_id))
            self.logger.info('n_training: %d' % len(train_dataloader))
            self.logger.info('n_test: %d' % len(test_dataloader))

        skip_local_eval = getattr(self.appr_args, 'skip_local_eval', False)
        if skip_local_eval:
            if not quiet_client_logs:
                self.logger.info('>> Pre-Training local evaluation skipped')
        else:
            train_acc, _ = self._compute_local_accuracy(net, train_dataloader, restore_cuda=True)
            test_acc, _ = self._compute_local_accuracy(net, test_dataloader, restore_cuda=True)
            self.logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
            self.logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

        trainable_parameters = [
            parameter for parameter in net.parameters()
            if parameter.requires_grad
        ]
        parameter_devices = {parameter.device for parameter in trainable_parameters}
        if parameter_devices != {self.train_device}:
            raise RuntimeError(
                'local model parameters are split across devices before SGD: %s' %
                sorted(str(device) for device in parameter_devices)
            )
        optimizer = optim.SGD(
            trainable_parameters,
            lr=self.args.lr,
            momentum=self.args.rho,
            weight_decay=self.args.weight_decay,
            # PyTorch's multi-tensor SGD can retain a momentum buffer on CPU
            # after a WSL/CUDA context disruption, then fail the whole group
            # with mixed-device tensors.  The scalar path is equivalent for
            # this optimizer and updates each parameter on its own device.
            foreach=False,
        )
        criterion = nn.CrossEntropyLoss()
        feddecorr = FedDecorrLoss()
        fedhscc = FedHSCCLoss(
            beta=self.appr_args.hscc_beta,
            gamma=self.appr_args.hscc_gamma,
            tau=self.appr_args.hscc_tau
        )

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            epoch_ce_loss_collector = []
            epoch_hscc_loss_collector = []
            epoch_extra_loss_collector = []
            for batch_idx, (x, target) in enumerate(train_dataloader):
                x = x.to(self.train_device)
                target = target.to(self.train_device)
                target = target.long()
                optimizer.zero_grad()

                out, features = net(x, return_features=True)
                loss_ce = criterion(out, target)
                task_loss = loss_ce

                extra_loss = self._extra_local_loss(net, out, features, target, party_id)
                if extra_loss is not None:
                    task_loss = task_loss + extra_loss
                    epoch_extra_loss_collector.append(extra_loss.item())

                loss = task_loss
                hscc_losses = {}
                batch_context = {
                    'party_id': int(party_id),
                    'epoch': int(epoch),
                    'batch': int(batch_idx),
                    'task_loss_value': float(loss_ce.detach().item()),
                    'features': features,
                }
                if self.appr_args.feddecorr:
                    loss_feddecorr = feddecorr(features)
                    loss = loss + self.appr_args.feddecorr_coef * loss_feddecorr
                elif self.appr_args.hscc:
                    hscc_losses = self._compute_hscc_losses(
                        features, fedhscc, batch_context=batch_context
                    )
                    if not hscc_losses:
                        raise RuntimeError('HSCC is enabled but no HSCC loss was produced')
                    loss_fedhscc = sum(hscc_losses.values())
                    loss = loss + loss_fedhscc
                    epoch_hscc_loss_collector.append(loss_fedhscc.item())

                step_stats = self._local_optimizer_step(
                    optimizer=optimizer,
                    trainable_parameters=trainable_parameters,
                    task_loss=task_loss,
                    hscc_losses=hscc_losses,
                    total_loss=loss,
                    batch_context=batch_context,
                )
                self._after_local_batch(batch_context, step_stats)

                epoch_loss_collector.append(loss.item())
                epoch_ce_loss_collector.append(loss_ce.item())

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            if self.appr_args.hscc:
                epoch_ce_loss = sum(epoch_ce_loss_collector) / len(epoch_ce_loss_collector)
                epoch_hscc_loss = sum(epoch_hscc_loss_collector) / len(epoch_hscc_loss_collector)
                if not quiet_client_logs:
                    self.logger.info('Epoch: %d Loss: %f CE: %f HSCC: %f' %
                                     (epoch, epoch_loss, epoch_ce_loss, epoch_hscc_loss))
            else:
                if not quiet_client_logs:
                    self.logger.info('Epoch: %d Loss: %f' % (epoch, epoch_loss))

            if len(epoch_extra_loss_collector) > 0:
                epoch_extra_loss = sum(epoch_extra_loss_collector) / len(epoch_extra_loss_collector)
                if not quiet_client_logs:
                    self.logger.info('Epoch: %d ExtraLocal: %f' % (epoch, epoch_extra_loss))
            self._after_local_epoch(party_id, epoch)

        if skip_local_eval:
            if not quiet_client_logs:
                self.logger.info('>> Post-Training local evaluation skipped')
        else:
            train_acc, _ = self._compute_local_accuracy(net, train_dataloader, restore_cuda=True)
            test_acc, _ = self._compute_local_accuracy(net, test_dataloader, restore_cuda=False)
            self.logger.info('>> Training accuracy: %f' % train_acc)
            self.logger.info('>> Test accuracy: %f' % test_acc)
        if not (
            getattr(self.appr_args, 'keep_clients_cuda', False) and
            self.train_device.type == 'cuda'
        ):
            net.to('cpu')
        if (
            getattr(self.appr_args, 'cuda_gc_each_client', False) and
            not getattr(self.appr_args, 'keep_clients_cuda', False)
        ):
            self._release_cuda_memory('client_%s_after_to_cpu_gc' % str(party_id))
        self._after_local_client(party_id)
        return
