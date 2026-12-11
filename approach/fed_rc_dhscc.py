"""Reliability-calibrated discriminative HSCC.

This module is intentionally independent from ``fed_dhscc``.  It reuses the
existing raw discriminative gate, shrinks that gate toward the all-one
FedHSCC gate according to the label evidence in the current mini-batch, and
then applies client-side EMA to the selected gate.
"""

import json
import os
from argparse import ArgumentParser
from collections import defaultdict

import torch
import torch.nn as nn
import torch.optim as optim

from .fed_dhscc import DiscriminativeHSCCLoss, FedDHSCC


GATE_MODES = ('uniform', 'raw', 'rc', 'permuted')
PAIR_WEIGHT_MODES = ('outer', 'additive')
PENALTY_PARTITION_MODES = ('quantile', 'reversed')
GATE_UPDATE_ORDERS = ('calibrate_then_ema', 'ema_then_calibrate')
GATE_LABEL_MODES = ('true', 'cyclic_shift')


def truncate_diagnostic_jsonl(path, start_round):
    """Drop incomplete/replayed records at and after ``start_round``."""
    if not os.path.isfile(path):
        return 0
    retained = []
    with open(path, 'r', encoding='utf-8') as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except (TypeError, ValueError):
                continue
            round_index = record.get('round')
            if round_index is None or int(round_index) < int(start_round):
                retained.append(json.dumps(record, sort_keys=True) + '\n')
    temporary_path = path + '.resume.tmp'
    with open(temporary_path, 'w', encoding='utf-8') as handle:
        handle.writelines(retained)
    os.replace(temporary_path, path)
    return len(retained)


def effective_class_count(target, eps=1e-12):
    """Return inverse-Simpson effective class count for one label batch."""
    labels = target.detach().long().flatten()
    if labels.numel() == 0:
        return 0.0
    _, counts = torch.unique(labels, return_counts=True)
    probabilities = counts.to(dtype=torch.float64) / float(labels.numel())
    return float((1.0 / probabilities.square().sum().clamp_min(eps)).item())


def batch_gate_reliability(target, class_shrinkage=1.0,
                           sample_shrinkage=16.0, eps=1e-12):
    """Compute q from effective class diversity and within-class evidence."""
    sample_count = int(target.numel())
    effective_classes = effective_class_count(target, eps=eps)
    if sample_count <= 1 or effective_classes <= 1.0 + eps:
        return 0.0, effective_classes

    class_evidence = effective_classes - 1.0
    sample_evidence = max(0.0, float(sample_count) - effective_classes)
    class_term = class_evidence / (
        class_evidence + max(0.0, float(class_shrinkage)) + eps
    )
    sample_term = sample_evidence / (
        sample_evidence + max(0.0, float(sample_shrinkage)) + eps
    )
    reliability = min(1.0, max(0.0, class_term * sample_term))
    return reliability, effective_classes


def _rank_correlation(left, right, eps=1e-12):
    """Small tensor-only Spearman diagnostic; returns None for constants."""
    left = left.detach().flatten().float()
    right = right.detach().flatten().float()
    if left.numel() != right.numel() or left.numel() < 2:
        return None
    if ((left.max() - left.min()).abs().item() <= eps or
            (right.max() - right.min()).abs().item() <= eps):
        return None
    left_rank = torch.argsort(torch.argsort(left)).float()
    right_rank = torch.argsort(torch.argsort(right)).float()
    left_rank = left_rank - left_rank.mean()
    right_rank = right_rank - right_rank.mean()
    denominator = left_rank.norm() * right_rank.norm()
    if float(denominator.item()) <= eps:
        return None
    return float((left_rank * right_rank).sum().div(denominator).item())


class ReliabilityCalibratedDHSCCLoss(DiscriminativeHSCCLoss):
    """D-HSCC loss with uniform/raw/RC/permuted gate construction."""

    def __init__(self, *args, rel_class=1.0, rel_sample=16.0,
                 rc_strength=1.0, pair_weight_mode='outer',
                 penalty_partition_mode='quantile',
                 post_clip_normalize=True, **kwargs):
        super().__init__(*args, **kwargs)
        if not 0.0 <= float(rc_strength) <= 1.0:
            raise ValueError('RC-DHSCC strength must be in [0, 1]')
        if pair_weight_mode not in PAIR_WEIGHT_MODES:
            raise ValueError(
                'unsupported RC-DHSCC pair-weight mode: %s' %
                pair_weight_mode
            )
        if penalty_partition_mode not in PENALTY_PARTITION_MODES:
            raise ValueError(
                'unsupported RC-DHSCC penalty-partition mode: %s' %
                penalty_partition_mode
            )
        self.rel_class = rel_class
        self.rel_sample = rel_sample
        self.rc_strength = float(rc_strength)
        self.pair_weight_mode = pair_weight_mode
        self.penalty_partition_mode = penalty_partition_mode
        self.post_clip_normalize = bool(post_clip_normalize)

    def compute_raw_gate(self, x, target):
        gate = super().compute_gate(x, target)
        # The RC-DHSCC protocol normalizes again after clipping so all gate
        # modes have a comparable mean pair-weight scale.
        if self.post_clip_normalize:
            gate = gate / gate.mean().clamp_min(self.eps)
        return gate.detach()

    def calibrate_gate(self, raw_gate, target, mode='rc', permutation=None):
        if mode not in GATE_MODES:
            raise ValueError('unsupported D-HSCC gate mode: %s' % mode)
        raw_gate = raw_gate.detach()
        reliability, effective_classes = batch_gate_reliability(
            target,
            class_shrinkage=self.rel_class,
            sample_shrinkage=self.rel_sample,
            eps=self.eps,
        )
        uniform_gate = torch.ones_like(raw_gate)
        rc_gate = uniform_gate + (
            self.rc_strength * reliability * (raw_gate - uniform_gate)
        )

        if mode == 'uniform':
            gate = uniform_gate
        elif mode == 'raw':
            gate = raw_gate
        elif mode == 'rc':
            gate = rc_gate
        else:
            if permutation is None:
                permutation = torch.randperm(
                    raw_gate.numel(), device=raw_gate.device
                )
            else:
                permutation = permutation.to(device=raw_gate.device)
            if permutation.numel() != raw_gate.numel():
                raise ValueError('gate permutation has the wrong number of dimensions')
            # Permute the RC gate, not the raw gate.  This preserves the exact
            # gate distribution of the proposed method and isolates whether
            # its dimension correspondence carries task information.
            gate = rc_gate[permutation]

        stats = {
            'gate_mode': mode,
            'rc_strength': self.rc_strength,
            'reliability': float(reliability),
            'effective_classes': float(effective_classes),
            'gate_mean': float(gate.mean().item()),
            'gate_std': float(gate.std(unbiased=False).item()),
            'gate_min': float(gate.min().item()),
            'gate_max': float(gate.max().item()),
        }
        return gate.detach(), stats

    def compute_gate(self, x, target, mode='rc', permutation=None,
                     raw_gate=None):
        if raw_gate is None:
            raw_gate = self.compute_raw_gate(x, target)
        return self.calibrate_gate(
            raw_gate, target, mode=mode, permutation=permutation
        )

    def forward(self, x, gate=None, return_stats=False):
        n_samples, n_features = x.shape
        if n_samples <= 1 or n_features <= 1:
            loss = torch.zeros((), device=x.device, dtype=x.dtype)
            if return_stats:
                return loss, {'weighted_correlation_energy': 0.0}
            return loss

        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(
            self.eps + x.var(dim=0, keepdim=True)
        )
        corr_mat = torch.mm(x_norm.T, x_norm) / (n_samples - 1)
        mask_offdiag = ~torch.eye(
            n_features, dtype=torch.bool, device=x.device
        )
        corr_offdiag = corr_mat[mask_offdiag]
        corr_abs = torch.abs(corr_offdiag.detach())
        threshold = torch.quantile(corr_abs, self.tau)
        mask_strong = corr_abs > threshold
        if self.penalty_partition_mode == 'reversed':
            mask_strong = ~mask_strong

        penalty = torch.empty_like(corr_offdiag)
        penalty[mask_strong] = self.gamma * corr_offdiag[mask_strong].pow(2)
        penalty[~mask_strong] = self.beta * corr_offdiag[~mask_strong].abs()

        if gate is None:
            pair_weight = torch.ones_like(corr_offdiag)
        else:
            gate = gate.to(device=x.device, dtype=x.dtype).detach()
            if gate.numel() != n_features:
                raise ValueError('gate width does not match feature width')
            if self.pair_weight_mode == 'outer':
                pair_weight = torch.outer(gate, gate)[mask_offdiag]
            else:
                pair_weight = (
                    0.5 * (gate[:, None] + gate[None, :])
                )[mask_offdiag]
        weight_sum = pair_weight.sum().clamp_min(self.eps)
        loss = (pair_weight * penalty).sum() / weight_sum / 2.0

        if return_stats:
            energy = (
                pair_weight * corr_offdiag.detach().square()
            ).sum() / weight_sum
            return loss, {
                'weighted_correlation_energy': float(energy.item()),
                'strong_ratio': float(mask_strong.float().mean().item()),
                'correlation_threshold': float(threshold.item()),
                'pair_weight_mode': self.pair_weight_mode,
                'penalty_partition_mode': self.penalty_partition_mode,
            }
        return loss


class FedRCDHSCC(FedDHSCC):
    """Independent RC-DHSCC federated method entry."""

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--dhscc_beta', type=float, default=5.0)
        parser.add_argument('--dhscc_gamma', type=float, default=10.0)
        parser.add_argument('--dhscc_tau', type=float, default=0.75)
        parser.add_argument('--dhscc_weight', type=float, default=1.0)
        parser.add_argument('--dhscc_gate_mode', choices=GATE_MODES,
                            default='rc')
        parser.add_argument('--dhscc_rel_class', type=float, default=1.0)
        parser.add_argument('--dhscc_rel_sample', type=float, default=16.0)
        parser.add_argument('--dhscc_rc_strength', type=float, default=1.0)
        parser.add_argument('--dhscc_gate_momentum', type=float, default=0.9)
        parser.add_argument('--dhscc_gate_min', type=float, default=0.2)
        parser.add_argument('--dhscc_gate_max', type=float, default=2.0)
        parser.add_argument('--dhscc_gate_power', type=float, default=1.0)
        parser.add_argument('--dhscc_pair_weight_mode',
                            choices=PAIR_WEIGHT_MODES, default='outer')
        parser.add_argument('--dhscc_penalty_partition_mode',
                            choices=PENALTY_PARTITION_MODES,
                            default='quantile')
        parser.add_argument('--dhscc_post_clip_normalize', type=int,
                            choices=(0, 1), default=1)
        parser.add_argument('--dhscc_gate_update_order',
                            choices=GATE_UPDATE_ORDERS,
                            default='calibrate_then_ema')
        parser.add_argument('--dhscc_gate_label_mode',
                            choices=GATE_LABEL_MODES, default='true')
        parser.add_argument('--dhscc_diag_interval', type=int, default=10)
        parser.add_argument('--dhscc_diag_path', type=str, default=None)
        parser.add_argument('--skip_local_eval', action='store_true')
        parser.add_argument('--safe_local_eval', action='store_true')
        parser.add_argument('--quiet_client_logs', action='store_true')
        parser.add_argument('--progress_interval', type=int, default=0)
        parser.add_argument('--auto_resume', action='store_true')
        parser.add_argument('--resume_path', type=str, default=None)
        parser.add_argument('--checkpoint_interval', type=int, default=10)
        parser.add_argument('--train_device', type=str, default='cuda')
        parser.add_argument('--keep_clients_cuda', action='store_true')
        parser.add_argument('--cuda_diagnostics', action='store_true')
        parser.add_argument('--cuda_gc_each_client', action='store_true')
        parser.add_argument('--cuda_gc_each_round', action='store_true')
        parser.add_argument('--cuda_sync_debug', action='store_true')
        return parser.parse_args(extra_args)

    def __init__(self, args, appr_args, *method_args, **method_kwargs):
        if appr_args.dhscc_rel_class < 0 or appr_args.dhscc_rel_sample < 0:
            raise ValueError('RC-DHSCC reliability shrinkage must be non-negative')
        if not 0.0 <= appr_args.dhscc_rc_strength <= 1.0:
            raise ValueError('--dhscc_rc_strength must be in [0, 1]')
        if appr_args.dhscc_diag_interval < 0:
            raise ValueError('--dhscc_diag_interval must be non-negative')
        super().__init__(args, appr_args, *method_args, **method_kwargs)
        self._rc_comm_round = -1
        self._previous_applied_gates = {}
        self._gate_permutations = {}
        self._epoch_diagnostics = defaultdict(list)
        self.diagnostic_path = (
            appr_args.dhscc_diag_path or
            os.path.join(
                args.logdir, 'rc_dhscc_%s.jsonl' % args.log_file_name
            )
        )
        os.makedirs(os.path.dirname(os.path.abspath(self.diagnostic_path)),
                    exist_ok=True)
        experiment_record = {
                'record_type': 'experiment',
                'approach': 'fed_rc_dhscc',
                'gate_mode': appr_args.dhscc_gate_mode,
                'dataset': args.dataset,
                'model': args.model,
                'partition': args.partition,
                'alpha': float(args.alpha),
                'seed': int(args.init_seed),
                'rel_class': float(appr_args.dhscc_rel_class),
                'rel_sample': float(appr_args.dhscc_rel_sample),
                'rc_strength': float(appr_args.dhscc_rc_strength),
                'gate_momentum': float(appr_args.dhscc_gate_momentum),
                'pair_weight_mode': str(getattr(
                    appr_args, 'dhscc_pair_weight_mode', 'outer'
                )),
                'penalty_partition_mode': str(getattr(
                    appr_args, 'dhscc_penalty_partition_mode', 'quantile'
                )),
                'post_clip_normalize': bool(getattr(
                    appr_args, 'dhscc_post_clip_normalize', 1
                )),
                'gate_update_order': str(getattr(
                    appr_args, 'dhscc_gate_update_order',
                    'calibrate_then_ema'
                )),
                'gate_label_mode': str(getattr(
                    appr_args, 'dhscc_gate_label_mode', 'true'
                )),
                'permutation_policy': 'fixed_per_client_and_feature_width',
        }
        if self.resume_payload is None:
            with open(self.diagnostic_path, 'w', encoding='utf-8') as handle:
                handle.write(json.dumps(experiment_record) + '\n')
        else:
            retained = truncate_diagnostic_jsonl(
                self.diagnostic_path, self.start_comm_round
            )
            if retained == 0:
                self._write_diagnostic(experiment_record)
            self._write_diagnostic({
                'record_type': 'resume',
                'resume_kind': self.resume_kind,
                'next_round': int(self.start_comm_round),
                'target_rounds': int(args.n_comm_round),
            })

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature.update({
            'dhscc_beta': float(self.appr_args.dhscc_beta),
            'dhscc_gamma': float(self.appr_args.dhscc_gamma),
            'dhscc_tau': float(self.appr_args.dhscc_tau),
            'dhscc_weight': float(self.appr_args.dhscc_weight),
            'dhscc_gate_mode': str(self.appr_args.dhscc_gate_mode),
            'dhscc_rel_class': float(self.appr_args.dhscc_rel_class),
            'dhscc_rel_sample': float(self.appr_args.dhscc_rel_sample),
            'dhscc_gate_momentum': float(
                self.appr_args.dhscc_gate_momentum
            ),
            'dhscc_gate_min': float(self.appr_args.dhscc_gate_min),
            'dhscc_gate_max': float(self.appr_args.dhscc_gate_max),
            'dhscc_gate_power': float(self.appr_args.dhscc_gate_power),
        })
        # Preserve exact compatibility with M0/M1/M2 checkpoints created
        # before the explicit interpolation parameter existed.  Strength 1
        # is the historical formula; non-default strengths remain isolated
        # by an explicit signature field.
        if float(self.appr_args.dhscc_rc_strength) != 1.0:
            signature['dhscc_rc_strength'] = float(
                self.appr_args.dhscc_rc_strength
            )
        pair_weight_mode = str(getattr(
            self.appr_args, 'dhscc_pair_weight_mode', 'outer'
        ))
        if pair_weight_mode != 'outer':
            signature['dhscc_pair_weight_mode'] = pair_weight_mode
        penalty_partition_mode = str(getattr(
            self.appr_args, 'dhscc_penalty_partition_mode', 'quantile'
        ))
        if penalty_partition_mode != 'quantile':
            signature['dhscc_penalty_partition_mode'] = penalty_partition_mode
        post_clip_normalize = int(getattr(
            self.appr_args, 'dhscc_post_clip_normalize', 1
        ))
        if post_clip_normalize != 1:
            signature['dhscc_post_clip_normalize'] = post_clip_normalize
        gate_update_order = str(getattr(
            self.appr_args, 'dhscc_gate_update_order',
            'calibrate_then_ema'
        ))
        if gate_update_order != 'calibrate_then_ema':
            signature['dhscc_gate_update_order'] = gate_update_order
        gate_label_mode = str(getattr(
            self.appr_args, 'dhscc_gate_label_mode', 'true'
        ))
        if gate_label_mode != 'true':
            signature['dhscc_gate_label_mode'] = gate_label_mode
        return signature

    def _extra_resume_state(self):
        return {
            'rc_dhscc_client_gates': {
                int(party_id): gate.detach().cpu().clone()
                for party_id, gate in self.client_gates.items()
            }
        }

    def _restore_extra_resume_state(self, state):
        if state is None:
            if self.start_comm_round > 0:
                raise ValueError(
                    'RC-DHSCC resume checkpoint lacks client gate EMA state'
                )
            return
        gates = state.get('rc_dhscc_client_gates')
        if gates is None:
            raise ValueError(
                'RC-DHSCC resume checkpoint lacks client gate EMA state'
            )
        self.client_gates = {
            int(party_id): gate.detach().cpu().clone()
            for party_id, gate in gates.items()
        }

    def local_training(self, comm_round):
        self._rc_comm_round = int(comm_round)
        return super().local_training(comm_round)

    def _write_diagnostic(self, record):
        with open(self.diagnostic_path, 'a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, sort_keys=True) + '\n')

    def _fixed_gate_permutation(self, party_id, feature_width):
        key = (int(party_id), int(feature_width))
        permutation = self._gate_permutations.get(key)
        if permutation is None:
            generator = torch.Generator(device='cpu')
            seed = (
                int(self.args.init_seed) * 1000003 +
                int(party_id) * 9176 +
                int(feature_width) * 37
            ) % (2 ** 63 - 1)
            generator.manual_seed(seed)
            permutation = torch.randperm(
                int(feature_width), generator=generator
            )
            self._gate_permutations[key] = permutation
        return permutation

    def _build_applied_gate(self, dhscc, party_id, raw_gate, target):
        permutation = None
        if self.appr_args.dhscc_gate_mode == 'permuted':
            permutation = self._fixed_gate_permutation(
                party_id, raw_gate.numel()
            )
        update_order = str(getattr(
            self.appr_args, 'dhscc_gate_update_order',
            'calibrate_then_ema'
        ))
        if update_order == 'calibrate_then_ema':
            instantaneous_gate, gate_stats = dhscc.calibrate_gate(
                raw_gate,
                target,
                mode=self.appr_args.dhscc_gate_mode,
                permutation=permutation,
            )
            gate = self._ema_gate(party_id, instantaneous_gate)
        else:
            smoothed_raw_gate = self._ema_gate(party_id, raw_gate)
            gate, gate_stats = dhscc.calibrate_gate(
                smoothed_raw_gate,
                target,
                mode=self.appr_args.dhscc_gate_mode,
                permutation=permutation,
            )
        gate_stats.update({
            'gate_update_order': update_order,
            'gate_mean': float(gate.mean().item()),
            'gate_std': float(gate.std(unbiased=False).item()),
            'gate_min': float(gate.min().item()),
            'gate_max': float(gate.max().item()),
        })
        return gate, gate_stats

    def _gate_score_target(self, target):
        """Return labels used only to estimate the discriminative raw gate."""
        mode = str(getattr(
            self.appr_args, 'dhscc_gate_label_mode', 'true'
        ))
        if mode == 'true':
            return target
        if mode == 'cyclic_shift':
            return target.roll(shifts=1, dims=0)
        raise ValueError('unsupported RC-DHSCC gate-label mode: %s' % mode)

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        net.train()
        net.to(self.train_device)
        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.test_dl
        quiet = bool(getattr(self.appr_args, 'quiet_client_logs', False))

        if not quiet:
            self.logger.info('Training RC-DHSCC network %s' % str(party_id))
        skip_local_eval = bool(self.appr_args.skip_local_eval)
        if not skip_local_eval:
            train_acc, _ = self._compute_local_accuracy(
                net, train_dataloader, restore_cuda=True
            )
            test_acc, _ = self._compute_local_accuracy(
                net, test_dataloader, restore_cuda=True
            )
            self.logger.info('>> Pre-Training Training accuracy: %f' % train_acc)
            self.logger.info('>> Pre-Training Test accuracy: %f' % test_acc)

        parameters = [p for p in net.parameters() if p.requires_grad]
        optimizer = optim.SGD(
            parameters,
            lr=self.args.lr,
            momentum=self.args.rho,
            weight_decay=self.args.weight_decay,
            foreach=False,
        )
        criterion = nn.CrossEntropyLoss()
        dhscc = ReliabilityCalibratedDHSCCLoss(
            beta=self.appr_args.dhscc_beta,
            gamma=self.appr_args.dhscc_gamma,
            tau=self.appr_args.dhscc_tau,
            gate_min=self.appr_args.dhscc_gate_min,
            gate_max=self.appr_args.dhscc_gate_max,
            gate_power=self.appr_args.dhscc_gate_power,
            rel_class=self.appr_args.dhscc_rel_class,
            rel_sample=self.appr_args.dhscc_rel_sample,
            rc_strength=self.appr_args.dhscc_rc_strength,
            pair_weight_mode=getattr(
                self.appr_args, 'dhscc_pair_weight_mode', 'outer'
            ),
            penalty_partition_mode=getattr(
                self.appr_args, 'dhscc_penalty_partition_mode', 'quantile'
            ),
            post_clip_normalize=bool(getattr(
                self.appr_args, 'dhscc_post_clip_normalize', 1
            )),
        )
        interval = int(self.appr_args.dhscc_diag_interval)

        for epoch in range(self.args.epochs):
            epoch_loss = []
            epoch_ce = []
            epoch_regularizer = []
            for batch_idx, (inputs, target) in enumerate(train_dataloader):
                inputs = inputs.to(self.train_device)
                target = target.to(self.train_device).long()
                optimizer.zero_grad()
                logits, features = net(inputs, return_features=True)
                classification_loss = criterion(logits, target)

                gate_score_target = self._gate_score_target(target)
                raw_gate = dhscc.compute_raw_gate(
                    features, gate_score_target
                )
                gate, gate_stats = self._build_applied_gate(
                    dhscc, party_id, raw_gate, target
                )
                gate_stats['gate_label_mode'] = str(getattr(
                    self.appr_args, 'dhscc_gate_label_mode', 'true'
                ))
                regularizer, loss_stats = dhscc(
                    features, gate=gate, return_stats=True
                )
                loss = classification_loss + (
                    self.appr_args.dhscc_weight * regularizer
                )

                diagnose = interval > 0 and batch_idx % interval == 0
                sensitivity_correlation = None
                if diagnose:
                    feature_gradient = torch.autograd.grad(
                        classification_loss,
                        features,
                        retain_graph=True,
                    )[0]
                    sensitivity = (
                        features.detach() * feature_gradient.detach()
                    ).abs().mean(dim=0)
                    sensitivity_correlation = _rank_correlation(
                        gate, sensitivity
                    )

                loss.backward()
                optimizer.step()

                epoch_loss.append(float(loss.detach().item()))
                epoch_ce.append(float(classification_loss.detach().item()))
                epoch_regularizer.append(float(regularizer.detach().item()))

                if diagnose:
                    previous = self._previous_applied_gates.get(party_id)
                    adjacent_correlation = (
                        None if previous is None else
                        _rank_correlation(gate, previous.to(gate.device))
                    )
                    self._previous_applied_gates[party_id] = gate.detach().cpu()
                    record = {
                        'record_type': 'batch',
                        'round': self._rc_comm_round,
                        'client': int(party_id),
                        'epoch': int(epoch),
                        'batch': int(batch_idx),
                        'adjacent_gate_rank_correlation': adjacent_correlation,
                        'gate_sensitivity_rank_correlation': sensitivity_correlation,
                    }
                    record.update(gate_stats)
                    record.update(loss_stats)
                    self._write_diagnostic(record)
                    self._epoch_diagnostics[(party_id, epoch)].append(record)

            values = self._epoch_diagnostics.pop((party_id, epoch), [])
            if values:
                summary = {
                    'record_type': 'epoch',
                    'round': self._rc_comm_round,
                    'client': int(party_id),
                    'epoch': int(epoch),
                    'diagnostic_batches': len(values),
                    'gate_mode': self.appr_args.dhscc_gate_mode,
                    'gate_std': sum(v['gate_std'] for v in values) / len(values),
                    'gate_min': min(v['gate_min'] for v in values),
                    'gate_max': max(v['gate_max'] for v in values),
                    'reliability': sum(v['reliability'] for v in values) / len(values),
                    'effective_classes': sum(v['effective_classes'] for v in values) / len(values),
                    'weighted_correlation_energy': sum(
                        v['weighted_correlation_energy'] for v in values
                    ) / len(values),
                }
                self._write_diagnostic(summary)

            if not quiet:
                self.logger.info(
                    'Epoch: %d Loss: %f CE: %f RC-DHSCC: %f' %
                    (epoch, sum(epoch_loss) / len(epoch_loss),
                     sum(epoch_ce) / len(epoch_ce),
                     sum(epoch_regularizer) / len(epoch_regularizer))
                )

        if not skip_local_eval:
            train_acc, _ = self._compute_local_accuracy(
                net, train_dataloader, restore_cuda=True
            )
            test_acc, _ = self._compute_local_accuracy(
                net, test_dataloader, restore_cuda=False
            )
            self.logger.info('>> Training accuracy: %f' % train_acc)
            self.logger.info('>> Test accuracy: %f' % test_acc)
        net.to('cpu')
        return
