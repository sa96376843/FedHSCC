import copy
import math
import os
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader

from .fedavg import FedAvg


class ReliabilityCalibrator(nn.Module):
    def __init__(self, in_dim=5, hidden_dim=16):
        super(ReliabilityCalibrator, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FedRPS(FedAvg):
    """Federated Reliability-aware Prototype Shrinkage.

    FedRPS keeps a server-side class prototype memory. Each client estimates a
    reliability score for every observed class, uses it to shrink local
    prototypes toward the global prototype memory, and uploads reliable
    prototypes for class-wise memory aggregation.
    """

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--rps_align_weight', type=float, default=0.05,
                            help='local feature-to-shrunk-prototype alignment weight')
        parser.add_argument('--rps_proto_momentum', type=float, default=0.8,
                            help='fallback EMA momentum when rps_memory_eta is non-positive')
        parser.add_argument('--rps_memory_eta', type=float, default=0.02,
                            help='reliability-adaptive prototype-memory update rate')
        parser.add_argument('--rps_ref_shots', type=float, default=10.0,
                            help='shot count treated as reliably estimated for shot scoring')
        parser.add_argument('--rps_min_reliability', type=float, default=0.05,
                            help='lower clamp for observed class reliability')
        parser.add_argument('--rps_max_reliability', type=float, default=1.0,
                            help='upper clamp for observed class reliability')
        parser.add_argument('--rps_dispersion_temp', type=float, default=0.5,
                            help='temperature for converting class dispersion to reliability')
        parser.add_argument('--rps_calibration_target_temp', type=float, default=0.001,
                            help='temperature of pseudo-episode prototype-error targets')
        parser.add_argument('--rps_margin_temp', type=float, default=1.0,
                            help='temperature for converting logit margin to reliability')
        parser.add_argument('--rps_rank_temp', type=float, default=4.0,
                            help='deprecated compatibility flag; rank is diagnostic-only')
        parser.add_argument('--rps_energy_temp', type=float, default=1.0,
                            help='deprecated compatibility flag; spectral energy is diagnostic-only')
        parser.add_argument('--rps_retention_weight', type=float, default=0.0,
                            help='classifier retention weight for locally vacant but globally ready classes')
        parser.add_argument('--rps_reliability_mode', type=str, default='learned',
                            choices=['learned', 'hybrid', 'shot', 'uniform'],
                            help='class reliability mode for ablations')
        parser.add_argument('--rps_episode_shots', type=int, default=5,
                            help='legacy single support size used when shot choices are empty')
        parser.add_argument('--rps_episode_shot_choices', type=str, default='1,2,5,10',
                            help='comma-separated support sizes for variable-shot episodes')
        parser.add_argument('--rps_episode_min_samples', type=int, default=8,
                            help='minimum class samples required to create pseudo episodes')
        parser.add_argument('--rps_episode_per_class', type=int, default=4,
                            help='pseudo few-shot episodes sampled per eligible class')
        parser.add_argument('--rps_feature_bank_limit', type=int, default=64,
                            help='maximum stored feature vectors per class for pseudo episodes')
        parser.add_argument('--rps_aug_views', type=int, default=2,
                            choices=[1, 2],
                            help='number of independently augmented views used for reliability stats')
        parser.add_argument('--rps_calibrator_lr', type=float, default=0.01,
                            help='learning rate for the reliability calibrator')
        parser.add_argument('--rps_calibrator_steps', type=int, default=20,
                            help='maximum optimizer steps per communication round')
        parser.add_argument('--rps_calibrator_warmup', type=int, default=16,
                            help='minimum pseudo episodes before using learned reliability')
        parser.add_argument('--rps_calibrator_start_round', type=int, default=2,
                            help='first round allowed to fit/use the learned calibrator')
        parser.add_argument('--feddecorr', action='store_true',
                            help='optional FedDecorr regularization during FedRPS local training')
        parser.add_argument('--feddecorr_coef', type=float, default=0.1,
                            help='coefficient of the optional FedDecorr loss')
        parser.add_argument('--hscc', action='store_true',
                            help='optional HSCC regularization during FedRPS local training')
        parser.add_argument('--hscc_beta', type=float, default=5,
                            help='weight for optional HSCC weak-correlation L1 penalty')
        parser.add_argument('--hscc_gamma', type=float, default=10,
                            help='weight for optional HSCC strong-correlation squared penalty')
        parser.add_argument('--hscc_tau', type=float, default=0.75,
                            help='tau of the optional HSCC loss')
        parser.add_argument('--skip_local_eval', action='store_true',
                            help='skip per-client pre/post local accuracy evaluation')
        parser.add_argument('--quiet_client_logs', action='store_true',
                            help='suppress repetitive per-client local-training log lines')
        parser.add_argument('--progress_interval', type=int, default=0,
                            help='emit a concise progress heartbeat every N clients')
        parser.add_argument('--auto_resume', action='store_true',
                            help='resume automatically from the per-run checkpoint')
        parser.add_argument('--resume_path', type=str, default=None,
                            help='override the per-run resume checkpoint path')
        parser.add_argument('--checkpoint_interval', type=int, default=10,
                            help='save an atomic resume checkpoint every N rounds')
        parser.add_argument('--safe_local_eval', action='store_true',
                            help='run per-client pre/post local accuracy evaluation on CPU')
        parser.add_argument('--train_device', type=str, default='cuda',
                            help='device used for local training and evaluation')
        parser.add_argument('--keep_clients_cuda', action='store_true',
                            help='keep client models resident on CUDA')
        parser.add_argument('--cuda_diagnostics', action='store_true',
                            help='log CUDA memory around clients and rounds')
        parser.add_argument('--cuda_gc_each_client', action='store_true',
                            help='run Python GC and empty CUDA cache after each local client')
        parser.add_argument('--cuda_gc_each_round', action='store_true',
                            help='run Python GC and empty CUDA cache after each communication round')
        parser.add_argument('--cuda_sync_debug', action='store_true',
                            help='synchronize CUDA before memory diagnostics for easier crash localization')
        return parser.parse_args(extra_args)

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super().__init__(args, appr_args, logger, party_list_rounds,
                         party2nets, global_net,
                         party2loaders, global_train_dl, test_dl)
        self.current_round = 0
        self.global_prototypes = None
        self.prototype_ready = None
        self.prev_client_prototypes = {}
        self.prev_client_stats = {}
        self.client_train_state = {}
        self.round_client_stats = {}
        self.round_calibrator_updates = []
        self.calibrator = ReliabilityCalibrator(in_dim=5)
        self.calibrator_seen = 0
        self._restore_fedrps_resume_state()
        self.logger.info(
            'FedRPS config: align_weight: %.6f proto_momentum: %.6f '
            'mode: %s ref_shots: %.2f episode_shots: %s calibrator_start_round: %d' %
            (
                float(self.appr_args.rps_align_weight),
                float(self.appr_args.rps_proto_momentum),
                str(self.appr_args.rps_reliability_mode),
                float(self.appr_args.rps_ref_shots),
                str(self.appr_args.rps_episode_shot_choices),
                int(self.appr_args.rps_calibrator_start_round),
            )
        )

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature['fedrps'] = {
            'align_weight': float(self.appr_args.rps_align_weight),
            'memory_eta': float(self.appr_args.rps_memory_eta),
            'ref_shots': float(self.appr_args.rps_ref_shots),
            'reliability_mode': str(self.appr_args.rps_reliability_mode),
            'episode_shot_choices': str(self.appr_args.rps_episode_shot_choices),
            'aug_views': int(self.appr_args.rps_aug_views),
            'calibration_target_temp': float(
                self.appr_args.rps_calibration_target_temp),
            'calibrator_start_round': int(
                self.appr_args.rps_calibrator_start_round),
        }
        return signature

    @staticmethod
    def _cpu_clone(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: FedRPS._cpu_clone(item) for key, item in value.items()}
        if isinstance(value, list):
            return [FedRPS._cpu_clone(item) for item in value]
        if isinstance(value, tuple):
            return tuple(FedRPS._cpu_clone(item) for item in value)
        return copy.deepcopy(value)

    def _fedrps_checkpoint_state(self):
        return {
            'format_version': 1,
            'global_prototypes': self._cpu_clone(self.global_prototypes),
            'prototype_ready': self._cpu_clone(self.prototype_ready),
            'calibrator': self._cpu_clone(self.calibrator.state_dict()),
            'calibrator_seen': int(self.calibrator_seen),
            'prev_client_prototypes': self._cpu_clone(
                self.prev_client_prototypes),
            'prev_client_stats': self._cpu_clone(self.prev_client_stats),
        }

    def _restore_fedrps_resume_state(self):
        if self.resume_payload is None:
            return
        state = self.resume_payload.get('fedrps_state')
        if state is None:
            raise ValueError(
                'FedRPS resume checkpoint lacks prototype/calibrator state; '
                'refusing a silent model-only resume')
        self.global_prototypes = self._cpu_clone(state['global_prototypes'])
        self.prototype_ready = self._cpu_clone(state['prototype_ready'])
        self.calibrator.load_state_dict(state['calibrator'])
        self.calibrator_seen = int(state['calibrator_seen'])
        self.prev_client_prototypes = self._cpu_clone(
            state['prev_client_prototypes'])
        self.prev_client_stats = self._cpu_clone(state['prev_client_stats'])
        self.logger.info(
            'FedRPS state restored: next_round=%d calibrator_seen=%d '
            'ready_classes=%d' %
            (
                int(self.start_comm_round),
                int(self.calibrator_seen),
                0 if self.prototype_ready is None else
                int(self.prototype_ready.sum().item()),
            )
        )

    def _save_resume_checkpoint(self, next_round):
        interval = max(1, int(self.appr_args.checkpoint_interval))
        if next_round % interval != 0 and next_round != self.args.n_comm_round:
            return
        super()._save_resume_checkpoint(next_round)
        payload = self._load_checkpoint(self.resume_path)
        payload['fedrps_state'] = self._fedrps_checkpoint_state()
        temporary_path = self.resume_path + '.fedrps.tmp'
        torch.save(payload, temporary_path)
        os.replace(temporary_path, self.resume_path)
        self.logger.info(
            'FedRPS resume state attached: next_round=%d path=%s' %
            (int(next_round), self.resume_path)
        )

    def _n_classes(self, net):
        if hasattr(net, 'classifier') and hasattr(net.classifier, 'out_features'):
            return int(net.classifier.out_features)
        raise AttributeError('FedRPS requires a model with classifier.out_features')

    def _has_global_prototypes(self):
        return self.global_prototypes is not None and self.prototype_ready is not None

    def _clear_cuda_cache(self):
        self._release_cuda_memory()

    def _base_reliability_inputs(self, counts, augmentation_consistency,
                                 dispersion, stability, margin):
        ref_shots = max(float(self.appr_args.rps_ref_shots), 1.0)
        shot_score = torch.log1p(counts.float()) / math.log1p(ref_shots)
        shot_score = shot_score.clamp(0.0, 1.0)

        disp_temp = max(float(self.appr_args.rps_dispersion_temp), 1e-6)
        dispersion_score = torch.exp(-dispersion.clamp_min(0.0) / disp_temp).clamp(0.0, 1.0)

        margin_temp = max(float(self.appr_args.rps_margin_temp), 1e-6)
        margin_score = torch.sigmoid(margin / margin_temp).clamp(0.0, 1.0)

        stability_score = ((stability + 1.0) * 0.5).clamp(0.0, 1.0)
        augmentation_score = augmentation_consistency.float().clamp(0.0, 1.0)
        return torch.stack([
            shot_score,
            augmentation_score,
            dispersion_score,
            stability_score,
            margin_score,
        ], dim=1)

    def _hybrid_reliability(self, inputs):
        weights = inputs.new_tensor([0.30, 0.25, 0.20, 0.15, 0.10]).view(1, -1)
        return (inputs * weights).sum(dim=1)

    def _compute_reliability(self, inputs, counts, calibrator=None, seen=None):
        mode = str(self.appr_args.rps_reliability_mode)
        calibrator = self.calibrator if calibrator is None else calibrator
        seen = self.calibrator_seen if seen is None else int(seen)
        if mode == 'uniform':
            reliability = torch.ones_like(counts, dtype=torch.float32)
        elif mode == 'shot':
            reliability = inputs[:, 0]
        elif (
            mode == 'learned' and
            self.current_round >= int(self.appr_args.rps_calibrator_start_round) and
            seen >= int(self.appr_args.rps_calibrator_warmup)
        ):
            with torch.no_grad():
                calibrator.eval()
                reliability = calibrator(inputs.float()).detach().cpu()
        else:
            reliability = self._hybrid_reliability(inputs)

        reliability = reliability.float()
        reliability[counts <= 0] = 0.0
        observed = counts > 0
        if observed.any():
            reliability[observed] = reliability[observed].clamp(
                float(self.appr_args.rps_min_reliability),
                float(self.appr_args.rps_max_reliability)
            )
        return reliability

    def _episode_shot_choices(self):
        raw = str(getattr(self.appr_args, 'rps_episode_shot_choices', '')).strip()
        choices = []
        for token in raw.split(',') if raw else []:
            try:
                value = int(token.strip())
            except ValueError:
                continue
            if value > 0 and value not in choices:
                choices.append(value)
        if not choices:
            choices = [max(1, int(self.appr_args.rps_episode_shots))]
        return choices

    def _pseudo_episode_examples(self, feature_bank, augmentation_bank,
                                 counts, dispersion, stability, margin):
        examples = []
        labels = []
        shot_choices = self._episode_shot_choices()
        min_samples = max(2, int(self.appr_args.rps_episode_min_samples))
        episodes_per_class = max(0, int(self.appr_args.rps_episode_per_class))
        ref_shots = max(float(self.appr_args.rps_ref_shots), 1.0)
        target_temp = max(
            float(self.appr_args.rps_calibration_target_temp), 1e-6)
        disp_temp = max(float(self.appr_args.rps_dispersion_temp), 1e-6)

        for class_id, features in feature_bank.items():
            n_samples = int(features.shape[0])
            if n_samples < min_samples or episodes_per_class <= 0:
                continue
            class_aug = augmentation_bank.get(class_id)
            if class_aug is None or int(class_aug.shape[0]) != n_samples:
                class_aug = torch.ones(n_samples, dtype=torch.float32)

            # Every eligible class contributes the same number of episodes for
            # every feasible shot size.  This prevents the calibrator from
            # degenerating into a lookup table dominated by one support size.
            for support_size in shot_choices:
                if support_size >= n_samples:
                    continue
                for _ in range(episodes_per_class):
                    perm = torch.randperm(n_samples)
                    support_idx = perm[:support_size]
                    query_idx = perm[support_size:]
                    support = features[support_idx]
                    query = features[query_idx]
                    support_proto = F.normalize(
                        support.mean(dim=0, keepdim=True), dim=1).squeeze(0)
                    query_proto = F.normalize(
                        query.mean(dim=0, keepdim=True), dim=1).squeeze(0)
                    squared_error = float((support_proto - query_proto).pow(2).sum().item())
                    target_reliability = math.exp(
                        -max(squared_error, 0.0) / target_temp)

                    support_dispersion = 1.0 - F.cosine_similarity(
                        F.normalize(support, dim=1),
                        support_proto.view(1, -1),
                        dim=1
                    ).mean().item()
                    shot_score = min(1.0, math.log1p(support_size) / math.log1p(ref_shots))
                    augmentation_score = float(class_aug[support_idx].mean().clamp(0.0, 1.0).item())
                    dispersion_score = math.exp(-max(support_dispersion, 0.0) / disp_temp)
                    stability_score = float(
                        ((stability[class_id] + 1.0) * 0.5).clamp(0.0, 1.0).item())
                    margin_score = float(torch.sigmoid(
                        margin[class_id] /
                        max(float(self.appr_args.rps_margin_temp), 1e-6)
                    ).item())
                    examples.append([
                        shot_score,
                        augmentation_score,
                        dispersion_score,
                        stability_score,
                        margin_score,
                    ])
                    labels.append(max(0.0, min(1.0, target_reliability)))

        if len(examples) == 0:
            return None, None
        return torch.tensor(examples, dtype=torch.float32), torch.tensor(labels, dtype=torch.float32)

    def _fit_reliability_calibrator(self, feature_bank, augmentation_bank,
                                    counts, dispersion, stability, margin):
        examples, labels = self._pseudo_episode_examples(
            feature_bank, augmentation_bank, counts, dispersion, stability, margin)
        local_calibrator = copy.deepcopy(self.calibrator)
        if examples is None:
            return local_calibrator, 0, None

        if self.current_round < int(self.appr_args.rps_calibrator_start_round):
            return local_calibrator, 0, None

        steps = max(0, int(self.appr_args.rps_calibrator_steps))
        if steps == 0 or str(self.appr_args.rps_reliability_mode) != 'learned':
            return local_calibrator, 0, None

        local_calibrator.train()
        optimizer = optim.Adam(
            local_calibrator.parameters(),
            lr=float(self.appr_args.rps_calibrator_lr)
        )
        for _ in range(steps):
            pred = local_calibrator(examples)
            loss = F.mse_loss(pred, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            local_calibrator.eval()
            final_predictions = local_calibrator(examples).detach()
        self.logger.info(
            'FedRPS local calibrator: examples: %d last_loss: %.6f '
            'target_mean: %.6f target_std: %.6f target_min: %.6f target_max: %.6f '
            'prediction_mean: %.6f prediction_std: %.6f' %
            (
                int(labels.numel()),
                float(loss.detach().item()),
                float(labels.mean().item()),
                float(labels.std(unbiased=False).item()),
                float(labels.min().item()),
                float(labels.max().item()),
                float(final_predictions.mean().item()),
                float(final_predictions.std(unbiased=False).item()),
            )
        )
        return local_calibrator, int(labels.numel()), float(loss.detach().item())

    def _aggregate_calibrator_updates(self):
        if len(self.round_calibrator_updates) == 0:
            return
        total_examples = sum(weight for _, weight in self.round_calibrator_updates)
        if total_examples <= 0:
            return

        aggregated = {}
        for name, value in self.calibrator.state_dict().items():
            aggregated[name] = torch.zeros_like(value)
        for state, weight in self.round_calibrator_updates:
            fraction = float(weight) / float(total_examples)
            for name in aggregated:
                aggregated[name] += state[name].to(aggregated[name]) * fraction
        self.calibrator.load_state_dict(aggregated)
        self.calibrator_seen += int(total_examples)
        self.logger.info(
            'FedRPS server calibrator: round_examples: %d total_examples: %d' %
            (int(total_examples), int(self.calibrator_seen))
        )

    def _prototype_margin(self, prototypes, observed):
        margin = torch.zeros(prototypes.shape[0], dtype=torch.float32)
        if not self._has_global_prototypes():
            return margin

        ready = self.prototype_ready.bool()
        usable = observed & ready
        if not usable.any():
            return margin
        global_prototypes = F.normalize(self.global_prototypes.float(), dim=1)
        for class_id in torch.where(usable)[0].tolist():
            local_proto = F.normalize(
                prototypes[class_id].view(1, -1).float(), dim=1).squeeze(0)
            correct = torch.dot(local_proto, global_prototypes[class_id])
            competitors = ready.clone()
            competitors[class_id] = False
            if competitors.any():
                competitor = torch.mv(global_prototypes[competitors], local_proto).max()
                margin[class_id] = correct - competitor
            else:
                margin[class_id] = correct
        return margin

    def _stats_loader(self, dataloader):
        return DataLoader(
            dataloader.dataset,
            batch_size=dataloader.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=dataloader.collate_fn,
            pin_memory=False,
            drop_last=False,
        )

    def _collect_prototype_stats(self, net, dataloader, party_id,
                                 calibrator=None, calibrator_seen=None):
        n_class = self._n_classes(net)
        net.eval()
        net.to(self.train_device)

        sum_features = None
        counts = torch.zeros(n_class, dtype=torch.long)
        augmentation_sum = torch.zeros(n_class, dtype=torch.float32)
        feature_bank = {class_id: [] for class_id in range(n_class)}
        augmentation_bank = {class_id: [] for class_id in range(n_class)}
        feature_bank_count = torch.zeros(n_class, dtype=torch.long)
        bank_limit = max(0, int(self.appr_args.rps_feature_bank_limit))

        first_loader = self._stats_loader(dataloader)
        second_loader = self._stats_loader(dataloader)
        use_two_views = int(self.appr_args.rps_aug_views) == 2

        with torch.no_grad():
            for (x_first, target_first), (x_second, target_second) in zip(
                    first_loader, second_loader):
                if not torch.equal(target_first, target_second):
                    raise RuntimeError('FedRPS statistics loaders lost sample alignment')
                x_first = x_first.to(self.train_device)
                target = target_first.to(self.train_device).long()
                _, features_first = net(x_first, return_features=True)
                features_first = F.normalize(features_first.detach(), dim=1)
                if use_two_views:
                    x_second = x_second.to(self.train_device)
                    _, features_second = net(x_second, return_features=True)
                    features_second = F.normalize(features_second.detach(), dim=1)
                else:
                    features_second = features_first

                features = F.normalize(
                    0.5 * (features_first + features_second), dim=1)
                augmentation = (
                    0.5 * (1.0 + F.cosine_similarity(
                        features_first, features_second, dim=1))
                ).clamp(0.0, 1.0)

                if sum_features is None:
                    feature_dim = int(features.shape[1])
                    sum_features = torch.zeros(n_class, feature_dim, device=features.device)

                for class_id in torch.unique(target).detach().cpu().tolist():
                    class_id = int(class_id)
                    mask = target == class_id
                    class_features = features[mask]
                    sum_features[class_id] += class_features.sum(dim=0)
                    count = int(mask.sum().item())
                    counts[class_id] += count
                    augmentation_sum[class_id] += augmentation[mask].sum().detach().cpu()

                    if bank_limit > 0:
                        remaining = bank_limit - int(feature_bank_count[class_id].item())
                        keep = min(max(remaining, 0), count)
                        if keep > 0:
                            feature_bank[class_id].append(
                                class_features[:keep].detach().cpu())
                            augmentation_bank[class_id].append(
                                augmentation[mask][:keep].detach().cpu())
                            feature_bank_count[class_id] += keep

        if sum_features is None:
            feature_dim = int(net.classifier.in_features)
            prototypes = torch.zeros(n_class, feature_dim)
        else:
            prototypes = sum_features.detach().cpu()
            observed = counts > 0
            prototypes[observed] = prototypes[observed] / counts[observed].float().view(-1, 1)
            prototypes[observed] = F.normalize(prototypes[observed], dim=1)

        dispersion = torch.zeros(n_class, dtype=torch.float32)
        for class_id in range(n_class):
            if len(feature_bank[class_id]) > 0:
                feature_bank[class_id] = torch.cat(feature_bank[class_id], dim=0)
                augmentation_bank[class_id] = torch.cat(
                    augmentation_bank[class_id], dim=0)
            else:
                feature_bank[class_id] = torch.empty(0, prototypes.shape[1])
                augmentation_bank[class_id] = torch.empty(0, dtype=torch.float32)

        # A second CPU-side pass over stored feature banks is cheap and keeps
        # the online CUDA path simple.
        for class_id, features in feature_bank.items():
            if features.numel() == 0:
                continue
            proto = prototypes[class_id].view(1, -1)
            dispersion[class_id] = 1.0 - F.cosine_similarity(
                F.normalize(features, dim=1), proto, dim=1).mean()

        observed = counts > 0
        augmentation_consistency = torch.zeros(n_class, dtype=torch.float32)
        augmentation_consistency[observed] = (
            augmentation_sum[observed] / counts[observed].float())

        stability = torch.zeros(n_class, dtype=torch.float32)
        prev = self.prev_client_prototypes.get(party_id)
        if prev is not None and prev.shape == prototypes.shape:
            stability[observed] = F.cosine_similarity(
                prototypes[observed], prev[observed], dim=1).detach().cpu()

        margin = self._prototype_margin(prototypes, observed)
        inputs = self._base_reliability_inputs(
            counts, augmentation_consistency, dispersion, stability, margin)
        reliability = self._compute_reliability(
            inputs, counts, calibrator=calibrator, seen=calibrator_seen)

        net.to('cpu')
        self._clear_cuda_cache()
        return {
            'prototypes': prototypes,
            'counts': counts,
            'dispersion': dispersion,
            'augmentation_consistency': augmentation_consistency,
            'stability': stability,
            'margin': margin,
            'reliability': reliability,
            'inputs': inputs.detach().cpu(),
            '_feature_bank': feature_bank,
            '_augmentation_bank': augmentation_bank,
        }

    def _build_client_train_state(self, stats, net=None):
        if not self._has_global_prototypes():
            return None

        prototypes = stats['prototypes']
        counts = stats['counts']
        reliability = stats['reliability']
        if prototypes.shape != self.global_prototypes.shape:
            return None

        ready = (counts > 0) & self.prototype_ready
        return {
            'global_prototypes': self.global_prototypes.detach().cpu().clone(),
            'ready': ready,
            'vacant_ready': (counts <= 0) & self.prototype_ready,
            'reliability': reliability,
            'classifier_weight': None if net is None else net.classifier.weight.detach().cpu().clone(),
            'classifier_bias': (
                None if net is None or net.classifier.bias is None
                else net.classifier.bias.detach().cpu().clone()
            ),
        }

    def _extra_local_loss(self, net, out, features, target, party_id):
        state = self.client_train_state.get(party_id)
        if state is None:
            return None

        loss = features.new_tensor(0.0)
        has_loss = False

        weight = float(self.appr_args.rps_align_weight)
        target = target.view(-1).long()
        if weight > 0.0:
            ready = state['ready'].to(device=target.device)
            valid = ready[target]
            if bool(valid.any().item()):
                global_prototypes = state['global_prototypes'].to(
                    device=features.device, dtype=features.dtype)
                target_proto = global_prototypes[target[valid]]
                feature_norm = F.normalize(features[valid], dim=1)
                sample_reliability = state['reliability'].to(
                    device=features.device, dtype=features.dtype)[target[valid]]
                shrinkage = (1.0 - sample_reliability).clamp_min(0.0)
                distances = 1.0 - F.cosine_similarity(
                    feature_norm, target_proto, dim=1)
                align_loss = (distances * shrinkage).sum() / shrinkage.sum().clamp_min(1e-8)
                loss = loss + weight * align_loss
                has_loss = True

        retention_weight = float(getattr(self.appr_args, 'rps_retention_weight', 0.0))
        if retention_weight > 0.0 and hasattr(net, 'classifier'):
            vacant_ready = state.get('vacant_ready')
            base_weight = state.get('classifier_weight')
            if vacant_ready is not None and base_weight is not None:
                vacant_ready = vacant_ready.to(device=net.classifier.weight.device)
                if bool(vacant_ready.any().item()):
                    old_weight = base_weight.to(device=net.classifier.weight.device,
                                                dtype=net.classifier.weight.dtype)
                    retain_loss = F.mse_loss(
                        net.classifier.weight[vacant_ready],
                        old_weight[vacant_ready]
                    )
                    base_bias = state.get('classifier_bias')
                    if base_bias is not None and net.classifier.bias is not None:
                        old_bias = base_bias.to(device=net.classifier.bias.device,
                                                dtype=net.classifier.bias.dtype)
                        retain_loss = retain_loss + F.mse_loss(
                            net.classifier.bias[vacant_ready],
                            old_bias[vacant_ready]
                        )
                    loss = loss + retention_weight * retain_loss
                    has_loss = True

        if not has_loss:
            return None
        return loss

    def local_training(self, comm_round):
        self.current_round = comm_round
        self.client_train_state = {}
        self.round_client_stats = {}
        self.round_calibrator_updates = []

        party_list_this_round = self.party_list_rounds[comm_round]
        nets_this_round = {k: self.party2nets[k] for k in party_list_this_round}

        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            net.load_state_dict(global_w)

        for party_id, net in nets_this_round.items():
            pre_stats = self._collect_prototype_stats(
                net, self.party2loaders[party_id], party_id)
            local_calibrator, n_examples, _ = self._fit_reliability_calibrator(
                pre_stats['_feature_bank'],
                pre_stats['_augmentation_bank'],
                pre_stats['counts'],
                pre_stats['dispersion'],
                pre_stats['stability'],
                pre_stats['margin'],
            )
            local_seen = self.calibrator_seen + n_examples
            pre_stats['reliability'] = self._compute_reliability(
                pre_stats['inputs'], pre_stats['counts'],
                calibrator=local_calibrator, seen=local_seen)
            if self._has_global_prototypes():
                self.client_train_state[party_id] = self._build_client_train_state(
                    pre_stats, net=net)

            if n_examples > 0:
                state = {
                    name: value.detach().cpu().clone()
                    for name, value in local_calibrator.state_dict().items()
                }
                self.round_calibrator_updates.append((state, n_examples))

            self._log_cuda_memory('client_%s_before_local' % str(party_id))
            self._local_training(party_id)
            if getattr(self.appr_args, 'cuda_gc_each_client', False):
                self._release_cuda_memory('client_%s_after_local_gc' % str(party_id))
            else:
                self._log_cuda_memory('client_%s_after_local' % str(party_id))

            post_stats = self._collect_prototype_stats(
                net, self.party2loaders[party_id], party_id,
                calibrator=local_calibrator, calibrator_seen=local_seen)
            post_stats.pop('_feature_bank', None)
            post_stats.pop('_augmentation_bank', None)
            self.round_client_stats[party_id] = post_stats
            self.prev_client_stats[party_id] = post_stats
            self.prev_client_prototypes[party_id] = (
                post_stats['prototypes'].detach().clone())
            observed = post_stats['counts'] > 0
            if observed.any():
                self.logger.info(
                    'FedRPS upload client %s mean_reliability: %.6f observed_classes: %d '
                    'mean_augmentation_consistency: %.6f' %
                    (
                        str(party_id),
                        float(post_stats['reliability'][observed].mean().item()),
                        int(observed.sum().item()),
                        float(post_stats['augmentation_consistency'][observed].mean().item()),
                    )
                )

        return nets_this_round

    def _update_global_prototypes(self):
        if len(self.round_client_stats) == 0:
            return

        first_stats = next(iter(self.round_client_stats.values()))
        n_class, feature_dim = first_stats['prototypes'].shape
        if self.global_prototypes is None or self.global_prototypes.shape != (n_class, feature_dim):
            self.global_prototypes = torch.zeros(n_class, feature_dim)
            self.prototype_ready = torch.zeros(n_class, dtype=torch.bool)

        weighted_sum = torch.zeros_like(self.global_prototypes)
        weight_sum = torch.zeros(n_class, dtype=torch.float32)

        for stats in self.round_client_stats.values():
            observed = stats['counts'] > 0
            reliability = stats['reliability'].float()
            weights = reliability * observed.float()
            weighted_sum += stats['prototypes'] * weights.view(-1, 1)
            weight_sum += weights

        updated = weight_sum > 0.0
        if not updated.any():
            return

        new_classes = updated & (~self.prototype_ready)
        old_classes = updated & self.prototype_ready
        mean_memory_momentum = 0.0

        if new_classes.any():
            self.global_prototypes[new_classes] = F.normalize(
                weighted_sum[new_classes] / weight_sum[new_classes].view(-1, 1),
                dim=1
            )
        if old_classes.any():
            old_proto = self.global_prototypes[old_classes]
            new_proto = F.normalize(
                weighted_sum[old_classes] / weight_sum[old_classes].view(-1, 1),
                dim=1
            )
            eta = float(getattr(self.appr_args, 'rps_memory_eta', 0.0))
            if eta > 0.0:
                momentum = torch.exp(
                    -eta * weight_sum[old_classes]).clamp(0.0, 1.0).view(-1, 1)
            else:
                fixed = min(1.0, max(0.0, float(self.appr_args.rps_proto_momentum)))
                momentum = new_proto.new_full((new_proto.shape[0], 1), fixed)
            mean_memory_momentum = float(momentum.mean().item())
            self.global_prototypes[old_classes] = F.normalize(
                momentum * old_proto + (1.0 - momentum) * new_proto,
                dim=1
            )

        self.prototype_ready[updated] = True
        self.logger.info(
            'FedRPS server prototypes: round: %d updated_classes: %d ready_classes: %d '
            'mean_update_reliability: %.6f mean_memory_momentum: %.6f' %
            (
                self.current_round,
                int(updated.sum().item()),
                int(self.prototype_ready.sum().item()),
                float(weight_sum[updated].mean().item()),
                mean_memory_momentum,
            )
        )

    def global_aggregation(self, nets_this_round):
        super().global_aggregation(nets_this_round)
        self._aggregate_calibrator_updates()
        self._update_global_prototypes()
