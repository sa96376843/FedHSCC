import sys
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.optim as optim

sys.path.insert(0, '../')
from approach.fedavg import FedAvg


class DiscriminativeHSCCLoss(nn.Module):
    """HSCC regularization gated by batch-wise discriminative feature scores."""

    def __init__(self, beta=5.0, gamma=10.0, tau=0.75,
                 gate_min=0.2, gate_max=2.0, gate_power=1.0):
        super(DiscriminativeHSCCLoss, self).__init__()
        self.eps = 1e-8
        self.beta = beta
        self.gamma = gamma
        self.tau = tau
        self.gate_min = gate_min
        self.gate_max = gate_max
        self.gate_power = gate_power

    def compute_gate(self, x, target):
        n_samples, n_features = x.shape
        if n_samples <= 1 or n_features <= 1:
            return torch.ones(n_features, device=x.device, dtype=x.dtype)

        with torch.no_grad():
            z = x.detach()
            labels = target.detach().long()
            classes = torch.unique(labels)
            if classes.numel() <= 1:
                return torch.ones(n_features, device=x.device, dtype=x.dtype)

            global_mean = z.mean(dim=0)
            between = torch.zeros(n_features, device=x.device, dtype=x.dtype)
            within = torch.zeros(n_features, device=x.device, dtype=x.dtype)

            for cls in classes:
                cls_mask = labels == cls
                cls_z = z[cls_mask]
                cls_count = cls_z.shape[0]
                if cls_count == 0:
                    continue
                cls_mean = cls_z.mean(dim=0)
                between = between + (float(cls_count) / float(n_samples)) * (cls_mean - global_mean).pow(2)
                within = within + (cls_z - cls_mean).pow(2).sum(dim=0) / float(n_samples)

            score = between / (between + within + self.eps)
            score = torch.nan_to_num(score, nan=0.0, posinf=1.0, neginf=0.0)
            score = score.clamp(min=0.0, max=1.0)
            if self.gate_power != 1.0:
                score = score.clamp_min(self.eps).pow(self.gate_power)

            gate = score.clamp(min=self.gate_min, max=1.0)
            gate = gate / gate.mean().clamp_min(self.eps)
            gate = gate.clamp(min=self.gate_min, max=self.gate_max)
            return gate.detach()

    def forward(self, x, gate=None):
        n_samples, n_features = x.shape
        if n_samples <= 1 or n_features <= 1:
            return torch.tensor(0.0, device=x.device, dtype=x.dtype)

        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))
        corr_mat = torch.mm(x_norm.T, x_norm) / (n_samples - 1)

        mask_offdiag = ~torch.eye(n_features, dtype=torch.bool, device=x.device)
        corr_offdiag = corr_mat[mask_offdiag]
        corr_abs = torch.abs(corr_offdiag.detach())
        tau = torch.quantile(corr_abs, self.tau)
        mask_strong = corr_abs > tau

        penalty = torch.empty_like(corr_offdiag)
        penalty[mask_strong] = self.gamma * corr_offdiag[mask_strong].pow(2)
        penalty[~mask_strong] = self.beta * torch.abs(corr_offdiag[~mask_strong])

        if gate is None:
            pair_weight = torch.ones_like(corr_offdiag)
        else:
            gate = gate.to(device=x.device, dtype=x.dtype).detach()
            pair_weight = torch.outer(gate, gate)[mask_offdiag]

        loss = torch.sum(pair_weight * penalty) / pair_weight.sum().clamp_min(self.eps)
        return loss / 2.0


class FedDHSCC(FedAvg):
    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        # Initialize before FedAvg applies an atomic resume checkpoint so
        # subclasses can restore their client-side EMA state safely.
        self.client_gates = {}
        super(FedDHSCC, self).__init__(args, appr_args, logger, party_list_rounds,
                                       party2nets, global_net,
                                       party2loaders, global_train_dl, test_dl)

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--dhscc_beta', type=float, default=5.0,
                            help='weight for weak-correlation L1 penalty')
        parser.add_argument('--dhscc_gamma', type=float, default=10.0,
                            help='weight for strong-correlation squared penalty')
        parser.add_argument('--dhscc_tau', type=float, default=0.75,
                            help='percentile threshold of the D-HSCC loss')
        parser.add_argument('--dhscc_weight', type=float, default=1.0,
                            help='coefficient of the D-HSCC loss')
        parser.add_argument('--dhscc_gate_momentum', type=float, default=0.9,
                            help='EMA momentum for client feature gates')
        parser.add_argument('--dhscc_gate_min', type=float, default=0.2,
                            help='minimum discriminative gate value')
        parser.add_argument('--dhscc_gate_max', type=float, default=2.0,
                            help='maximum discriminative gate value after normalization')
        parser.add_argument('--dhscc_gate_power', type=float, default=1.0,
                            help='power transform applied to discriminative scores')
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
                            help='device used for local training and global evaluation')
        return parser.parse_args(extra_args)

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature.update({
            'dhscc_beta': float(self.appr_args.dhscc_beta),
            'dhscc_gamma': float(self.appr_args.dhscc_gamma),
            'dhscc_tau': float(self.appr_args.dhscc_tau),
            'dhscc_weight': float(self.appr_args.dhscc_weight),
            'dhscc_gate_momentum': float(self.appr_args.dhscc_gate_momentum),
            'dhscc_gate_min': float(self.appr_args.dhscc_gate_min),
            'dhscc_gate_max': float(self.appr_args.dhscc_gate_max),
            'dhscc_gate_power': float(self.appr_args.dhscc_gate_power),
        })
        return signature

    def _extra_resume_state(self):
        return {
            'dhscc_client_gates': {
                int(party_id): gate.detach().cpu().clone()
                for party_id, gate in self.client_gates.items()
            }
        }

    def _restore_extra_resume_state(self, state):
        if state is None:
            if self.start_comm_round > 0:
                raise ValueError(
                    'FedDHSCC resume checkpoint lacks client gate EMA state'
                )
            return
        gates = state.get('dhscc_client_gates')
        if gates is None:
            raise ValueError(
                'FedDHSCC resume checkpoint lacks client gate EMA state'
            )
        self.client_gates = {
            int(party_id): gate.detach().cpu().clone()
            for party_id, gate in gates.items()
        }

    def _ema_gate(self, party_id, batch_gate):
        momentum = min(max(float(self.appr_args.dhscc_gate_momentum), 0.0), 1.0)
        prev_gate = self.client_gates.get(party_id)
        if prev_gate is not None and prev_gate.numel() == batch_gate.numel():
            prev_gate = prev_gate.to(device=batch_gate.device, dtype=batch_gate.dtype)
            gate = momentum * prev_gate + (1.0 - momentum) * batch_gate
        else:
            gate = batch_gate
        self.client_gates[party_id] = gate.detach().cpu()
        return gate.detach()

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        net.train()
        net.cuda()

        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.test_dl

        self.logger.info('Training network %s' % str(party_id))
        self.logger.info('n_training: %d' % len(train_dataloader))
        self.logger.info('n_test: %d' % len(test_dataloader))

        skip_local_eval = getattr(self.appr_args, 'skip_local_eval', False)
        if skip_local_eval:
            self.logger.info('>> Pre-Training local evaluation skipped')
        else:
            train_acc, _ = self._compute_local_accuracy(net, train_dataloader, restore_cuda=True)
            test_acc, _ = self._compute_local_accuracy(net, test_dataloader, restore_cuda=True)
            self.logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
            self.logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

        optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()),
                              lr=self.args.lr, momentum=self.args.rho, weight_decay=self.args.weight_decay)
        criterion = nn.CrossEntropyLoss()
        dhscc = DiscriminativeHSCCLoss(
            beta=self.appr_args.dhscc_beta,
            gamma=self.appr_args.dhscc_gamma,
            tau=self.appr_args.dhscc_tau,
            gate_min=self.appr_args.dhscc_gate_min,
            gate_max=self.appr_args.dhscc_gate_max,
            gate_power=self.appr_args.dhscc_gate_power
        )

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            epoch_ce_loss_collector = []
            epoch_dhscc_loss_collector = []
            epoch_gate_mean_collector = []

            for batch_idx, (x, target) in enumerate(train_dataloader):
                x, target = x.cuda(), target.cuda()
                target = target.long()
                optimizer.zero_grad()

                out, features = net(x, return_features=True)
                loss_ce = criterion(out, target)

                batch_gate = dhscc.compute_gate(features, target)
                gate = self._ema_gate(party_id, batch_gate)
                loss_dhscc = dhscc(features, gate=gate)
                loss = loss_ce + self.appr_args.dhscc_weight * loss_dhscc

                loss.backward()
                optimizer.step()

                epoch_loss_collector.append(loss.item())
                epoch_ce_loss_collector.append(loss_ce.item())
                epoch_dhscc_loss_collector.append(loss_dhscc.item())
                epoch_gate_mean_collector.append(gate.mean().item())

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            epoch_ce_loss = sum(epoch_ce_loss_collector) / len(epoch_ce_loss_collector)
            epoch_dhscc_loss = sum(epoch_dhscc_loss_collector) / len(epoch_dhscc_loss_collector)
            epoch_gate_mean = sum(epoch_gate_mean_collector) / len(epoch_gate_mean_collector)
            self.logger.info('Epoch: %d Loss: %f CE: %f DHSCC: %f GateMean: %f' %
                             (epoch, epoch_loss, epoch_ce_loss, epoch_dhscc_loss, epoch_gate_mean))

        if skip_local_eval:
            self.logger.info('>> Post-Training local evaluation skipped')
        else:
            train_acc, _ = self._compute_local_accuracy(net, train_dataloader, restore_cuda=True)
            test_acc, _ = self._compute_local_accuracy(net, test_dataloader, restore_cuda=False)
            self.logger.info('>> Training accuracy: %f' % train_acc)
            self.logger.info('>> Test accuracy: %f' % test_acc)

        net.to('cpu')
        return
