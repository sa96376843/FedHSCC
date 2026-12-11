# *************************************************************************
# FedRF-HSCC: Robust and Fair Federated HSCC.
#
# This method extends FedHSCC with:
#   1. CCRS (Client Collapse Risk Score)
#   2. adaptive local HSCC regularization
#   3. CCRS-based reliability weighting
#   4. fairness compensation for under-performing normal clients
# *************************************************************************

import os
import time
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.optim as optim
from .fedavg import FedAvg

import sys
sys.path.insert(0, '../')
from utils import compute_accuracy
from loss import FedHSCCLoss


class FedRFHSCC(FedAvg):

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super(FedRFHSCC, self).__init__(args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl)


    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()

        # Optional HSCC local regularization
        parser.add_argument('--hscc', '-fedhscc', '--fedhscc',
                            dest='fedhscc', action='store_true',
                            help='whether to apply HSCC during local training')
        parser.add_argument('--hscc_beta', type=float, default=5,
                            help='weight for weak-correlation L1 penalty')
        parser.add_argument('--hscc_gamma', type=float, default=10,
                            help='weight for strong-correlation squared penalty')
        parser.add_argument('--hscc_tau', type=float, default=0.75,
                            help='percentile threshold for strong covariance terms')

        # CCRS = alpha * R_strong + beta * D_rank + gamma * G_strong
        parser.add_argument('--ccrs_alpha', type=float, default=0.3,
                            help='weight of strong-correlation ratio in CCRS')
        parser.add_argument('--ccrs_beta', type=float, default=0.5,
                            help='weight of effective-rank drop in CCRS')
        parser.add_argument('--ccrs_gamma', type=float, default=0.2,
                            help='weight of strong-correlation concentration in CCRS')
        parser.add_argument('--ccrs_top_ratio', type=float, default=0.1,
                            help='top ratio m used in G_strong')
        parser.add_argument('--ccrs_mode', type=str, default='block',
                            help='feature preprocessing mode for CCRS: block or prefix')
        parser.add_argument('--ccrs_blocks', type=int, default=64,
                            help='number of feature blocks for block CCRS')
        parser.add_argument('--ccrs_feature_dim', type=int, default=128,
                            help='number of prefix feature dimensions for prefix CCRS')
        parser.add_argument('--ccrs_batches', type=int, default=2,
                            help='number of batches used to estimate CCRS before local training; <=0 uses all')

        # Robust and fair aggregation
        parser.add_argument('--server_lr', type=float, default=0.85,
                            help='server learning rate for global update')
        parser.add_argument('--reliability_rho', type=float, default=0.4,
                            help='rho in reliability weight exp(-rho * CCRS_k)')
        parser.add_argument('--ccrs_z_threshold', type=float, default=1.25,
                            help='only penalize clients whose CCRS z-score exceeds this threshold')
        parser.add_argument('--fairness_eta', type=float, default=0.03,
                            help='eta in fairness compensation exp(eta * gap_k)')
        parser.add_argument('--fairness_metric', type=str, default='loss',
                            help='fairness metric: loss or acc')
        parser.add_argument('--fairness_clip', type=float, default=1.25,
                            help='maximum value of fairness compensation q_k')
        parser.add_argument('--rf_warmup_rounds', type=int, default=60,
                            help='rounds using plain FedHSCC before enabling robust-fair factors')
        parser.add_argument('--rf_ramp_rounds', type=int, default=60,
                            help='rounds to linearly ramp robust-fair factors from 0 to 1')
        parser.add_argument('--max_rf_scale', type=float, default=0.5,
                            help='upper bound of robust-fair factor strength')
        parser.add_argument('--agg_eps', type=float, default=1e-8,
                            help='epsilon for numerical stability')

        return parser.parse_args(extra_args)


    def run_fed(self):
        round_times = []

        for comm_round in range(self.args.n_comm_round):
            if getattr(self.args, 'measure_time', False):
                round_start = time.perf_counter()

            self.logger.info("in comm round:" + str(comm_round))

            rf_scale = self._rf_scale(comm_round)
            nets_this_round, party2stats = self.local_training(comm_round, rf_scale)
            aggregation_weights = self.global_aggregation(nets_this_round, party2stats, rf_scale)

            self.global_net.cuda()
            train_acc, train_loss = compute_accuracy(self.global_net, self.global_train_dl)
            test_acc, test_loss = compute_accuracy(self.global_net, self.test_dl)
            self.global_net.to('cpu')

            self.logger.info('>> Global Model Train accuracy: %f' % train_acc)
            self.logger.info('>> Global Model Test accuracy: %f' % test_acc)
            self.logger.info('>> Global Model Train loss: %f' % train_loss)
            self.logger.info('>> Aggregation weights: %s' % str(aggregation_weights))
            self.logger.info('>> Client stats: %s' % str(party2stats))
            self.logger.info('>> RF scale: %f' % rf_scale)

            if (comm_round + 1) % self.args.print_interval == 0:
                print('round: ', str(comm_round))
                print('>> Global Model Train accuracy: %f' % train_acc)
                print('>> Global Model Test accuracy: %f' % test_acc)
                print('>> Global Model Train loss: %f' % train_loss)
                print('>> Aggregation weights: ', aggregation_weights)
                print('>> RF scale: %f' % rf_scale)

            if (comm_round + 1) % self.args.save_interval == 0:
                torch.save(self.global_net.state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'globalmodel_' + self.args.log_file_name + '.pth'))
                torch.save(self.party2nets[0].state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'localmodel0_' + self.args.log_file_name + '.pth'))

            if getattr(self.args, 'measure_time', False):
                round_time = time.perf_counter() - round_start
                round_times.append(round_time)
                self.logger.info(f"Communication round {comm_round + 1} time: {round_time:.4f} seconds")

        if getattr(self.args, 'measure_time', False) and len(round_times) > 0:
            avg_time = sum(round_times) / len(round_times)
            var = sum((t - avg_time) ** 2 for t in round_times) / len(round_times)
            std_time = var ** 0.5
            self.logger.info(f"Average communication time per round: {avg_time:.4f} +/- {std_time:.4f} seconds")
            print(f"Average communication time per round: {avg_time:.4f} +/- {std_time:.4f} seconds")


    def _rf_scale(self, comm_round):
        if comm_round < self.appr_args.rf_warmup_rounds:
            return 0.0

        max_scale = getattr(self.appr_args, 'max_rf_scale', 1.0)
        if self.appr_args.rf_ramp_rounds <= 0:
            return max_scale

        ramp_pos = comm_round - self.appr_args.rf_warmup_rounds + 1
        return min(max_scale, float(ramp_pos) / float(self.appr_args.rf_ramp_rounds))


    def local_training(self, comm_round, rf_scale):
        party_list_this_round = self.party_list_rounds[comm_round]
        nets_this_round = {k: self.party2nets[k] for k in party_list_this_round}

        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            net.load_state_dict(global_w)

        party2stats = {}
        for party_id in nets_this_round:
            party2stats[party_id] = self._local_training(party_id, rf_scale)

        return nets_this_round, party2stats


    def _local_training(self, party_id, rf_scale):
        net = self.party2nets[party_id]
        net.train()
        net.cuda()

        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.test_dl

        self.logger.info('Training network %s' % str(party_id))
        self.logger.info('n_training: %d' % len(train_dataloader))
        self.logger.info('n_test: %d' % len(test_dataloader))

        # CCRS is estimated before local optimization using the current global
        # model copied to the client. The score participates in robust server
        # aggregation.
        ccrs_stats = self._estimate_client_ccrs_and_perf(net, train_dataloader)
        use_fedhscc = getattr(self.appr_args, 'fedhscc', False)

        if self.args.optimizer == 'adam':
            optimizer = optim.Adam(filter(lambda p: p.requires_grad, net.parameters()),
                                   lr=self.args.lr, weight_decay=self.args.weight_decay)
        else:
            optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()),
                                  lr=self.args.lr, momentum=self.args.rho, weight_decay=self.args.weight_decay)

        criterion = nn.CrossEntropyLoss()
        fedhscc = None
        if use_fedhscc:
            fedhscc = FedHSCCLoss(
                beta=self.appr_args.hscc_beta,
                gamma=self.appr_args.hscc_gamma,
                tau=self.appr_args.hscc_tau
            )

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            epoch_ce_loss_collector = []
            epoch_hscc_loss_collector = []

            for batch_idx, (x, target) in enumerate(train_dataloader):
                x, target = x.cuda(), target.cuda()
                target = target.long()

                optimizer.zero_grad()
                if use_fedhscc:
                    out, features = net(x, return_features=True)
                    ce_loss = criterion(out, target)
                    hscc_loss = fedhscc(features)
                    loss = ce_loss + hscc_loss
                    hscc_loss_value = hscc_loss.item()
                else:
                    out = net(x)
                    ce_loss = criterion(out, target)
                    loss = ce_loss
                    hscc_loss_value = 0.0

                loss.backward()
                optimizer.step()

                epoch_loss_collector.append(loss.item())
                epoch_ce_loss_collector.append(ce_loss.item())
                epoch_hscc_loss_collector.append(hscc_loss_value)

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            epoch_ce_loss = sum(epoch_ce_loss_collector) / len(epoch_ce_loss_collector)
            epoch_hscc_loss = sum(epoch_hscc_loss_collector) / len(epoch_hscc_loss_collector)
            self.logger.info('Epoch: %d Loss: %f CE: %f HSCC: %f' %
                             (epoch, epoch_loss, epoch_ce_loss, epoch_hscc_loss))

        train_acc, train_loss = compute_accuracy(net, train_dataloader)
        test_acc, _ = compute_accuracy(net, test_dataloader)
        self.logger.info('>> Training accuracy: %f' % train_acc)
        self.logger.info('>> Test accuracy: %f' % test_acc)
        net.to('cpu')

        ccrs_stats.update({
            'rf_scale': float(rf_scale),
            'train_loss_after': float(train_loss),
            'train_acc_after': float(train_acc)
        })
        return ccrs_stats


    def global_aggregation(self, nets_this_round, party2stats, rf_scale):
        party_ids = list(nets_this_round.keys())
        sample_counts = torch.tensor(
            [float(len(self.party2loaders[party_id].dataset)) for party_id in party_ids])
        p_weights = sample_counts / torch.clamp(sample_counts.sum(), min=self.appr_args.agg_eps)

        ccrs_values = torch.tensor([float(party2stats[party_id]['ccrs']) for party_id in party_ids])
        ccrs_mean = ccrs_values.mean()
        ccrs_std = ccrs_values.std(unbiased=False)
        ccrs_z = (ccrs_values - ccrs_mean) / torch.clamp(ccrs_std, min=self.appr_args.agg_eps)
        ccrs_excess = torch.clamp(ccrs_z - self.appr_args.ccrs_z_threshold, min=0.0)
        reliability_weights = torch.exp(-rf_scale * self.appr_args.reliability_rho * ccrs_excess)

        if self.appr_args.fairness_metric == 'loss':
            losses = torch.tensor([float(party2stats[party_id]['loss']) for party_id in party_ids])
            mean_loss = losses.mean()
            gaps = torch.clamp(losses - mean_loss, min=0.0)
        elif self.appr_args.fairness_metric == 'acc':
            accuracies = torch.tensor([float(party2stats[party_id]['acc']) for party_id in party_ids])
            mean_acc = accuracies.mean()
            gaps = torch.clamp(mean_acc - accuracies, min=0.0)
        else:
            raise NotImplementedError('fairness metric not supported')

        # Fairness compensation should mainly help weak but normal clients.
        # If a client is a CCRS outlier, its fairness boost is damped so that
        # noisy or abnormal clients are not amplified simply because their loss
        # is high.
        normal_gate = torch.exp(-ccrs_excess)
        fairness_weights = torch.exp(rf_scale * self.appr_args.fairness_eta * gaps * normal_gate)
        fairness_weights = torch.clamp(fairness_weights, max=self.appr_args.fairness_clip)

        aggregation_weights = p_weights * reliability_weights * fairness_weights
        aggregation_weights = aggregation_weights / torch.clamp(
            aggregation_weights.sum(), min=self.appr_args.agg_eps)

        self.logger.info('>> p weights: %s' % str({party_ids[i]: p_weights[i].item() for i in range(len(party_ids))}))
        self.logger.info('>> reliability weights: %s' %
                         str({party_ids[i]: reliability_weights[i].item() for i in range(len(party_ids))}))
        self.logger.info('>> fairness weights: %s' %
                         str({party_ids[i]: fairness_weights[i].item() for i in range(len(party_ids))}))
        self.logger.info('>> CCRS z-scores: %s' %
                         str({party_ids[i]: ccrs_z[i].item() for i in range(len(party_ids))}))

        global_w = self.global_net.state_dict()
        global_w_init = {key: value.clone() for key, value in global_w.items()}

        for key in global_w:
            if not torch.is_floating_point(global_w[key]):
                first_net = next(iter(nets_this_round.values()))
                global_w[key] = first_net.state_dict()[key]
                continue

            global_update = torch.zeros_like(global_w[key])
            for net_id, net in enumerate(nets_this_round.values()):
                net_para = net.state_dict()
                delta_theta = net_para[key] - global_w_init[key]
                global_update += aggregation_weights[net_id] * delta_theta
            global_w[key] = global_w_init[key] + self.appr_args.server_lr * global_update

        self.global_net.load_state_dict(global_w)
        return {party_ids[i]: aggregation_weights[i].item() for i in range(len(party_ids))}


    def _estimate_client_ccrs_and_perf(self, net, dataloader):
        was_training = net.training
        net.eval()

        criterion = nn.CrossEntropyLoss()
        ccrs_collector = []
        r_strong_collector = []
        d_rank_collector = []
        g_strong_collector = []
        loss_collector = []
        correct, total = 0, 0

        with torch.no_grad():
            for batch_idx, (x, target) in enumerate(dataloader):
                if self.appr_args.ccrs_batches > 0 and batch_idx >= self.appr_args.ccrs_batches:
                    break

                x, target = x.cuda(), target.cuda()
                target = target.long()
                out, features = net(x, return_features=True)
                loss = criterion(out, target)

                ccrs, r_strong, d_rank, g_strong = self._compute_ccrs(features)
                ccrs_collector.append(ccrs)
                r_strong_collector.append(r_strong)
                d_rank_collector.append(d_rank)
                g_strong_collector.append(g_strong)
                loss_collector.append(loss.item())

                _, pred_label = torch.max(out.data, 1)
                total += x.data.size()[0]
                correct += (pred_label == target.data).sum().item()

        if was_training:
            net.train()

        if len(ccrs_collector) == 0:
            return {
                'ccrs': 0.0,
                'r_strong': 0.0,
                'd_rank': 0.0,
                'g_strong': 0.0,
                'loss': 0.0,
                'acc': 0.0
            }

        return {
            'ccrs': float(sum(ccrs_collector) / len(ccrs_collector)),
            'r_strong': float(sum(r_strong_collector) / len(r_strong_collector)),
            'd_rank': float(sum(d_rank_collector) / len(d_rank_collector)),
            'g_strong': float(sum(g_strong_collector) / len(g_strong_collector)),
            'loss': float(sum(loss_collector) / len(loss_collector)),
            'acc': float(correct / max(total, 1))
        }


    def _compute_ccrs(self, features):
        x = self._prepare_ccrs_features(features)
        n_samples, dim = x.shape
        if n_samples <= 1 or dim <= 1:
            return 0.0, 0.0, 0.0, 0.0

        x_centered = x - x.mean(dim=0, keepdim=True)
        x_norm = x_centered / torch.sqrt(1e-8 + x.var(dim=0, keepdim=True))
        corr_mat = torch.matmul(x_norm.t(), x_norm) / max(n_samples - 1, 1)
        cov_mat = torch.matmul(x_centered.t(), x_centered) / max(n_samples - 1, 1)

        mask_offdiag = ~torch.eye(dim, dtype=torch.bool, device=features.device)
        corr_offdiag = corr_mat[mask_offdiag]
        abs_corr_offdiag = torch.abs(corr_offdiag)
        tau = torch.quantile(abs_corr_offdiag, self.appr_args.hscc_tau)

        # R_strong: ratio of strong off-diagonal correlations.
        r_strong = (abs_corr_offdiag > tau).float().mean()

        # D_rank: effective-rank drop of local feature covariance.
        eigenvalues = torch.linalg.eigvalsh(cov_mat)
        eigenvalues = torch.clamp(eigenvalues, min=1e-8)
        prob = eigenvalues / torch.clamp(eigenvalues.sum(), min=1e-8)
        entropy = -(prob * torch.log(prob + 1e-8)).sum()
        erank = torch.exp(entropy)
        d_rank = 1.0 - erank / dim
        d_rank = torch.clamp(d_rank, min=0.0, max=1.0)

        # G_strong: concentration of total correlation mass in top-m pairs.
        top_m = max(1, int(abs_corr_offdiag.numel() * self.appr_args.ccrs_top_ratio))
        top_values = torch.topk(abs_corr_offdiag, k=top_m).values
        g_strong = top_values.sum() / torch.clamp(abs_corr_offdiag.sum(), min=1e-8)

        ccrs = (self.appr_args.ccrs_alpha * r_strong +
                self.appr_args.ccrs_beta * d_rank +
                self.appr_args.ccrs_gamma * g_strong)

        return ccrs.item(), r_strong.item(), d_rank.item(), g_strong.item()


    def _prepare_ccrs_features(self, features):
        if self.appr_args.ccrs_mode == 'block':
            return self._block_features(features, self.appr_args.ccrs_blocks)
        elif self.appr_args.ccrs_mode == 'prefix':
            dim = max(2, self.appr_args.ccrs_feature_dim)
            feature_dim = features.size(1)
            if feature_dim >= dim:
                return features[:, :dim]

            pad = torch.zeros(features.size(0), dim - feature_dim, device=features.device)
            return torch.cat([features, pad], dim=1)
        else:
            raise NotImplementedError('CCRS feature mode not supported')


    def _block_features(self, features, n_blocks):
        n_blocks = max(2, n_blocks)
        feature_dim = features.size(1)

        if feature_dim < n_blocks:
            pad = torch.zeros(features.size(0), n_blocks - feature_dim, device=features.device)
            features = torch.cat([features, pad], dim=1)
            feature_dim = features.size(1)

        block_ids = torch.linspace(0, feature_dim, steps=n_blocks + 1, device=features.device).long()
        block_representations = []
        for block_id in range(n_blocks):
            start = block_ids[block_id].item()
            end = block_ids[block_id + 1].item()
            if end <= start:
                end = start + 1
            block_representations.append(features[:, start:end].mean(dim=1, keepdim=True))

        return torch.cat(block_representations, dim=1)
