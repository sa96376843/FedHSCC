# *************************************************************************
# FedLS: Liquid-Solid Split FedAvg.
#
# Solid part: the original CNN feature extractor, shared by FedAvg.
# Liquid part: a local CfC-like dynamic head, kept private on each client.
#
# Ablation usage:
#   FedAvg + LS        : --approach=fedls
#   FedAvg + HSCC + LS : --approach=fedls --hscc
# *************************************************************************

import copy
import os
import time
from argparse import ArgumentParser
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from .fedavg import FedAvg

import sys
sys.path.insert(0, '../')
from utils import compute_accuracy
from loss import FedHSCCLoss


class Identity(nn.Module):
    def forward(self, x):
        return x


class LiquidHead(nn.Module):
    # A lightweight CfC-like head. It uses input-dependent gates and a learned
    # time constant to produce a closed-form state interpolation.
    def __init__(self, input_dim, hidden_dim, num_classes):
        super(LiquidHead, self).__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.gate = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.tau = nn.Linear(input_dim + hidden_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.skip_classifier = nn.Linear(input_dim, num_classes)

    def forward(self, features):
        h0 = torch.tanh(self.input_proj(features))
        combined = torch.cat([features, h0], dim=1)

        candidate = torch.tanh(self.candidate(combined))
        gate = torch.sigmoid(self.gate(combined))
        tau = torch.sigmoid(self.tau(combined)) + 1e-3

        decay = torch.exp(-tau)
        hidden = decay * h0 + (1.0 - decay) * (gate * candidate + (1.0 - gate) * h0)
        return self.classifier(hidden) + self.skip_classifier(features)


class SolidLiquidModel(nn.Module):
    def __init__(self, solid_net, liquid_head):
        super(SolidLiquidModel, self).__init__()
        self.solid = solid_net
        self.liquid = liquid_head

    def forward(self, x, return_features=False):
        features = extract_solid_features(self.solid, x)
        out = self.liquid(features)
        if return_features:
            return out, features
        return out


class SolidLiquidEnsembleModel(nn.Module):
    def __init__(self, solid_net, liquid_heads):
        super(SolidLiquidEnsembleModel, self).__init__()
        self.solid = solid_net
        self.liquid_heads = nn.ModuleList(liquid_heads)

    def forward(self, x):
        features = extract_solid_features(self.solid, x)
        logits = [head(features) for head in self.liquid_heads]
        return torch.stack(logits, dim=0).mean(dim=0)


def extract_solid_features(solid_net, x):
    # MobileNetV2 in this repo supports return_logits=False, while ResNet
    # variants support return_features=True. This helper keeps FedLS compatible
    # with both families without editing the network definitions.
    try:
        return solid_net(x, return_logits=False)
    except TypeError:
        _, features = solid_net(x, return_features=True)
        return features


class FedLS(FedAvg):

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super(FedLS, self).__init__(args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl)

        self.feature_dim, self.num_classes = self._infer_dims(global_net)
        self.liquid_hidden_dim = self.appr_args.liquid_hidden_dim
        if self.liquid_hidden_dim <= 0:
            self.liquid_hidden_dim = min(self.feature_dim, 256)
        self.logger.info('FedLS feature_dim: %d liquid_hidden_dim: %d' %
                         (self.feature_dim, self.liquid_hidden_dim))

        self.party2liquid = {
            party_id: LiquidHead(self.feature_dim, self.liquid_hidden_dim, self.num_classes)
            for party_id in self.party2nets
        }

        for net in self.party2nets.values():
            self._remove_classifier(net)
        self._remove_classifier(self.global_net)

        self.party2eval_loaders = {}
        self._build_local_eval_loaders()


    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()

        # LS arguments
        parser.add_argument('--liquid_hidden_dim', type=int, default=0,
                            help='hidden dimension of the local liquid head; 0 means min(feature_dim, 256)')
        parser.add_argument('--liquid_lr_scale', type=float, default=1.0,
                            help='learning-rate scale for local liquid head')
        parser.add_argument('--local_eval_fraction', type=float, default=0.1,
                            help='fraction of each client data held out for personalized evaluation')
        parser.add_argument('--local_eval_min_size', type=int, default=10,
                            help='minimum local eval size when local_eval_fraction > 0')

        # Optional HSCC component for FedAvg + HSCC + LS ablation
        parser.add_argument('--hscc', action='store_true',
                            help='whether to apply HSCC on solid features')
        parser.add_argument('--hscc_beta', type=float, default=5,
                            help='weight for weak-correlation L1 penalty')
        parser.add_argument('--hscc_gamma', type=float, default=10,
                            help='weight for strong-correlation squared penalty')
        parser.add_argument('--hscc_tau', type=float, default=0.75,
                            help='percentile threshold of the FedHSCC loss')
        return parser.parse_args(extra_args)


    def _infer_dims(self, net):
        if not hasattr(net, 'classifier'):
            raise NotImplementedError('model must expose classifier for FedLS')
        return net.classifier.in_features, net.classifier.out_features


    def _remove_classifier(self, net):
        net.classifier = Identity()


    def _build_local_eval_loaders(self):
        if self.appr_args.local_eval_fraction <= 0:
            self.party2eval_loaders = self.party2loaders
            return

        for party_id, old_loader in list(self.party2loaders.items()):
            dataset = old_loader.dataset
            n_total = len(dataset)
            n_eval = int(n_total * self.appr_args.local_eval_fraction)
            n_eval = max(n_eval, self.appr_args.local_eval_min_size)

            if n_eval <= 0 or n_eval >= n_total:
                self.party2eval_loaders[party_id] = old_loader
                continue

            n_train = n_total - n_eval
            generator = torch.Generator().manual_seed(self.args.init_seed + party_id)
            train_subset, eval_subset = random_split(dataset, [n_train, n_eval], generator=generator)

            self.party2loaders[party_id] = DataLoader(
                dataset=train_subset,
                batch_size=old_loader.batch_size,
                shuffle=True,
                drop_last=False,
                num_workers=old_loader.num_workers
            )
            self.party2eval_loaders[party_id] = DataLoader(
                dataset=eval_subset,
                batch_size=old_loader.batch_size,
                shuffle=False,
                drop_last=False,
                num_workers=old_loader.num_workers
            )

        self.logger.info('FedLS local eval split enabled with fraction: %f' %
                         self.appr_args.local_eval_fraction)


    def run_fed(self):
        round_times = []

        for comm_round in range(self.args.n_comm_round):
            if getattr(self.args, 'measure_time', False):
                round_start = time.perf_counter()

            self.logger.info("in comm round:" + str(comm_round))

            nets_this_round = self.local_training(comm_round)
            self.global_aggregation(nets_this_round)

            eval_model = self._eval_model_with_liquid_ensemble()
            eval_model.cuda()
            train_acc, train_loss = compute_accuracy(eval_model, self.global_train_dl)
            test_acc, test_loss = compute_accuracy(eval_model, self.test_dl)
            eval_model.to('cpu')

            self.logger.info('>> Global Solid + Liquid Ensemble Train accuracy: %f' % train_acc)
            self.logger.info('>> Global Solid + Liquid Ensemble Test accuracy: %f' % test_acc)
            self.logger.info('>> Global Solid + Liquid Ensemble Train loss: %f' % train_loss)

            personalized_stats = self._evaluate_personalized()
            self.logger.info('>> Personalized Mean accuracy: %f' % personalized_stats['mean'])
            self.logger.info('>> Personalized Worst accuracy: %f' % personalized_stats['worst'])
            self.logger.info('>> Personalized Std accuracy: %f' % personalized_stats['std'])

            if (comm_round + 1) % self.args.print_interval == 0:
                print('round: ', str(comm_round))
                print('>> Global Solid + Liquid Ensemble Train accuracy: %f' % train_acc)
                print('>> Global Solid + Liquid Ensemble Test accuracy: %f' % test_acc)
                print('>> Global Solid + Liquid Ensemble Train loss: %f' % train_loss)
                print('>> Personalized Mean accuracy: %f' % personalized_stats['mean'])
                print('>> Personalized Worst accuracy: %f' % personalized_stats['worst'])
                print('>> Personalized Std accuracy: %f' % personalized_stats['std'])

            if (comm_round + 1) % self.args.save_interval == 0:
                torch.save(self.global_net.state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'global_solid_' + self.args.log_file_name + '.pth'))
                torch.save(self.party2liquid[0].state_dict(),
                           os.path.join(self.args.ckptdir, self.args.approach,
                                        'local_liquid0_' + self.args.log_file_name + '.pth'))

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


    def _eval_model_with_liquid_head(self, party_id=0):
        solid_copy = copy.deepcopy(self.global_net)
        liquid_copy = copy.deepcopy(self.party2liquid[party_id])
        return SolidLiquidModel(solid_copy, liquid_copy)


    def _eval_model_with_liquid_ensemble(self):
        solid_copy = copy.deepcopy(self.global_net)
        liquid_copies = [copy.deepcopy(self.party2liquid[party_id])
                         for party_id in sorted(self.party2liquid.keys())]
        return SolidLiquidEnsembleModel(solid_copy, liquid_copies)


    def _evaluate_personalized(self):
        accuracies = []
        losses = []

        for party_id in sorted(self.party2liquid.keys()):
            solid_copy = copy.deepcopy(self.global_net)
            liquid_copy = copy.deepcopy(self.party2liquid[party_id])
            model = SolidLiquidModel(solid_copy, liquid_copy)
            model.cuda()

            eval_loader = self.party2eval_loaders.get(party_id, self.party2loaders[party_id])
            acc, loss = compute_accuracy(model, eval_loader)
            model.to('cpu')

            accuracies.append(acc)
            losses.append(loss)

        acc_tensor = torch.tensor(accuracies)
        return {
            'mean': acc_tensor.mean().item(),
            'worst': acc_tensor.min().item(),
            'std': acc_tensor.std(unbiased=False).item(),
            'per_client': accuracies,
            'losses': losses
        }


    def global_aggregation(self, nets_this_round):
        total_data_points = sum([len(self.party2loaders[r].dataset) for r in nets_this_round])
        fed_avg_freqs = [len(self.party2loaders[r].dataset) / total_data_points for r in nets_this_round]

        global_w = self.global_net.state_dict()
        for net_id, net in enumerate(nets_this_round.values()):
            net_para = net.state_dict()
            if net_id == 0:
                for key in net_para:
                    global_w[key] = net_para[key] * fed_avg_freqs[net_id]
            else:
                for key in net_para:
                    global_w[key] += net_para[key] * fed_avg_freqs[net_id]
        self.global_net.load_state_dict(global_w)


    def local_training(self, comm_round):
        party_list_this_round = self.party_list_rounds[comm_round]
        nets_this_round = {k: self.party2nets[k] for k in party_list_this_round}

        # Broadcast solid parameters only. Local liquid heads are kept intact.
        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            net.load_state_dict(global_w)

        for party_id in nets_this_round:
            self._local_training(party_id)

        return nets_this_round


    def _local_training(self, party_id):
        solid_net = self.party2nets[party_id]
        liquid_head = self.party2liquid[party_id]
        model = SolidLiquidModel(solid_net, liquid_head)

        model.train()
        model.cuda()

        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.party2eval_loaders.get(party_id, self.test_dl)

        self.logger.info('Training network %s' % str(party_id))
        self.logger.info('n_training: %d' % len(train_dataloader))
        self.logger.info('n_test: %d' % len(test_dataloader))

        train_acc, _ = compute_accuracy(model, train_dataloader)
        test_acc, _ = compute_accuracy(model, test_dataloader)

        self.logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
        self.logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

        params = [
            {'params': solid_net.parameters(), 'lr': self.args.lr},
            {'params': liquid_head.parameters(), 'lr': self.args.lr * self.appr_args.liquid_lr_scale}
        ]
        if self.args.optimizer == 'adam':
            optimizer = optim.Adam(params, weight_decay=self.args.weight_decay)
        else:
            optimizer = optim.SGD(params, momentum=self.args.rho, weight_decay=self.args.weight_decay)

        criterion = nn.CrossEntropyLoss()
        fedhscc = FedHSCCLoss(
            beta=self.appr_args.hscc_beta,
            gamma=self.appr_args.hscc_gamma,
            tau=self.appr_args.hscc_tau
        )

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            epoch_ce_collector = []
            epoch_hscc_collector = []
            for batch_idx, (x, target) in enumerate(train_dataloader):
                x, target = x.cuda(), target.cuda()
                target = target.long()

                optimizer.zero_grad()
                out, features = model(x, return_features=True)
                ce_loss = criterion(out, target)

                if self.appr_args.hscc:
                    hscc_loss = fedhscc(features)
                    loss = ce_loss + hscc_loss
                else:
                    hscc_loss = torch.tensor(0.0, device=x.device)
                    loss = ce_loss

                loss.backward()
                optimizer.step()

                epoch_loss_collector.append(loss.item())
                epoch_ce_collector.append(ce_loss.item())
                epoch_hscc_collector.append(hscc_loss.item())

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            epoch_ce = sum(epoch_ce_collector) / len(epoch_ce_collector)
            epoch_hscc = sum(epoch_hscc_collector) / len(epoch_hscc_collector)
            self.logger.info('Epoch: %d Loss: %f CE: %f HSCC: %f' %
                             (epoch, epoch_loss, epoch_ce, epoch_hscc))

        train_acc, _ = compute_accuracy(model, train_dataloader)
        test_acc, _ = compute_accuracy(model, test_dataloader)
        self.logger.info('>> Training accuracy: %f' % train_acc)
        self.logger.info('>> Test accuracy: %f' % test_acc)

        model.to('cpu')
