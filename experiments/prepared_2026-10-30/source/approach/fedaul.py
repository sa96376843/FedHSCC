import math
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.optim as optim

from .fedavg import FedAvg


class FedAUL(FedAvg):
    """Federated Anchor Update Learning.

    The server keeps an EMA anchor of historical global updates. In each round,
    clients are lightly regularized toward the predicted anchor model

        current_global + anchor_scale * EMA(global_update).

    This targets client drift without changing FedAvg aggregation weights.
    """

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--aul_anchor_mu', type=float, default=0.001,
                            help='FedAUL local penalty strength toward the server anchor update target')
        parser.add_argument('--aul_anchor_momentum', type=float, default=0.9,
                            help='EMA momentum for the FedAUL global update anchor')
        parser.add_argument('--aul_anchor_scale', type=float, default=1.0,
                            help='scale of the EMA update direction added to the current global model')
        parser.add_argument('--aul_warmup_rounds', type=int, default=1,
                            help='number of initial rounds without FedAUL anchor regularization')
        parser.add_argument('--skip_local_eval', action='store_true',
                            help='skip per-client pre/post local accuracy evaluation')
        parser.add_argument('--safe_local_eval', action='store_true',
                            help='run per-client pre/post local accuracy evaluation on CPU')
        return parser.parse_args(extra_args)

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super().__init__(args, appr_args, logger, party_list_rounds,
                         party2nets, global_net,
                         party2loaders, global_train_dl, test_dl)
        self.current_round = 0
        self.anchor_update = None
        self.anchor_target = None
        self.anchor_target_cache = {}
        self.logger.info(
            'FedAUL config: anchor_mu: %.6f anchor_momentum: %.6f '
            'anchor_scale: %.6f warmup_rounds: %d' %
            (
                float(self.appr_args.aul_anchor_mu),
                float(self.appr_args.aul_anchor_momentum),
                float(self.appr_args.aul_anchor_scale),
                int(self.appr_args.aul_warmup_rounds)
            )
        )

    def _float_state_dict(self):
        return {
            key: value.detach().cpu().float().clone()
            for key, value in self.global_net.state_dict().items()
            if torch.is_floating_point(value)
        }

    @staticmethod
    def _state_norm(state_dict):
        if not state_dict:
            return 0.0
        total = 0.0
        for value in state_dict.values():
            total += value.pow(2).sum().item()
        return math.sqrt(total)

    def _build_anchor_target(self):
        self.anchor_target_cache = {}
        if self.anchor_update is None:
            self.anchor_target = None
            return

        scale = float(self.appr_args.aul_anchor_scale)
        global_state = self.global_net.state_dict()
        anchor_target = {}
        for key, update in self.anchor_update.items():
            if key in global_state and torch.is_floating_point(global_state[key]):
                anchor_target[key] = global_state[key].detach().cpu().float().clone() + scale * update
        self.anchor_target = anchor_target

    def _cached_anchor_target(self, name, param):
        cache_key = (name, str(param.device), str(param.dtype))
        if cache_key not in self.anchor_target_cache:
            self.anchor_target_cache[cache_key] = self.anchor_target[name].to(
                device=param.device,
                dtype=param.dtype
            )
        return self.anchor_target_cache[cache_key]

    def _extra_local_loss(self, net, out, features, target, party_id):
        if self.anchor_target is None:
            return None
        if self.current_round < int(self.appr_args.aul_warmup_rounds):
            return None

        anchor_mu = float(self.appr_args.aul_anchor_mu)
        if anchor_mu <= 0.0:
            return None

        anchor_loss = out.new_tensor(0.0)
        n_params = 0
        for name, param in net.named_parameters():
            if not param.requires_grad or name not in self.anchor_target:
                continue
            target_param = self._cached_anchor_target(name, param)
            anchor_loss = anchor_loss + torch.mean((param - target_param) ** 2)
            n_params += 1

        if n_params == 0:
            return None
        return anchor_mu * (anchor_loss / n_params)

    def local_training(self, comm_round):
        self.current_round = comm_round
        self._build_anchor_target()

        if self.anchor_target is None:
            self.logger.info(
                'FedAUL anchor: round: %d status: no_anchor_yet' % comm_round
            )
        elif comm_round < int(self.appr_args.aul_warmup_rounds):
            self.logger.info(
                'FedAUL anchor: round: %d status: warmup anchor_norm: %.6f' %
                (comm_round, self._state_norm(self.anchor_update))
            )
        else:
            self.logger.info(
                'FedAUL anchor: round: %d anchor_mu: %.6f anchor_momentum: %.6f '
                'anchor_scale: %.6f anchor_norm: %.6f' %
                (
                    comm_round,
                    float(self.appr_args.aul_anchor_mu),
                    float(self.appr_args.aul_anchor_momentum),
                    float(self.appr_args.aul_anchor_scale),
                    self._state_norm(self.anchor_update)
                )
            )

        party_list_this_round = self.party_list_rounds[comm_round]
        nets_this_round = {k: self.party2nets[k] for k in party_list_this_round}

        global_w = self.global_net.state_dict()
        for net in nets_this_round.values():
            net.load_state_dict(global_w)

        for party_id in nets_this_round:
            self._local_training(party_id)

        return nets_this_round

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

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            epoch_ce_loss_collector = []
            epoch_extra_loss_collector = []
            for batch_idx, (x, target) in enumerate(train_dataloader):
                x, target = x.cuda(), target.cuda()
                target = target.long()
                optimizer.zero_grad()

                out, features = net(x, return_features=True)
                loss_ce = criterion(out, target)
                loss = loss_ce

                extra_loss = self._extra_local_loss(net, out, features, target, party_id)
                if extra_loss is not None:
                    loss = loss + extra_loss
                    epoch_extra_loss_collector.append(extra_loss.item())

                loss.backward()
                optimizer.step()

                epoch_loss_collector.append(loss.item())
                epoch_ce_loss_collector.append(loss_ce.item())

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            epoch_ce_loss = sum(epoch_ce_loss_collector) / len(epoch_ce_loss_collector)
            self.logger.info('Epoch: %d Loss: %f CE: %f' % (epoch, epoch_loss, epoch_ce_loss))
            if len(epoch_extra_loss_collector) > 0:
                epoch_extra_loss = sum(epoch_extra_loss_collector) / len(epoch_extra_loss_collector)
                self.logger.info('Epoch: %d ExtraLocal: %f' % (epoch, epoch_extra_loss))

        if skip_local_eval:
            self.logger.info('>> Post-Training local evaluation skipped')
        else:
            train_acc, _ = self._compute_local_accuracy(net, train_dataloader, restore_cuda=True)
            test_acc, _ = self._compute_local_accuracy(net, test_dataloader, restore_cuda=False)
            self.logger.info('>> Training accuracy: %f' % train_acc)
            self.logger.info('>> Test accuracy: %f' % test_acc)
        net.to('cpu')

    def global_aggregation(self, nets_this_round):
        old_state = self._float_state_dict()

        total_data_points = sum([len(self.party2loaders[r].dataset) for r in nets_this_round])
        fed_avg_freqs = [len(self.party2loaders[r].dataset) / total_data_points for r in nets_this_round]
        next_w = self._weighted_model_average(nets_this_round, fed_avg_freqs)
        self.global_net.load_state_dict(next_w)

        new_state = self._float_state_dict()
        rho = float(self.appr_args.aul_anchor_momentum)
        rho = min(1.0, max(0.0, rho))

        if self.anchor_update is None:
            self.anchor_update = {}

        round_delta = {}
        for key, old_value in old_state.items():
            if key not in new_state:
                continue
            delta = new_state[key] - old_value
            round_delta[key] = delta
            if key not in self.anchor_update:
                self.anchor_update[key] = delta.clone()
            else:
                self.anchor_update[key].mul_(rho).add_(delta, alpha=1.0 - rho)

        self.logger.info(
            'FedAUL update: round: %d global_delta_norm: %.6f ema_anchor_norm: %.6f' %
            (
                self.current_round,
                self._state_norm(round_delta),
                self._state_norm(self.anchor_update)
            )
        )
