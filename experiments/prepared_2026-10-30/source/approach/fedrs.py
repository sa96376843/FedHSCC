# *************************************************************************
# Copyright 2023 ByteDance and/or its affiliates
#
# Copyright 2023 FedDecorr Authors
# *************************************************************************

import numpy as np
from argparse import ArgumentParser

import torch
import torch.nn as nn
import torch.optim as optim

from .fedavg import FedAvg

import sys
sys.path.insert(0, '../')
from utils import compute_accuracy


class FedRS(FedAvg):

    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net,
                 party2loaders, global_train_dl, test_dl):
        super(FedRS, self).__init__(args, appr_args, logger, party_list_rounds,
                                    party2nets, global_net,
                                    party2loaders, global_train_dl, test_dl)

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser()
        parser.add_argument('--restricted_strength', type=float, default=0.5,
                            help='scaling strength for logits of absent classes')
        return parser.parse_args(extra_args)

    def _dataset_targets(self, dataset):
        if hasattr(dataset, 'target'):
            return np.asarray(dataset.target)
        if hasattr(dataset, 'targets'):
            return np.asarray(dataset.targets)
        if hasattr(dataset, 'dataset') and hasattr(dataset, 'indices'):
            base_targets = self._dataset_targets(dataset.dataset)
            return base_targets[np.asarray(dataset.indices)]

        targets = []
        for _, target in dataset:
            targets.append(int(target))
        return np.asarray(targets)

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        net.train()
        net.cuda()

        train_dataloader = self.party2loaders[party_id]
        test_dataloader = self.test_dl

        n_class = net.classifier.out_features
        class2data = self.appr_args.restricted_strength * torch.ones(n_class)
        targets = self._dataset_targets(train_dataloader.dataset)
        uniq_val = np.unique(targets)
        for class_id in uniq_val.tolist():
            class2data[int(class_id)] = 1.0
        class2data = class2data.unsqueeze(dim=0).cuda()

        self.logger.info('Training network %s' % str(party_id))
        self.logger.info('n_training: %d' % len(train_dataloader))
        self.logger.info('n_test: %d' % len(test_dataloader))

        train_acc, _ = compute_accuracy(net, train_dataloader)
        test_acc, _ = compute_accuracy(net, test_dataloader)

        self.logger.info('>> Pre-Training Training accuracy: {}'.format(train_acc))
        self.logger.info('>> Pre-Training Test accuracy: {}'.format(test_acc))

        optimizer = optim.SGD(filter(lambda p: p.requires_grad, net.parameters()),
                              lr=self.args.lr, momentum=self.args.rho, weight_decay=self.args.weight_decay)
        criterion = nn.CrossEntropyLoss()

        for epoch in range(self.args.epochs):
            epoch_loss_collector = []
            for batch_idx, (x, target) in enumerate(train_dataloader):
                x, target = x.cuda(), target.cuda()
                target = target.long()
                optimizer.zero_grad()
                out = net(x)

                out = out * class2data

                loss = criterion(out, target)
                loss.backward()
                optimizer.step()

                epoch_loss_collector.append(loss.item())

            epoch_loss = sum(epoch_loss_collector) / len(epoch_loss_collector)
            self.logger.info('Epoch: %d Loss: %f' % (epoch, epoch_loss))

        train_acc, _ = compute_accuracy(net, train_dataloader)
        test_acc, _ = compute_accuracy(net, test_dataloader)
        self.logger.info('>> Training accuracy: %f' % train_acc)
        self.logger.info('>> Test accuracy: %f' % test_acc)
        net.to('cpu')
