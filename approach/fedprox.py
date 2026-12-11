"""FedProx with the shared, resumable FedAvg training runtime."""

from argparse import ArgumentParser

import torch

from .fedavg import FedAvg


class FedProx(FedAvg):
    """FedAvg aggregation with a proximal penalty around the round model."""

    @staticmethod
    def extra_parser(extra_args):
        # Parse the one FedProx-only option first, then let FedAvg own all
        # shared runtime/regularizer options.  This prevents FedProx from
        # silently falling behind fixes to checkpointing and device handling.
        parser = ArgumentParser(add_help=False)
        parser.add_argument(
            '--mu', type=float, default=0.001,
            help='regularization coefficient of FedProx',
        )
        prox_args, remaining = parser.parse_known_args(extra_args)
        args = FedAvg.extra_parser(remaining)
        args.mu = prox_args.mu
        return args

    @staticmethod
    def _proximal_penalty(net, anchors, mu):
        penalty = next(net.parameters()).new_zeros(())
        for parameter, anchor in zip(net.parameters(), anchors):
            penalty = penalty + 0.5 * mu * torch.sum(
                (parameter - anchor) ** 2
            )
        return penalty

    def _local_training(self, party_id):
        net = self.party2nets[party_id]
        if next(net.parameters()).device != self.train_device:
            net.to(self.train_device)

        # A clone is essential: keeping parameter references makes the
        # proximal distance identically zero as SGD updates the model.
        self._fedprox_anchors = {
            party_id: [
                parameter.detach().clone()
                for parameter in net.parameters()
            ]
        }
        try:
            return super()._local_training(party_id)
        finally:
            self._fedprox_anchors.pop(party_id, None)

    def _extra_local_loss(self, net, out, features, target, party_id):
        del out, features, target
        return self._proximal_penalty(
            net,
            self._fedprox_anchors[party_id],
            float(self.appr_args.mu),
        )
