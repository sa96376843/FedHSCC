"""FedAvgM on the current resumable FedAvg runtime (isolated TinyImageNet run)."""
from argparse import ArgumentParser
import torch
from .fedavg import FedAvg


class FedOptim(FedAvg):
    def __init__(self, args, appr_args, logger, party_list_rounds,
                 party2nets, global_net, party2loaders, global_train_dl, test_dl):
        self._server_velocity = None
        super().__init__(args, appr_args, logger, party_list_rounds,
                         party2nets, global_net, party2loaders, global_train_dl, test_dl)

    @staticmethod
    def extra_parser(extra_args):
        parser = ArgumentParser(add_help=False)
        parser.add_argument('--server_optimizer', choices=['gd'], default='gd')
        parser.add_argument('--server_momentum', type=float, default=0.5)
        parser.add_argument('--server_learning_rate', type=float, default=1.0)
        server, remaining = parser.parse_known_args(extra_args)
        args = FedAvg.extra_parser(remaining)
        if not 0.0 <= server.server_momentum < 1.0:
            raise ValueError('server_momentum must be in [0, 1)')
        if server.server_learning_rate != 1.0:
            raise ValueError('FedAvgM uses server_learning_rate=1.0 here')
        args.server_optimizer = server.server_optimizer
        args.server_momentum = server.server_momentum
        args.server_learning_rate = server.server_learning_rate
        return args

    def _checkpoint_signature(self):
        signature = super()._checkpoint_signature()
        signature['server_optimizer'] = self.appr_args.server_optimizer
        signature['server_momentum'] = float(self.appr_args.server_momentum)
        signature['server_learning_rate'] = float(self.appr_args.server_learning_rate)
        return signature

    def _extra_resume_state(self):
        return {
            'server_velocity': None if self._server_velocity is None else {
                key: value.detach().cpu().clone()
                for key, value in self._server_velocity.items()
            }
        }

    def _restore_extra_resume_state(self, state):
        if not state or state.get('server_velocity') is None:
            if self.start_comm_round > 0:
                raise ValueError('FedAvgM resume requires server velocity')
            self._server_velocity = None
            return
        self._server_velocity = {
            key: value.detach().clone()
            for key, value in state['server_velocity'].items()
        }

    def global_aggregation(self, nets_this_round):
        old = {
            key: value.detach().clone()
            for key, value in self.global_net.state_dict().items()
        }
        super().global_aggregation(nets_this_round)
        averaged = self.global_net.state_dict()
        if self._server_velocity is None:
            self._server_velocity = {
                key: torch.zeros_like(value)
                for key, value in old.items()
                if torch.is_floating_point(value)
            }
        momentum = float(self.appr_args.server_momentum)
        updated = {}
        for key, value in averaged.items():
            if key in self._server_velocity:
                delta = value - old[key]
                velocity = momentum * self._server_velocity[key] + (1.0 - momentum) * delta
                self._server_velocity[key] = velocity.detach().clone()
                updated[key] = old[key] + velocity
            else:
                updated[key] = value
        self.global_net.load_state_dict(updated)
