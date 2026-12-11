"""CPU numerical and interface checks; no datasets or training runs required."""
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace
import logging
import copy

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loss import FedHSCCLoss, FedDecorrLoss
from approach.fed_dhscc import DiscriminativeHSCCLoss
from approach.fed_rc_dhscc import ReliabilityCalibratedDHSCCLoss, batch_gate_reliability
from run_scripts.run import get_parser, build_command, METHODS

def test_original_scale_and_gradient():
    torch.manual_seed(7)
    x = torch.randn(16, 6, dtype=torch.float64, requires_grad=True)
    z = (x-x.mean(0)) / torch.sqrt(x.var(0)+1e-8)
    a = (z.T@z)/(x.shape[0]-1)
    a = a[~torch.eye(6, dtype=torch.bool)]
    mask = a.detach().abs() > torch.quantile(a.detach().abs(), 0.75)
    expected = (10*a[mask].square().sum()+5*a[~mask].abs().sum())/30
    actual = FedHSCCLoss()(x)
    torch.testing.assert_close(actual, expected)
    actual.backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

def test_uniform_rc_is_half_original():
    torch.manual_seed(11)
    x = torch.randn(24, 8, requires_grad=True)
    original = FedHSCCLoss()(x)
    rc = ReliabilityCalibratedDHSCCLoss()(x, torch.ones(8))
    raw_uniform = DiscriminativeHSCCLoss()(x, torch.ones(8))
    torch.testing.assert_close(2*rc, original)
    torch.testing.assert_close(rc, raw_uniform)
    rc.backward()
    assert torch.isfinite(x.grad).all()

def test_gate_reliability_and_weighted_loss():
    assert batch_gate_reliability(torch.zeros(16, dtype=torch.long))[0] == 0
    x = torch.randn(16, 6, requires_grad=True)
    labels = torch.arange(16) % 4
    loss_fn = ReliabilityCalibratedDHSCCLoss()
    gate, stats = loss_fn.compute_gate(x, labels)
    assert torch.isfinite(gate).all() and not gate.requires_grad
    assert (gate > 0).all()
    loss = loss_fn(x, gate)
    loss.backward()
    assert torch.isfinite(loss) and torch.isfinite(x.grad).all()

@pytest.mark.parametrize('method', METHODS)
def test_launcher_matches_method_parser(method):
    args = get_parser().parse_args(['--method', method, '--dry-run'])
    cmd = build_command(args)
    # Only arguments specific to approaches are passed to extra_parser.
    generic = {'--dataset','--model','--approach','--partition','--alpha','--init_seed',
               '--n_parties','--sample_fraction','--n_comm_round','--epochs','--batch-size',
               '--lr','--rho','--weight_decay','--datadir','--logdir','--ckptdir',
               '--log_file_name','--eval_interval','--save_interval','--print_interval'}
    extra = []
    i = 2
    while i < len(cmd):
        if cmd[i] in generic:
            i += 2
        elif cmd[i] == '--auto_aug':
            i += 1
        else:
            extra.append(cmd[i]); i += 1
    approach = cmd[cmd.index('--approach')+1]
    classes = {'fedavg':'FedAvg','fedprox':'FedProx','fednova':'FedNova','moon':'MOON',
               'fedoptim':'FedOptim','fedrs':'FedRS','fed_rc_dhscc':'FedRCDHSCC'}
    cls = getattr(importlib.import_module('approach.'+approach), classes[approach])
    parsed = cls.extra_parser(extra)
    if 'hscc' in method:
        assert parsed.hscc_beta == 5 and parsed.hscc_gamma == 10

def test_model_shapes():
    from networks import mobilenetv2, resnet32
    torch.set_num_threads(2)
    for constructor, size, classes in [(mobilenetv2,32,10),(mobilenetv2,64,200),(resnet32,32,10)]:
        model = constructor(classes).eval()
        with torch.no_grad():
            logits, features = model(torch.randn(2,3,size,size), return_features=True)
        assert logits.shape == (2,classes)
        assert features.ndim == 2 and features.shape[0] == 2

class TinyClassifier(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Linear(4, 6)
        self.classifier = torch.nn.Linear(6, 2)

    def forward(self, x, return_features=False):
        f = torch.tanh(self.features(x))
        y = self.classifier(f)
        return (y, f) if return_features else y

@pytest.mark.parametrize('approach', ['fedavg', 'fedprox', 'fedoptim'])
def test_synthetic_round_and_resume(tmp_path, approach):
    from torch.utils.data import DataLoader, TensorDataset
    cls = getattr(importlib.import_module('approach.' + approach),
                  {'fedavg':'FedAvg','fedprox':'FedProx','fedoptim':'FedOptim'}[approach])
    parsed = cls.extra_parser(['--hscc', '--train_device', 'cpu', '--skip_local_eval',
                              '--checkpoint_interval', '1'])
    args = SimpleNamespace(ckptdir=str(tmp_path), logdir=str(tmp_path),
                           log_file_name='smoke', approach=approach, dataset='synthetic',
                           model='tiny', partition='homo', alpha=0.05, epochs=1,
                           n_parties=2, sample_fraction=1.0, init_seed=0, n_comm_round=1,
                           lr=0.01, rho=0.9, weight_decay=1e-5, save_interval=1,
                           print_interval=1, eval_interval=1, measure_time=False)
    (tmp_path / approach).mkdir()
    loader = DataLoader(TensorDataset(torch.randn(8,4), torch.arange(8)%2), batch_size=4)
    model = TinyClassifier()
    previous = copy.deepcopy(model.state_dict())
    alg = cls(args, parsed, logging.getLogger('smoke'), [[0,1]],
              {0:copy.deepcopy(model), 1:copy.deepcopy(model)}, model,
              {0:loader, 1:loader}, loader, loader)
    alg.run_fed()
    assert any(not torch.equal(v, previous[k]) for k,v in model.state_dict().items())
    assert all(torch.isfinite(v).all() for v in model.state_dict().values())
    parsed.auto_resume = True
    resumed = cls(args, parsed, logging.getLogger('smoke'), [[0,1]],
                  {0:TinyClassifier(),1:TinyClassifier()}, TinyClassifier(),
                  {0:loader,1:loader}, loader, loader)
    assert resumed.start_comm_round == 1
    for key,value in model.state_dict().items():
        torch.testing.assert_close(value, resumed.global_net.state_dict()[key])
    if approach == 'fedoptim':
        assert alg._server_velocity and any(v.abs().sum() > 0 for v in alg._server_velocity.values())
        for key,value in alg._server_velocity.items():
            torch.testing.assert_close(value,resumed._server_velocity[key])

def test_fedavgm_uses_server_momentum_across_rounds():
    from approach.fedoptim import FedOptim
    alg = object.__new__(FedOptim)
    alg.appr_args = SimpleNamespace(server_momentum=0.5)
    alg._server_velocity = None
    alg.global_net = torch.nn.Linear(1,1,bias=False)
    alg.global_net.weight.data.zero_()
    alg.fedbn = False
    alg.keep_models_on_train_device = False
    alg.train_device = torch.device('cpu')
    alg.party2loaders = {0:SimpleNamespace(dataset=[0]),1:SimpleNamespace(dataset=[0])}
    clients = {0:torch.nn.Linear(1,1,bias=False),1:torch.nn.Linear(1,1,bias=False)}
    clients[0].weight.data.fill_(2)
    clients[1].weight.data.fill_(4)
    alg.global_aggregation(clients)
    torch.testing.assert_close(alg.global_net.weight,torch.tensor([[1.5]]))
    alg.global_aggregation(clients)
    # v2 = 0.5*1.5 + 0.5*(3-1.5) = 1.5; theta2 = 3.
    torch.testing.assert_close(alg.global_net.weight,torch.tensor([[3.0]]))
    clients[0].weight.data.fill_(3)
    clients[1].weight.data.fill_(3)
    alg.global_aggregation(clients)
    # Even with zero new client delta, previous velocity contributes 0.75.
    torch.testing.assert_close(alg.global_net.weight,torch.tensor([[3.75]]))

def test_tinyimagenet_loader_uses_full_validation(tmp_path):
    from PIL import Image
    from dataset_utils import get_dataloader
    for split in ['train','val']:
        for label in ['n0001','n0002']:
            folder = tmp_path / split / label
            folder.mkdir(parents=True)
            for i in range(3):
                Image.new('RGB', (64,64), (i*20,40,70)).save(folder/f'{i}.png')
    args = SimpleNamespace(auto_aug=False)
    train, val = get_dataloader(args,'tinyimagenet',str(tmp_path),2,2,dataidxs=[0,1])
    assert len(train.dataset) == 2 and len(val.dataset) == 6
    inputs, _ = next(iter(val))
    assert inputs.shape == (2,3,64,64)
