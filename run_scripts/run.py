"""Portable launcher. Use --dry-run to inspect the command without training."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
METHODS = ('fedavg', 'feddecorr', 'fedhscc', 'fedprox', 'fedprox-decorr',
           'fedprox-hscc', 'fednova', 'fednova-decorr', 'fednova-hscc',
           'moon', 'moon-decorr', 'moon-hscc', 'fedrs',
           'rc-uniform', 'rc')

def build_command(args):
    dataset = args.dataset
    method = args.method
    rounds = args.rounds if args.rounds is not None else (50 if dataset == 'tinyimagenet' else 100)
    wd = 1e-5 if dataset == 'cifar10' else 1e-4
    name = f'{dataset}_{method}_{args.model}_{args.partition}_a{args.alpha}_s{args.seed}'
    output = Path(args.output).resolve() / name
    data = Path(args.data).resolve()
    if method in ('rc', 'rc-uniform'):
        approach = 'fed_rc_dhscc'
    elif method == 'fedavgm':
        approach = 'fedoptim'
    elif method in ('fedavg', 'feddecorr', 'fedhscc'):
        approach = 'fedavg'
    else:
        approach = method.split('-')[0]
    cmd = [sys.executable, str(ROOT / 'main.py'), '--dataset', dataset,
           '--model', args.model, '--approach', approach,
           '--partition', args.partition, '--alpha', str(args.alpha),
           '--init_seed', str(args.seed), '--n_parties', '10', '--sample_fraction', '1.0',
           '--n_comm_round', str(rounds), '--epochs', '10', '--batch-size', '64',
           '--lr', '0.01', '--rho', '0.9', '--weight_decay', str(wd), '--auto_aug',
           '--datadir', str(data), '--logdir', str(output / 'logs'),
           '--ckptdir', str(output / 'checkpoints'), '--log_file_name', name,
           '--eval_interval', '1', '--save_interval', str(rounds), '--print_interval', '1']
    if method == 'fedhscc' or method.endswith('-hscc'):
        cmd += ['--hscc', '--hscc_beta', '5', '--hscc_gamma', '10']
    if method == 'feddecorr' or method.endswith('-decorr'):
        cmd += ['--feddecorr', '--feddecorr_coef', '0.1']
    if approach == 'fedprox':
        cmd += ['--mu', '0.001']
    if approach == 'moon':
        cmd += ['--mu', '1.0']
    if method == 'fedavgm':
        cmd += ['--server_optimizer', 'gd', '--server_momentum', '0.9']
    if method in ('rc', 'rc-uniform'):
        cmd += ['--dhscc_gate_mode', 'rc' if method == 'rc' else 'uniform',
                '--dhscc_beta', '5', '--dhscc_gamma', '10', '--dhscc_tau', '0.75',
                '--dhscc_weight', '1', '--dhscc_rel_class', '1', '--dhscc_rel_sample', '16',
                '--dhscc_rc_strength', '1', '--dhscc_gate_momentum', '0.9',
                '--dhscc_gate_min', '0.2', '--dhscc_gate_max', '2',
                '--dhscc_post_clip_normalize', '1', '--dhscc_pair_weight_mode', 'outer',
                '--dhscc_gate_update_order', 'calibrate_then_ema',
                '--dhscc_gate_label_mode', 'true', '--dhscc_penalty_partition_mode', 'quantile',
                '--dhscc_diag_path', str(output / 'logs' / 'diagnostics.jsonl'),
                '--skip_local_eval']
    return cmd

def get_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=('cifar10', 'cifar100', 'tinyimagenet'), default='cifar10')
    p.add_argument('--method', choices=METHODS, default='fedhscc')
    p.add_argument('--model', choices=('mobilenetv2', 'resnet32', 'resnet20', 'resnet18'), default='mobilenetv2')
    p.add_argument('--partition', choices=('noniid', 'homo'), default='noniid')
    p.add_argument('--alpha', type=float, default=0.05)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--rounds', type=int, default=None)
    p.add_argument('--data', default=str(ROOT / 'data'))
    p.add_argument('--output', default=str(ROOT / 'runs'))
    p.add_argument('--dry-run', action='store_true')
    return p

def main():
    p = get_parser()
    args = p.parse_args()
    if args.alpha <= 0 or (args.rounds is not None and args.rounds < 1):
        p.error('alpha and rounds must be positive')
    cmd = build_command(args)
    print(subprocess.list2cmdline(cmd) if os.name == 'nt' else shlex.join(cmd), flush=True)
    if not args.dry_run:
        subprocess.run(cmd, cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
