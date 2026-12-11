# FedHSCC

Code for **Hierarchical Sparse Covariance Constraint (FedHSCC)** in heterogeneous
federated image classification, with the reliability-calibrated **RC-FedHSCC** extension.
The implementation builds on [FedDecorr](https://github.com/bytedance/FedDecorr).

This repository contains source code, run configurations, dependencies and small
numerical tests. Datasets, experiment results, training logs, checkpoints,
manuscripts and private development files are intentionally excluded.

## Installation

Use Python 3.9 or newer and install a mutually compatible PyTorch/torchvision pair
for your CUDA platform. Most training approaches require an NVIDIA GPU. Numerical
tests run on CPU. Avoid combining old PyTorch builds with NumPy 2.x.

```bash
python -m pip install -r requirements.txt
python -m pip install -r requirements-dev.txt
python -m pytest tests -q
```

Exact replication also requires the original software, device, data partition
and initialization. This cleaned release does not guarantee bitwise-identical
runs across different environments.

## Data

- **CIFAR-10 / CIFAR-100:** torchvision downloads the standard training/test sets
  into the directory supplied with `--data` when needed.
- **Tiny-ImageNet-200:** obtain the dataset separately. Supply a root containing
  `train/<class>/...` and `val/<class>/...`, with identical class-folder names in
  both splits. Group the official flat validation images using
  `val_annotations.txt` first. Retain all validation images. Images remain at
  native 64 x 64 resolution; this is not the full ImageNet-1K benchmark.

`datasets/` contains Python source; `data/` is the ignored dataset directory.

## Run

From the repository root, inspect a command before executing it:

```bash
python run_scripts/run.py --dataset cifar10 --method fedhscc --dry-run
python run_scripts/run.py --dataset cifar10 --method fedhscc --data ./data
python run_scripts/run.py --dataset cifar100 --method fedhscc --data ./data
python run_scripts/run.py --dataset tinyimagenet --method fedhscc --data ./data/tiny-imagenet-200
```

The portable launcher replaces machine-specific shell scripts. Defaults:

| Setting | CIFAR-10 | CIFAR-100 | Tiny-ImageNet-200 |
|---|---|---|---|
| Backbone | MobileNetV2 | MobileNetV2 | MobileNetV2 |
| Clients / participation | 10 / all | 10 / all | 10 / all |
| Communication rounds | 100 | 100 | 50 |
| Local epochs / batch size | 10 / 64 | 10 / 64 | 10 / 64 |
| SGD learning rate / momentum | 0.01 / 0.9 | 0.01 / 0.9 | 0.01 / 0.9 |
| Weight decay | 1e-5 | 1e-4 | 1e-4 |
| Partition | Dirichlet, alpha=0.05 | Dirichlet, alpha=0.05 | Dirichlet, alpha=0.05 |
| Seed | 0 | 0 | 0 |
| AutoAugment | enabled | enabled | enabled |

These are launch configurations, not measured results. Options include `--seed`,
`--alpha`, `--partition homo` (IID), `--model` and `--rounds`. IID ignores alpha.
Use separate `--output` directories for independent repeats: the same command
and output directory can overwrite its logs/checkpoints.

Launcher methods: `fedavg`, `feddecorr`, `fedhscc`, `fedprox`, `fednova`, `moon`,
`fedrs`, and the `-decorr` / `-hscc` variants of FedProx, FedNova and MOON.
FedProx uses mu=0.001; MOON uses mu=1; FedDecorr uses coefficient 0.1.
Advanced options remain available through `main.py` and approach parsers.

**FedAvgM source reconciliation:** the old local/GitHub `fedoptim.py` lacked its
server update. The current file is copied from the verified Tiny-ImageNet
experiment snapshot, SHA256
`38cfb1fe4583e92651a92e83a91733b86dfd79ee25d8d9fb2acaff1fe5ad07ab`.
Only CRLF line endings were normalized to LF for this repository (published-file
SHA256 `599fbe3287489e1bb32a3f5ad8d2b24e8c74b4f20299d6de58a4a5d006f22c39`).
The experiment launcher and four final checkpoints confirm use of this corrected
implementation and nonzero server-velocity state. It supports FedAvgM (`gd`)
only, not FedAdam/FedYogi. The Tiny-ImageNet setting uses server momentum 0.5:

```text
delta_t = weighted_client_average_t - theta_t
v_t = momentum * v_(t-1) + (1 - momentum) * delta_t
theta_(t+1) = theta_t + v_t
```

This is a normalized exponential-moving-average update. Do not silently replace
it with an unnormalized momentum recurrence at the same learning rate. Use
`main.py --approach fedoptim --server_optimizer gd --server_momentum 0.5
--server_learning_rate 1.0` with the other explicit dataset/training arguments.
The earlier CIFAR experiments have not yet been tied to an exact source snapshot;
the present fix alone neither invalidates nor verifies their historical results.

## Loss definitions and scales

`loss.FedHSCCLoss` uses the original FedHSCC scale:

```text
L_HSCC = [gamma * sum(strong a_ij^2) + beta * sum(weak |a_ij|)] / [C(C-1)]
```

`a_ij` is the batch feature correlation and `C` is feature width. The strong set
contains off-diagonal absolute correlations strictly above their 0.75 quantile.
Defaults are beta=5 and gamma=10. There is **no extra division by 2**. The
classification objective adds this regularizer to cross-entropy.

The former GitHub loss included `/2`. The main loss now follows the original-scale
source snapshot used for the confirmation code. Do not mix old/new configurations
without accounting for this change. `FedDecorrLoss` retains its inherited
normalization and is not silently replaced by all-quadratic FedHSCC.

## RC-FedHSCC

RC builds task-aligned channel gates, shrinks them toward one using batch label
reliability, applies client-side temporal smoothing, and forms pair weights from
the outer product of channel gates. Weights act elementwise on hierarchical
penalties, not as a matrix product with the correlation matrix. RC is a mechanism
extension; this release makes no claim of an accuracy advantage over FedHSCC.

The RC branch retains its **1/2 loss scale** for both uniform and RC gates.
`rc-uniform` is therefore a same-scale RC reference, not original-scale `fedhscc`.
Do not call `fed_dhscc` a uniform reference: its training class computes raw
discriminative gates.

```bash
# Sequential execution on the same device for a new controlled comparison.
python run_scripts/run.py --dataset cifar100 --method rc-uniform --data ./data
python run_scripts/run.py --dataset cifar100 --method rc --data ./data
```

These commands expose unambiguous current code paths, not a byte-for-byte
reconstruction of historical C1 launches. The RC module also provides raw/permuted
gates, shifted labels, reversed partitions, additive pair weights and temporal-order
controls through explicit `--dhscc_*` options.

## Layout

```text
main.py                 Training entry point
loss.py                 Original-scale HSCC and inherited FedDecorr losses
approach/               Federated methods, RC gates, optional diagnostics
networks/               MobileNetV2 and ResNet backbones
datasets/               Dataset wrappers
dataset_utils.py        Partitioning, preprocessing and data loaders
run_scripts/run.py      Portable configuration launcher
tests/                  Numerical and interface checks
```

Runtime outputs are excluded by `.gitignore`. No weights or result archives ship
with the source code.

## Attribution and license

Retain `LICENSE`, `NOTICE` and copyright headers when redistributing code.
This project extends FedDecorr by Yujun Shi and collaborators. Upstream
acknowledgments include [MOON](https://github.com/QinbinLi/MOON),
[NIID-Bench](https://github.com/Xtra-Computing/NIID-Bench) and
[SAM (PyTorch)](https://github.com/davda54/sam).
