# *************************************************************************
# This file may have been modified by Bytedance Inc. (“Bytedance Inc.'s Mo-
# difications”). All Bytedance Inc.'s Modifications are Copyright (2023) B-
# ytedance Inc..  
# *************************************************************************

# Code ported from https://github.com/QinbinLi/MOON/blob/main/utils.py


import random
import os
import numpy as np
import torch
import torchvision.transforms as transforms
import torch.utils.data as data
import torch.nn.functional as F
import torch.nn as nn
from PIL import Image, ImageOps

from datasets import CIFAR10_truncated, CIFAR100_truncated, ImageFolder_custom
from data_aug_utils import AutoAugment

__all__ = ['partition_data', 'get_dataloader']


class PythonRandomCrop:
    def __init__(self, size, padding=0):
        if isinstance(size, (int, np.integer)):
            size = int(size)
            self.size = (size, size)
        else:
            self.size = tuple(int(value) for value in size)
        self.padding = int(padding)

    def __call__(self, img):
        width, height = (int(value) for value in img.size)
        crop_height, crop_width = (int(value) for value in self.size)
        padded_width = width + 2 * self.padding
        padded_height = height + 2 * self.padding
        if padded_width == crop_width and padded_height == crop_height:
            return img

        if padded_width < crop_width or padded_height < crop_height:
            raise ValueError('requested crop size is bigger than input image')

        max_left = int(padded_width - crop_width)
        max_top = int(padded_height - crop_height)
        # Use the one-argument form after explicit integer normalization.
        # Python 3.9's randrange rejects NumPy/Pillow scalar values even when
        # they represent exact integers.
        left = random.randrange(max_left + 1)
        top = random.randrange(max_top + 1)
        # Pillow crop fills out-of-bounds coordinates with zero.  Translating
        # the padded crop box by -padding is therefore exactly equivalent to
        # ImageOps.expand(..., fill=0) followed by the same random crop, while
        # eliminating the intermediate native image allocation.
        left -= self.padding
        top -= self.padding
        return img.crop((left, top, left + crop_width, top + crop_height))


class PythonRandomHorizontalFlip:
    def __init__(self, p=0.5):
        self.p = p

    def __call__(self, img):
        if random.random() < self.p:
            return ImageOps.mirror(img)
        return img


class PythonToPILImage:
    def __call__(self, img):
        if isinstance(img, Image.Image):
            return img
        return Image.fromarray(np.asarray(img))


class PythonToTensor:
    def __call__(self, img):
        if isinstance(img, torch.Tensor):
            tensor = img
            if tensor.ndim == 3 and tensor.shape[0] not in (1, 3):
                tensor = tensor.permute(2, 0, 1).contiguous()
            if tensor.dtype == torch.uint8:
                tensor = tensor.float().div(255.0)
            return tensor

        if not isinstance(img, Image.Image):
            img = Image.fromarray(np.asarray(img))
        if img.mode not in ('L', 'RGB'):
            img = img.convert('RGB')

        # Use an owned NumPy allocation instead of a zero-copy Python buffer.
        # The extra 32x32 copy is tiny and removes buffer-lifetime/native
        # storage ambiguity while DataLoader collates long-running batches.
        # Do not enter Pillow's read-only ``__array_interface__`` here.  After
        # long AutoAugment runs NumPy can reject that path with a stale
        # WRITEBACKIFCOPY flag even when ``copy=True`` was requested.  Copying
        # the canonical packed image bytes first gives NumPy unambiguously
        # owned storage while preserving the exact L/RGB channel order.
        bands = len(img.getbands())
        array = np.frombuffer(img.tobytes(), dtype=np.uint8).copy()
        array = array.reshape(img.height, img.width, bands)
        tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
        return tensor.float().div(255.0)


class PythonNormalize:
    def __init__(self, mean, std):
        self.mean = torch.tensor(mean, dtype=torch.float32).view(-1, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(-1, 1, 1)

    def __call__(self, tensor):
        mean = self.mean.to(device=tensor.device, dtype=tensor.dtype)
        std = self.std.to(device=tensor.device, dtype=tensor.dtype)
        return (tensor - mean) / std


def load_cifar10_data(datadir):
    transform = transforms.Compose([PythonToTensor()])

    cifar10_train_ds = CIFAR10_truncated(datadir, train=True, download=True, transform=transform)
    cifar10_test_ds = CIFAR10_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar10_train_ds.data, cifar10_train_ds.target
    X_test, y_test = cifar10_test_ds.data, cifar10_test_ds.target

    return (X_train, y_train, X_test, y_test)


def load_cifar100_data(datadir):
    transform = transforms.Compose([PythonToTensor()])

    cifar100_train_ds = CIFAR100_truncated(datadir, train=True, download=True, transform=transform)
    cifar100_test_ds = CIFAR100_truncated(datadir, train=False, download=True, transform=transform)

    X_train, y_train = cifar100_train_ds.data, cifar100_train_ds.target
    X_test, y_test = cifar100_test_ds.data, cifar100_test_ds.target

    return (X_train, y_train, X_test, y_test)


def load_tinyimagenet_data(datadir):
    # Raw file paths and targets are collected here; transforms are built later.
    xray_train_ds = ImageFolder_custom(datadir+'/train/', transform=None)
    xray_test_ds = ImageFolder_custom(datadir+'/val/', transform=None)

    X_train, y_train = np.array([s[0] for s in xray_train_ds.samples]), np.array([int(s[1]) for s in xray_train_ds.samples])
    X_test, y_test = np.array([s[0] for s in xray_test_ds.samples]), np.array([int(s[1]) for s in xray_test_ds.samples])

    return (X_train, y_train, X_test, y_test)


def partition_data(dataset, datadir, partition, n_parties, alpha=0.4):
    if dataset == 'cifar10':
        X_train, y_train, X_test, y_test = load_cifar10_data(datadir)
    elif dataset == 'cifar100':
        X_train, y_train, X_test, y_test = load_cifar100_data(datadir)
    elif dataset == 'tinyimagenet':
        X_train, y_train, X_test, y_test = load_tinyimagenet_data(datadir)
    else:
        raise NotImplementedError("dataset not imeplemented")

    n_train = y_train.shape[0]

    if partition == "homo" or partition == "iid":
        idxs = np.random.permutation(n_train)
        batch_idxs = np.array_split(idxs, n_parties)
        party2dataidx = {i: batch_idxs[i] for i in range(n_parties)}

    elif partition == "noniid-labeldir" or partition == "noniid":
        min_size = 0
        min_require_size = 10
        K = 10
        if dataset == 'cifar100':
            K = 100
        elif dataset == 'tinyimagenet':
            K = 200

        N = y_train.shape[0]
        party2dataidx = {}

        while min_size < min_require_size:
            idx_batch = [[] for _ in range(n_parties)]
            for k in range(K):
                idx_k = np.where(y_train == k)[0]
                np.random.shuffle(idx_k)
                proportions = np.random.dirichlet(np.repeat(alpha, n_parties))
                proportions = np.array([p * (len(idx_j) < N / n_parties) for p, idx_j in zip(proportions, idx_batch)])
                proportions = proportions / proportions.sum()
                proportions = (np.cumsum(proportions) * len(idx_k)).astype(int)[:-1]
                idx_batch = [idx_j + idx.tolist() for idx_j, idx in zip(idx_batch, np.split(idx_k, proportions))]
                min_size = min([len(idx_j) for idx_j in idx_batch])

        for j in range(n_parties):
            np.random.shuffle(idx_batch[j])
            party2dataidx[j] = idx_batch[j]

    return party2dataidx


def get_dataloader(args, dataset, datadir, train_bs, test_bs, dataidxs=None):
    if dataset == 'cifar10':
        dl_obj = CIFAR10_truncated

        normalize = PythonNormalize(mean=[x / 255.0 for x in [125.3, 123.0, 113.9]],
                                             std=[x / 255.0 for x in [63.0, 62.1, 66.7]])
        transform_train = [
            PythonToPILImage(),
            PythonRandomCrop(32, padding=4),
            PythonRandomHorizontalFlip(),
        ]

        if args.auto_aug:
            transform_train.append(AutoAugment())

        transform_train.extend([
            PythonToTensor(),
            normalize,
        ])
        transform_train = transforms.Compose(transform_train)

        transform_test = transforms.Compose([
            PythonToTensor(),
            normalize,
        ])

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True)
        test_ds = dl_obj(datadir, train=False, transform=transform_test, download=True)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=False, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    elif dataset == 'cifar100':
        dl_obj = CIFAR100_truncated
        # Isolate native CPU augmentation libraries from the CUDA training
        # process when requested.  A single worker preserves strict serial
        # sample production while preventing Pillow/SciPy allocator damage
        # from corrupting the long-lived trainer.
        augmentation_workers = int(os.environ.get('DHSCC_AUG_WORKERS', '0')) if args.auto_aug else 0
        if augmentation_workers not in (0, 1):
            raise ValueError('DHSCC_AUG_WORKERS must be 0 or 1')

        normalize = PythonNormalize(mean=[0.5070751592371323, 0.48654887331495095, 0.4409178433670343],
                                        std=[0.2673342858792401, 0.2564384629170883, 0.27615047132568404])
        transform_train = [
            PythonToPILImage(),
            PythonRandomCrop(32, padding=4),
            PythonRandomHorizontalFlip(),
        ]

        if args.auto_aug:
            transform_train.append(AutoAugment())

        transform_train.extend([
            PythonToTensor(),
            normalize,
        ])
        transform_train = transforms.Compose(transform_train)

        transform_test = transforms.Compose([
            PythonToTensor(),
            normalize
        ])

        train_ds = dl_obj(datadir, dataidxs=dataidxs, train=True, transform=transform_train, download=True)
        test_ds = dl_obj(datadir, train=False, transform=transform_test, download=True)

        train_dl = data.DataLoader(
            dataset=train_ds,
            batch_size=train_bs,
            drop_last=False,
            shuffle=True,
            num_workers=augmentation_workers,
        )
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    elif dataset == 'tinyimagenet':
        dl_obj = ImageFolder_custom

        transform_train = []
        if args.auto_aug:
            transform_train.append(AutoAugment())

        transform_train.extend([
            PythonToTensor(),
            PythonNormalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])
        transform_train = transforms.Compose(transform_train)

        transform_test = transforms.Compose([
            PythonToTensor(),
            PythonNormalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        ])

        train_ds = dl_obj(datadir+'/train/', dataidxs=dataidxs, transform=transform_train)
        test_ds = dl_obj(datadir+'/val/', transform=transform_test)

        train_dl = data.DataLoader(dataset=train_ds, batch_size=train_bs, drop_last=False, shuffle=True)
        test_dl = data.DataLoader(dataset=test_ds, batch_size=test_bs, shuffle=False)

    else:
        raise NotImplementedError("dataset not implemented")

    return train_dl, test_dl
