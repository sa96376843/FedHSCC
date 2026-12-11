# *************************************************************************
# This file may have been modified by Bytedance Inc. (“Bytedance Inc.'s Mo-
# difications”). All Bytedance Inc.'s Modifications are Copyright (2023) B-
# ytedance Inc..  
# *************************************************************************

# Code ported from https://github.com/4uiiurz1/pytorch-auto-augment/blob/master/auto_augment.py


# data augmentations
import os
import random
import numpy as np
import scipy
from scipy import ndimage
from scipy.ndimage import affine_transform
from PIL import Image, ImageEnhance, ImageOps

__all__ = ['AutoAugment']

class AutoAugment(object):
    def __init__(self):
        self.policies = [
            ['Invert', 0.1, 7, 'Contrast', 0.2, 6],
            ['Rotate', 0.7, 2, 'TranslateX', 0.3, 9],
            ['Sharpness', 0.8, 1, 'Sharpness', 0.9, 3],
            ['ShearY', 0.5, 8, 'TranslateY', 0.7, 9],
            ['AutoContrast', 0.5, 8, 'Equalize', 0.9, 2],
            ['ShearY', 0.2, 7, 'Posterize', 0.3, 7],
            ['Color', 0.4, 3, 'Brightness', 0.6, 7],
            ['Sharpness', 0.3, 9, 'Brightness', 0.7, 9],
            ['Equalize', 0.6, 5, 'Equalize', 0.5, 1],
            ['Contrast', 0.6, 7, 'Sharpness', 0.6, 5],
            ['Color', 0.7, 7, 'TranslateX', 0.5, 8],
            ['Equalize', 0.3, 7, 'AutoContrast', 0.4, 8],
            ['TranslateY', 0.4, 3, 'Sharpness', 0.2, 6],
            ['Brightness', 0.9, 6, 'Color', 0.2, 8],
            ['Solarize', 0.5, 2, 'Invert', 0.0, 3],
            ['Equalize', 0.2, 0, 'AutoContrast', 0.6, 0],
            ['Equalize', 0.2, 8, 'Equalize', 0.6, 4],
            ['Color', 0.9, 9, 'Equalize', 0.6, 6],
            ['AutoContrast', 0.8, 4, 'Solarize', 0.2, 8],
            ['Brightness', 0.1, 3, 'Color', 0.7, 0],
            ['Solarize', 0.4, 5, 'AutoContrast', 0.9, 3],
            ['TranslateY', 0.9, 9, 'TranslateY', 0.7, 9],
            ['AutoContrast', 0.9, 2, 'Solarize', 0.8, 3],
            ['Equalize', 0.8, 8, 'Invert', 0.1, 3],
            ['TranslateY', 0.7, 9, 'AutoContrast', 0.9, 1],
        ]

    def __call__(self, img):
        img = apply_policy(img, self.policies[random.randrange(len(self.policies))])
        return img


operations = {
    'ShearX': lambda img, magnitude: shear_x(img, magnitude),
    'ShearY': lambda img, magnitude: shear_y(img, magnitude),
    'TranslateX': lambda img, magnitude: translate_x(img, magnitude),
    'TranslateY': lambda img, magnitude: translate_y(img, magnitude),
    'Rotate': lambda img, magnitude: rotate(img, magnitude),
    'AutoContrast': lambda img, magnitude: auto_contrast(img, magnitude),
    'Invert': lambda img, magnitude: invert(img, magnitude),
    'Equalize': lambda img, magnitude: equalize(img, magnitude),
    'Solarize': lambda img, magnitude: solarize(img, magnitude),
    'Posterize': lambda img, magnitude: posterize(img, magnitude),
    'Contrast': lambda img, magnitude: contrast(img, magnitude),
    'Color': lambda img, magnitude: color(img, magnitude),
    'Brightness': lambda img, magnitude: brightness(img, magnitude),
    'Sharpness': lambda img, magnitude: sharpness(img, magnitude),
    'Cutout': lambda img, magnitude: cutout(img, magnitude),
}


def apply_policy(img, policy):
    first_draw = random.random()
    if first_draw < policy[1]:
        if os.environ.get('DHSCC_DEBUG_AUG') and 'AutoContrast' in policy:
            print('[aug-debug] before', policy[0], policy, img.mode, img.size, flush=True)
        img = operations[policy[0]](img, policy[2])
        if os.environ.get('DHSCC_DEBUG_AUG') and 'AutoContrast' in policy:
            print('[aug-debug] after', policy[0], policy, img.mode, img.size, flush=True)
    second_draw = random.random()
    if second_draw < policy[4]:
        if os.environ.get('DHSCC_DEBUG_AUG') and 'AutoContrast' in policy:
            print('[aug-debug] before', policy[3], policy, img.mode, img.size, flush=True)
        img = operations[policy[3]](img, policy[5])
        if os.environ.get('DHSCC_DEBUG_AUG') and 'AutoContrast' in policy:
            print('[aug-debug] after', policy[3], policy, img.mode, img.size, flush=True)

    return img


def transform_matrix_offset_center(matrix, x, y):
    o_x = float(x) / 2 + 0.5
    o_y = float(y) / 2 + 0.5
    offset_matrix = np.array([[1, 0, o_x], [0, 1, o_y], [0, 0, 1]])
    reset_matrix = np.array([[1, 0, -o_x], [0, 1, -o_y], [0, 0, 1]])
    transform_matrix = offset_matrix @ matrix @ reset_matrix
    return transform_matrix


def _affine_transform_rgb(img, affine_matrix, offset):
    """Apply SciPy's default affine transform into caller-owned buffers."""
    output = np.empty_like(img)
    for channel_index in range(img.shape[2]):
        channel_output = np.empty(img.shape[:2], dtype=img.dtype)
        affine_transform(
            img[:, :, channel_index],
            affine_matrix,
            offset,
            output=channel_output,
        )
        output[:, :, channel_index] = channel_output
    return output


def shear_x(img, magnitude):
    img = np.array(img)
    magnitudes = np.linspace(-0.3, 0.3, 11)

    transform_matrix = np.array([[1, random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]), 0],
                                 [0, 1, 0],
                                 [0, 0, 1]])
    transform_matrix = transform_matrix_offset_center(transform_matrix, img.shape[0], img.shape[1])
    affine_matrix = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]
    img = _affine_transform_rgb(img, affine_matrix, offset)
    img = Image.fromarray(img)
    return img


def shear_y(img, magnitude):
    img = np.array(img)
    magnitudes = np.linspace(-0.3, 0.3, 11)

    transform_matrix = np.array([[1, 0, 0],
                                 [random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]), 1, 0],
                                 [0, 0, 1]])
    transform_matrix = transform_matrix_offset_center(transform_matrix, img.shape[0], img.shape[1])
    affine_matrix = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]
    img = _affine_transform_rgb(img, affine_matrix, offset)
    img = Image.fromarray(img)
    return img


def translate_x(img, magnitude):
    img = np.array(img)
    magnitudes = np.linspace(-150/331, 150/331, 11)

    transform_matrix = np.array([[1, 0, 0],
                                 [0, 1, img.shape[1]*random.uniform(magnitudes[magnitude], magnitudes[magnitude+1])],
                                 [0, 0, 1]])
    transform_matrix = transform_matrix_offset_center(transform_matrix, img.shape[0], img.shape[1])
    affine_matrix = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]
    img = _affine_transform_rgb(img, affine_matrix, offset)
    img = Image.fromarray(img)
    return img


def translate_y(img, magnitude):
    img = np.array(img)
    magnitudes = np.linspace(-150/331, 150/331, 11)

    transform_matrix = np.array([[1, 0, img.shape[0]*random.uniform(magnitudes[magnitude], magnitudes[magnitude+1])],
                                 [0, 1, 0],
                                 [0, 0, 1]])
    transform_matrix = transform_matrix_offset_center(transform_matrix, img.shape[0], img.shape[1])
    affine_matrix = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]
    img = _affine_transform_rgb(img, affine_matrix, offset)
    img = Image.fromarray(img)
    return img


def rotate(img, magnitude):
    img = np.array(img)
    magnitudes = np.linspace(-30, 30, 11)
    theta = np.deg2rad(random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]))
    transform_matrix = np.array([[np.cos(theta), -np.sin(theta), 0],
                                 [np.sin(theta), np.cos(theta), 0],
                                 [0, 0, 1]])
    transform_matrix = transform_matrix_offset_center(transform_matrix, img.shape[0], img.shape[1])
    affine_matrix = transform_matrix[:2, :2]
    offset = transform_matrix[:2, 2]
    img = _affine_transform_rgb(img, affine_matrix, offset)
    img = Image.fromarray(img)
    return img


def auto_contrast(img, magnitude):
    # Pillow's native histogram path and the previous NumPy replacement both
    # hit native-memory faults in the long-lived WSL process.  Build the same
    # per-channel LUT from raw bytes so this operation stays in Python while
    # preserving ImageOps.autocontrast's default output exactly.
    # Materialize into a concrete indexed container immediately.  In the
    # unstable long-lived Pillow runtime, a later indexed access has observed
    # an iterator-like object here even though Image.tobytes normally returns
    # bytes.  bytearray preserves every byte while enforcing ownership and
    # subscriptability at this boundary.
    raw = bytearray(img.tobytes())
    bands = len(img.getbands())
    luts = []
    for band in range(bands):
        # With ImageOps.autocontrast's default cutoff=0 and ignore=None, the
        # histogram is used only to locate the lowest and highest populated
        # bins.  min/max over the interleaved channel bytes is exactly the
        # same operation and avoids a mutable nested histogram container.
        channel = bytes(raw[band::bands])
        lut = bytes(range(256))

        low = min(channel)
        high = max(channel)
        if low != high:
            scale = 255.0 / (high - low)
            offset = -low * scale
            # Keep LUT construction in Python-owned scalar memory.  Entering
            # NumPy here can surface stale native WRITEBACKIFCOPY corruption
            # left by the long-lived Pillow augmentation process.  int() plus
            # explicit clipping is ImageOps.autocontrast's exact default LUT.
            lut = bytes(
                max(0, min(255, int(value * scale + offset)))
                for value in range(256)
            )
        luts.append(lut)

    # Apply each channel LUT with bytes.translate and interleaved slice
    # assignment.  This is byte-for-byte the same mapping as the scalar loop
    # but avoids the long Python per-pixel mutation path implicated by the
    # latest fault.
    output = bytearray(len(raw))
    for band in range(bands):
        channel = bytes(raw[band::bands])
        output[band::bands] = channel.translate(luts[band])

    # Construct a fresh Pillow image from immutable packed bytes.  This avoids
    # both NumPy's array interface and any in-place writeback to ``img``.
    return Image.frombytes(img.mode, img.size, bytes(output))


def invert(img, magnitude):
    img = ImageOps.invert(img)
    return img


def equalize(img, magnitude):
    # Avoid Pillow's native histogram path for the same WSL runtime stability
    # reason as auto_contrast(), while preserving ImageOps.equalize's exact
    # per-channel integer LUT construction.
    array = np.array(img, dtype=np.uint8, copy=True)
    channels = array[..., None] if array.ndim == 2 else array
    point_lut = []

    for channel_index in range(channels.shape[-1]):
        channel = channels[..., channel_index]
        histogram = np.bincount(channel.reshape(-1), minlength=256)
        populated_counts = histogram[histogram != 0]
        lut = np.arange(256, dtype=np.uint8)

        if populated_counts.size > 1:
            step = int((populated_counts.sum() - populated_counts[-1]) // 255)
            if step:
                # The scalar Pillow algorithm uses the histogram prefix sum
                # before each bin.  Compute the identical integer sequence in
                # one vectorized pass, avoiding mutable output-array indexing.
                prefix = np.concatenate(
                    (np.zeros(1, dtype=np.int64), np.cumsum(histogram[:-1], dtype=np.int64))
                )
                lut = np.clip((step // 2 + prefix) // step, 0, 255).astype(np.uint8)

        point_lut.extend(lut.tolist())

    return img.point(point_lut)


def solarize(img, magnitude):
    magnitudes = np.linspace(0, 256, 11)
    threshold = random.uniform(magnitudes[magnitude], magnitudes[magnitude+1])
    # Match Pillow's per-value LUT exactly without entering Image.point(),
    # whose native binding can fail after long WSL AutoAugment workloads.
    array = np.array(img, dtype=np.uint8, copy=True)
    output = np.where(array < threshold, array, 255 - array).astype(np.uint8)
    return Image.fromarray(output, mode=img.mode)


def posterize(img, magnitude):
    magnitudes = np.linspace(4, 8, 11)
    img = ImageOps.posterize(img, int(round(random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]))))
    return img


def contrast(img, magnitude):
    magnitudes = np.linspace(0.1, 1.9, 11)
    img = ImageEnhance.Contrast(img).enhance(random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]))
    return img


def color(img, magnitude):
    magnitudes = np.linspace(0.1, 1.9, 11)
    img = ImageEnhance.Color(img).enhance(random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]))
    return img


def brightness(img, magnitude):
    magnitudes = np.linspace(0.1, 1.9, 11)
    factor = random.uniform(magnitudes[magnitude], magnitudes[magnitude+1])
    # Pillow's blend core evaluates brightness with float32 multiplication,
    # truncates toward zero, and saturates at 255.  Build that exact 256-value
    # mapping once and apply it with point(); unlike the previous frombytes
    # workaround, this does not mutate an image whose storage may be shared
    # with an array-backed input buffer.
    values = np.arange(256, dtype=np.float32)
    lut = np.clip(
        values * np.float32(factor),
        0,
        255,
    ).astype(np.uint8).tolist()
    return img.point(lut * len(img.getbands()))


def sharpness(img, magnitude):
    magnitudes = np.linspace(0.1, 1.9, 11)
    img = ImageEnhance.Sharpness(img).enhance(random.uniform(magnitudes[magnitude], magnitudes[magnitude+1]))
    return img


def cutout(org_img, magnitude=None):
    img = np.array(img)

    magnitudes = np.linspace(0, 60/331, 11)

    img = np.copy(org_img)
    mask_val = img.mean()

    if magnitude is None:
        mask_size = 16
    else:
        mask_size = int(round(img.shape[0]*random.uniform(magnitudes[magnitude], magnitudes[magnitude+1])))
    top = np.random.randint(0 - mask_size//2, img.shape[0] - mask_size)
    left = np.random.randint(0 - mask_size//2, img.shape[1] - mask_size)
    bottom = top + mask_size
    right = left + mask_size

    if top < 0:
        top = 0
    if left < 0:
        left = 0

    img[top:bottom, left:right, :].fill(mask_val)

    img = Image.fromarray(img)

    return img
