"""Read frame assets from the current KITTI cache or the legacy review cache."""
from pathlib import Path

import numpy as np


def load_points(root, stem):
    root, stem = Path(root), str(stem)
    binary = root / 'training' / 'velodyne' / f'{stem}.bin'
    if binary.exists():
        points = np.fromfile(binary, dtype='<f4')
        if points.size % 4:
            raise ValueError(f'Invalid KITTI point file: {binary}')
        return points.reshape(-1, 4)
    legacy = root / 'points' / f'{stem}.npz'
    if legacy.exists():
        with np.load(legacy, allow_pickle=False) as stored:
            return np.asarray(stored['points'])
    raise FileNotFoundError(f'Point cloud not prepared for frame {stem}')


def image_path(root, stem):
    root, stem = Path(root), str(stem)
    kitti = root / 'training' / 'image_2' / f'{stem}.png'
    if kitti.exists():
        return kitti
    legacy = root / 'images' / f'{stem}.jpg'
    if legacy.exists():
        return legacy
    raise FileNotFoundError(f'Image not prepared for frame {stem}')
