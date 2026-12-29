import os
import random
import lmdb
import pickle
import numpy as np
import torch
from scipy import signal
from torch.utils.data import Dataset, DataLoader
from utils.util import to_tensor


class CustomDataset(Dataset):
    def __init__(
            self,
            data_dir,
            mode='train',
    ):
        super(CustomDataset, self).__init__()
        self.x_path = os.path.join(data_dir, f'{mode}_X.npy')
        self.y_path = os.path.join(data_dir, f'{mode}_y.npy')
        # Read only the shape header; open the memmap lazily inside each worker
        self._length = np.load(self.y_path, mmap_mode='r').shape[0]
        self.X = None
        self.y = None

    def _init_memmap(self):
        if self.X is None:
            self.X = np.load(self.x_path, mmap_mode='r')
            self.y = np.load(self.y_path, mmap_mode='r')

    def __len__(self):
        return self._length

    def __getitem__(self, idx):
        self._init_memmap()
        # Data is already reshaped to (16, 10, 200) and divided by 100 in pack_tuab_memmap.py
        # .copy() gives PyTorch a writable, contiguous array
        x_data = torch.from_numpy(self.X[idx].copy())
        y_label = torch.tensor(self.y[idx], dtype=torch.float32)
        return x_data, y_label


class LoadDataset(object):
    def __init__(self, params):
        self.params = params
        self.datasets_dir = params.datasets_dir

    def get_data_loader(self):
        train_set = CustomDataset(self.datasets_dir, mode='train')
        val_set = CustomDataset(self.datasets_dir, mode='val')
        test_set = CustomDataset(self.datasets_dir, mode='test')
        print(len(train_set), len(val_set), len(test_set))
        print(len(train_set) + len(val_set) + len(test_set))

        loader_kwargs = dict(
            batch_size=self.params.batch_size,
            num_workers=4,            # drop to 2 if system RAM climbs
            prefetch_factor=2,
            persistent_workers=True,  # avoids Windows worker respawn every epoch
            pin_memory=True,          # drop if Shared GPU Memory grows on Windows
        )

        data_loader = {
            'train': DataLoader(
                train_set,
                shuffle=True,
                **loader_kwargs,
            ),
            'val': DataLoader(
                val_set,
                shuffle=False,
                **loader_kwargs,
            ),
            'test': DataLoader(
                test_set,
                shuffle=False,
                **loader_kwargs,
            ),
        }
        return data_loader