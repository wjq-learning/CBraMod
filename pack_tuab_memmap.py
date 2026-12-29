import os
import pickle
import numpy as np
from tqdm import tqdm

BASE = "/mnt/e/NITA/Dataset/v3.0.1/edf/process_refine"
OUT = "/mnt/e/NITA/Dataset/v3.0.1/edf/memmap_tuab"
os.makedirs(OUT, exist_ok=True)

for split in ["train", "val", "test"]:
    split_dir = os.path.join(BASE, split)
    files = sorted(f for f in os.listdir(split_dir) if f.endswith(".pkl"))
    n = len(files)
    print(f"Packing {split}: {n} files...")

    x_path = os.path.join(OUT, f"{split}_X.npy")
    y_path = os.path.join(OUT, f"{split}_y.npy")

    # Pre-allocate directly on disk (~1.6 GB for 13k samples; ~38 GB for 297k samples)
    X_mm = np.lib.format.open_memmap(x_path, mode="w+", dtype=np.float32, shape=(n, 16, 10, 200))
    y_mm = np.lib.format.open_memmap(y_path, mode="w+", dtype=np.float32, shape=(n,))

    for i, fname in enumerate(tqdm(files, desc=split)):
        with open(os.path.join(split_dir, fname), "rb") as f:
            d = pickle.load(f)
        X_mm[i] = d["X"].reshape(16, 10, 200) / 100.0
        y_mm[i] = float(d["y"])

    X_mm.flush()
    y_mm.flush()
    del X_mm, y_mm
    print(f"Saved {x_path} and {y_path}")
