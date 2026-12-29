import os, pickle

base = r"E:\NITA\Dataset\v3.0.1\edf\process_refine"
for split in ["train", "val", "test"]:
    files = os.listdir(os.path.join(base, split))
    print(f"{split}: {len(files)} files")

sample_path = os.path.join(base, "train", os.listdir(os.path.join(base, "train"))[0])
d = pickle.load(open(sample_path, "rb"))
print("Sample X shape:", d["X"].shape, "| Label y:", d["y"])