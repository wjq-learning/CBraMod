import argparse
import os
import random
from timeit import default_timer as timer

import numpy as np
import torch

from datasets import (
    faced_dataset, seedv_dataset, physio_dataset, shu_dataset, isruc_dataset,
    chb_dataset, speech_dataset, mumtaz_dataset, seedvig_dataset, stress_dataset,
    tuev_dataset, tuab_dataset, bciciv2a_dataset
)
from finetune_trainer import Trainer
from models import (
    model_for_faced, model_for_seedv, model_for_physio, model_for_shu,
    model_for_isruc, model_for_chb, model_for_speech, model_for_mumtaz,
    model_for_seedvig, model_for_stress, model_for_tuev, model_for_tuab,
    model_for_bciciv2a
)


# Registry mapping dataset name -> (dataset_module, model_module, task_type)
DATASET_REGISTRY = {
    'FACED':            (faced_dataset,    model_for_faced,    'multiclass'),
    'SEED-V':           (seedv_dataset,    model_for_seedv,    'multiclass'),
    'PhysioNet-MI':     (physio_dataset,   model_for_physio,   'multiclass'),
    'SHU-MI':           (shu_dataset,      model_for_shu,      'binaryclass'),
    'ISRUC':            (isruc_dataset,    model_for_isruc,    'multiclass'),
    'CHB-MIT':          (chb_dataset,      model_for_chb,      'binaryclass'),
    'BCIC2020-3':       (speech_dataset,   model_for_speech,   'multiclass'),
    'Mumtaz2016':       (mumtaz_dataset,   model_for_mumtaz,   'binaryclass'),
    'SEED-VIG':         (seedvig_dataset,  model_for_seedvig,  'regression'),
    'MentalArithmetic': (stress_dataset,   model_for_stress,   'binaryclass'),
    'TUEV':             (tuev_dataset,     model_for_tuev,     'multiclass'),
    'TUAB':             (tuab_dataset,     model_for_tuab,     'binaryclass'),
    'BCIC-IV-2a':       (bciciv2a_dataset, model_for_bciciv2a, 'multiclass'),
}


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    print(f"[SEED] All RNGs locked to seed={seed} (PyTorch, CUDA, NumPy, Python, cuDNN deterministic=True)")


def log_environment_and_paths(params):
    print("\n" + "=" * 70)
    print("[MAIN] CBraMod Fine-Tuning Pipeline — Diagnostic Startup")
    print("=" * 70)

    print("[CONFIG] Parsed Arguments:")
    for k, v in vars(params).items():
        print(f"         • {k:<24}: {v}")

    print("\n[SYSTEM] Hardware & CUDA Check:")
    print(f"         • PyTorch version         : {torch.__version__}")
    print(f"         • CUDA available          : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        num_gpus = torch.cuda.device_count()
        print(f"         • GPU count               : {num_gpus}")
        if params.cuda >= num_gpus:
            raise ValueError(
                f"[ERROR] Requested --cuda {params.cuda}, but only {num_gpus} GPU(s) detected (valid indices: 0..{num_gpus - 1})."
            )
        props = torch.cuda.get_device_properties(params.cuda)
        print(f"         • Active GPU (--cuda {params.cuda})  : {props.name} ({props.total_memory / (1024 ** 3):.2f} GB VRAM)")
    else:
        raise RuntimeError("[ERROR] CUDA is not available. This script requires a CUDA-enabled GPU.")

    print("\n[PATHS] Pre-flight Directory/File Check:")
    ds_exists = os.path.exists(params.datasets_dir)
    print(f"         • datasets_dir            : {params.datasets_dir} [{'OK' if ds_exists else 'MISSING!'}]")
    if params.use_pretrained_weights:
        fw_exists = os.path.isfile(params.foundation_dir)
        print(f"         • foundation_dir          : {params.foundation_dir} [{'OK' if fw_exists else 'MISSING!'}]")
    else:
        print(f"         • foundation_dir          : SKIPPED (use_pretrained_weights=False)")
    print(f"         • model_dir (save target) : {params.model_dir} [{'EXISTS' if os.path.isdir(params.model_dir) else 'WILL CREATE'}]")
    print("=" * 70 + "\n")


def main():
    parser = argparse.ArgumentParser(description='Big model downstream')
    parser.add_argument('--seed', type=int, default=3407, help='random seed (default: 0)')
    parser.add_argument('--cuda', type=int, default=0, help='cuda number (default: 1)')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs (default: 5)')
    parser.add_argument('--batch_size', type=int, default=64, help='batch size for training (default: 32)')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate (default: 1e-3)')
    parser.add_argument('--weight_decay', type=float, default=5e-2, help='weight decay (default: 1e-2)')
    parser.add_argument('--optimizer', type=str, default='AdamW', help='optimizer (AdamW, SGD)')
    parser.add_argument('--clip_value', type=float, default=1, help='clip_value')
    parser.add_argument('--dropout', type=float, default=0.1, help='dropout')
    parser.add_argument('--classifier', type=str, default='all_patch_reps',
                        help='[all_patch_reps, all_patch_reps_twolayer, '
                             'all_patch_reps_onelayer, avgpooling_patch_reps]')

    """############ Downstream dataset settings ############"""
    parser.add_argument('--downstream_dataset', type=str, default='MentalArithmetic',
                        help='[FACED, SEED-V, PhysioNet-MI, SHU-MI, ISRUC, CHB-MIT, BCIC2020-3, Mumtaz2016, '
                             'SEED-VIG, MentalArithmetic, TUEV, TUAB, BCIC-IV-2a]')
    parser.add_argument('--datasets_dir', type=str,
                        default='/data/datasets/BigDownstream/mental-arithmetic/processed',
                        help='datasets_dir')
    parser.add_argument('--num_of_classes', type=int, default=2, help='number of classes')
    parser.add_argument('--model_dir', type=str, default='/data/wjq/models_weights/Big/BigFaced', help='model_dir')
    """############ Downstream dataset settings ############"""

    parser.add_argument('--num_workers', type=int, default=16, help='num_workers')
    parser.add_argument('--label_smoothing', type=float, default=0.1, help='label_smoothing')
    parser.add_argument('--multi_lr', type=bool, default=True,
                        help='multi_lr')  # set different learning rates for different modules
    parser.add_argument('--frozen', type=bool, default=False, help='frozen')
    parser.add_argument('--use_pretrained_weights', type=bool, default=True, help='use_pretrained_weights')
    parser.add_argument('--foundation_dir', type=str,
                        default='pretrained_weights/pretrained_weights.pth',
                        help='foundation_dir')

    params = parser.parse_args()
    total_start = timer()

    # 1. Print full config & check hardware/paths
    log_environment_and_paths(params)

    # 2. Set reproducibility seeds & active GPU
    setup_seed(params.seed)
    torch.cuda.set_device(params.cuda)
    print(f"[MAIN] Active CUDA device set to: cuda:{params.cuda}")

    # 3. Validate & route dataset
    if params.downstream_dataset not in DATASET_REGISTRY:
        raise ValueError(
            f"[ERROR] Unknown downstream_dataset '{params.downstream_dataset}'. "
            f"Valid choices: {list(DATASET_REGISTRY.keys())}"
        )

    dataset_mod, model_mod, task_type = DATASET_REGISTRY[params.downstream_dataset]
    print(f"\n[ROUTE] Selected dataset : {params.downstream_dataset}")
    print(f"        • Dataset module : {dataset_mod.__name__}")
    print(f"        • Model module   : {model_mod.__name__}")
    print(f"        • Task mode      : {task_type}")

    # 4. Load dataset & build DataLoaders
    print("\n[STEP 1/4] Loading dataset and building DataLoaders...")
    t0 = timer()
    load_dataset = dataset_mod.LoadDataset(params)
    data_loader = load_dataset.get_data_loader()
    print(f"[STEP 1/4] Dataset loaded in {timer() - t0:.2f}s:")
    for split_name, loader in data_loader.items():
        print(f"           • {split_name:<6}: {len(loader.dataset):,} samples | {len(loader)} batches (batch_size={loader.batch_size})")

    # 5. Build model
    print("\n[STEP 2/4] Instantiating model...")
    t0 = timer()
    model = model_mod.Model(params)
    print(f"[STEP 2/4] Model instantiated in {timer() - t0:.2f}s.")

    # 6. Build Trainer
    print("\n[STEP 3/4] Initializing Trainer...")
    trainer = Trainer(params, data_loader, model)

    # 7. Run training loop
    print(f"\n[STEP 4/4] Starting training via trainer.train_for_{task_type}()...")
    train_fn = getattr(trainer, f"train_for_{task_type}")
    train_fn()

    total_mins = (timer() - total_start) / 60
    print("\n" + "=" * 70)
    print(f"[MAIN] Done!!!!! Total wall-clock time: {total_mins:.2f} mins")
    print("=" * 70)


if __name__ == '__main__':
    main()
