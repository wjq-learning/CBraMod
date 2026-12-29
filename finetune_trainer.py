import copy
import os
from timeit import default_timer as timer

import numpy as np
import torch
from torch.nn import CrossEntropyLoss, BCEWithLogitsLoss, MSELoss
from tqdm import tqdm

from finetune_evaluator import Evaluator


class Trainer(object):
    def __init__(self, params, data_loader, model):
        print("\n" + "=" * 70)
        print("[INIT] Setting up Trainer")
        print("=" * 70)

        self.params = params
        self.data_loader = data_loader

        self.val_eval = Evaluator(params, self.data_loader['val'])
        self.test_eval = Evaluator(params, self.data_loader['test'])

        self.model = model.cuda()
        print(f"[INIT] Model moved to device: {next(self.model.parameters()).device}")

        # --- Mixed Precision Setup ---
        self.use_amp = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        print(f"[INIT] Mixed Precision (bfloat16 AMP): {'ENABLED' if self.use_amp else 'DISABLED (fallback to FP32)'}")

        # --- Loss Function Setup ---
        if self.params.downstream_dataset in ['FACED', 'SEED-V', 'PhysioNet-MI', 'ISRUC', 'BCIC2020-3', 'TUEV', 'BCIC-IV-2a']:
            self.criterion = CrossEntropyLoss(label_smoothing=self.params.label_smoothing).cuda()
            print(f"[INIT] Loss: CrossEntropyLoss (label_smoothing={self.params.label_smoothing})")
        elif self.params.downstream_dataset in ['SHU-MI', 'CHB-MIT', 'Mumtaz2016', 'MentalArithmetic', 'TUAB']:
            self.criterion = BCEWithLogitsLoss().cuda()
            print(f"[INIT] Loss: BCEWithLogitsLoss (binary classification on '{self.params.downstream_dataset}')")
        elif self.params.downstream_dataset == 'SEED-VIG':
            self.criterion = MSELoss().cuda()
            print(f"[INIT] Loss: MSELoss (regression on '{self.params.downstream_dataset}')")
        else:
            raise ValueError(f"[INIT] Unknown dataset for loss selection: {self.params.downstream_dataset}")

        self.best_model_states = None

        # --- Parameter Splitting & Freezing Diagnostics ---
        backbone_params = []
        other_params = []
        backbone_count = 0
        other_count = 0

        for name, param in self.model.named_parameters():
            if "backbone" in name:
                backbone_params.append(param)
                backbone_count += param.numel()
                if params.frozen:
                    param.requires_grad = False
                else:
                    param.requires_grad = True
            else:
                other_params.append(param)
                other_count += param.numel()

        total_params = backbone_count + other_count
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)

        print(f"[INIT] Parameter Summary:")
        print(f"       • Backbone params : {backbone_count:,} ({'FROZEN' if params.frozen else 'TRAINABLE'})")
        print(f"       • Head/Other params: {other_count:,} (TRAINABLE)")
        print(f"       • Total params    : {total_params:,} | Trainable: {trainable_params:,} ({100.0 * trainable_params / total_params:.2f}%)")

        # --- Optimizer Setup ---
        if self.params.optimizer == 'AdamW':
            if self.params.multi_lr:
                head_lr = 0.001 * (self.params.batch_size / 256) ** 0.5
                self.optimizer = torch.optim.AdamW([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': head_lr}
                ], weight_decay=self.params.weight_decay)
                print(f"[INIT] Optimizer: AdamW (multi_lr=True)")
                print(f"       • Group 0 (backbone) LR: {self.params.lr:.6e}")
                print(f"       • Group 1 (head)     LR: {head_lr:.6e}")
            else:
                self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.params.lr,
                                                   weight_decay=self.params.weight_decay)
                print(f"[INIT] Optimizer: AdamW (multi_lr=False) | LR: {self.params.lr:.6e}")
        else:
            if self.params.multi_lr:
                head_lr = self.params.lr * 5
                self.optimizer = torch.optim.SGD([
                    {'params': backbone_params, 'lr': self.params.lr},
                    {'params': other_params, 'lr': head_lr}
                ], momentum=0.9, weight_decay=self.params.weight_decay)
                print(f"[INIT] Optimizer: SGD (multi_lr=True)")
                print(f"       • Group 0 (backbone) LR: {self.params.lr:.6e}")
                print(f"       • Group 1 (head)     LR: {head_lr:.6e}")
            else:
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.params.lr, momentum=0.9,
                                                 weight_decay=self.params.weight_decay)
                print(f"[INIT] Optimizer: SGD (multi_lr=False) | LR: {self.params.lr:.6e}")

        # --- Scheduler & DataLoader Diagnostics ---
        self.data_length = len(self.data_loader['train'])
        total_steps = self.params.epochs * self.data_length
        self.optimizer_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-6
        )
        print(f"[INIT] DataLoaders: train={len(self.data_loader['train'])} batches | "
              f"val={len(self.data_loader['val'])} batches | test={len(self.data_loader['test'])} batches")
        print(f"[INIT] Scheduler: CosineAnnealingLR (T_max={total_steps} steps, eta_min=1e-6)")
        print(f"[INIT] Gradient Clipping: {'max_norm=' + str(self.params.clip_value) if self.params.clip_value > 0 else 'Disabled'}")
        print(f"[INIT] Checkpoint dir: {self.params.model_dir}")
        print("=" * 70 + "\n")
        print(self.model)

    def _log_batch_diagnostics(self, epoch, batch_idx, x, y, pred, loss, grad_norm_before, grad_norm_after):
        """Prints a detailed snapshot of what happens inside a single forward/backward step."""
        print("\n" + "-" * 60)
        print(f"[TRACE] Epoch {epoch + 1}, Batch {batch_idx + 1} — Step-by-Step Snapshot")
        print("-" * 60)
        print(f"  1. Input (x)  : shape={tuple(x.shape)}, dtype={x.dtype}, device={x.device}")
        print(f"                  min={x.min().item():.4f}, max={x.max().item():.4f}, mean={x.mean().item():.4f}, std={x.std().item():.4f}")
        print(f"  2. Target (y) : shape={tuple(y.shape)}, dtype={y.dtype}, unique_vals={torch.unique(y).tolist()[:10]}")
        print(f"  3. Pred (out) : shape={tuple(pred.shape)}, dtype={pred.dtype}")
        print(f"                  min={pred.min().item():.4f}, max={pred.max().item():.4f}, mean={pred.mean().item():.4f}")
        print(f"  4. Loss       : {loss.item():.6f}")
        if self.params.clip_value > 0:
            print(f"  5. Grad Norm  : before_clip={grad_norm_before:.4f} -> after_clip={grad_norm_after:.4f} (limit={self.params.clip_value})")
        else:
            print(f"  5. Grad Norm  : {grad_norm_before:.4f} (clipping disabled)")
        if torch.cuda.is_available():
            mem_alloc = torch.cuda.memory_allocated() / (1024 ** 2)
            mem_max = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(f"  6. GPU Memory : allocated={mem_alloc:.1f} MB | peak={mem_max:.1f} MB")
        print("-" * 60)

    def _compute_total_grad_norm(self):
        """Computes the L2 norm of all gradients currently stored in trainable parameters."""
        total_norm_sq = 0.0
        for p in self.model.parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm_sq += param_norm.item() ** 2
        return total_norm_sq ** 0.5

    def _get_lr_string(self):
        """Formats learning rates for all optimizer parameter groups."""
        optim_state = self.optimizer.state_dict()
        lrs = [f"G{i}={pg['lr']:.6f}" for i, pg in enumerate(optim_state['param_groups'])]
        return ", ".join(lrs)

    def _save_best_so_far(self):
        """Immediately persists the best model checkpoint to disk so early stops don't lose progress."""
        os.makedirs(self.params.model_dir, exist_ok=True)
        ckpt_path = os.path.join(self.params.model_dir, "best_so_far.pth")
        torch.save(self.model.state_dict(), ckpt_path)
        print(f"  >>> [CHECKPOINT] Updated {ckpt_path}")

    def train_for_multiclass(self):
        f1_best = 0
        kappa_best = 0
        acc_best = 0
        cm_best = None
        best_f1_epoch = 0

        print("[START] Multiclass training loop initiated.")
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []

            for batch_idx, (x, y) in enumerate(tqdm(self.data_loader['train'], mininterval=10)):
                self.optimizer.zero_grad(set_to_none=True)
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    pred = self.model(x)
                    if self.params.downstream_dataset == 'ISRUC':
                        loss = self.criterion(pred.transpose(1, 2), y)
                    else:
                        loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.item())

                grad_norm_before = self._compute_total_grad_norm()
                grad_norm_after = grad_norm_before
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    grad_norm_after = self._compute_total_grad_norm()

                # Trace the very first batch of Epoch 1
                if epoch == 0 and batch_idx == 0:
                    self._log_batch_diagnostics(epoch, batch_idx, x, y, pred, loss, grad_norm_before, grad_norm_after)

                self.optimizer.step()
                self.optimizer_scheduler.step()

            with torch.no_grad():
                acc, kappa, f1, cm = self.val_eval.get_metrics_for_multiclass(self.model)
                print(
                    f"\nEpoch {epoch + 1}/{self.params.epochs} : "
                    f"Loss(mean={np.mean(losses):.5f}, min={np.min(losses):.5f}, max={np.max(losses):.5f}), "
                    f"acc: {acc:.5f}, kappa: {kappa:.5f}, f1: {f1:.5f}, "
                    f"LR: [{self._get_lr_string()}], Time: {(timer() - start_time) / 60:.2f} mins"
                )
                print("Confusion Matrix (Val):\n", cm)

                if kappa > kappa_best:
                    print(f"  >>> [NEW BEST] Val kappa improved ({kappa_best:.5f} -> {kappa:.5f})! Snapshotting weights...")
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    kappa_best = kappa
                    f1_best = f1
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
                    self._save_best_so_far()
                else:
                    print(f"  ... Val kappa ({kappa:.5f}) did not beat best ({kappa_best:.5f} from epoch {best_f1_epoch}).")

        print(f"\n[RESTORE] Loading best model weights from Epoch {best_f1_epoch} (Val kappa={kappa_best:.5f})...")
        self.model.load_state_dict(self.best_model_states)

        with torch.no_grad():
            print("*************************** Test ************************")
            acc, kappa, f1, cm = self.test_eval.get_metrics_for_multiclass(self.model)
            print("*************************** Test Results ************************")
            print(f"Test Evaluation: acc: {acc:.5f}, kappa: {kappa:.5f}, f1: {f1:.5f}")
            print("Confusion Matrix (Test):\n", cm)

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
                print(f"[SAVE] Created directory: {self.params.model_dir}")

            model_path = os.path.join(
                self.params.model_dir,
                f"epoch{best_f1_epoch}_acc_{acc:.5f}_kappa_{kappa:.5f}_f1_{f1:.5f}.pth"
            )
            torch.save(self.model.state_dict(), model_path)
            size_mb = os.path.getsize(model_path) / (1024 ** 2)
            print(f"[SAVE] Model saved to: {model_path} ({size_mb:.2f} MB)")

    def train_for_binaryclass(self):
        acc_best = 0
        roc_auc_best = 0
        pr_auc_best = 0
        cm_best = None
        best_f1_epoch = 0

        print("[START] Binary classification training loop initiated.")
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []

            for batch_idx, (x, y) in enumerate(tqdm(self.data_loader['train'], mininterval=10)):
                self.optimizer.zero_grad(set_to_none=True)
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    pred = self.model(x)
                    loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.item())

                grad_norm_before = self._compute_total_grad_norm()
                grad_norm_after = grad_norm_before
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    grad_norm_after = self._compute_total_grad_norm()

                # Trace the very first batch of Epoch 1
                if epoch == 0 and batch_idx == 0:
                    self._log_batch_diagnostics(epoch, batch_idx, x, y, pred, loss, grad_norm_before, grad_norm_after)

                self.optimizer.step()
                self.optimizer_scheduler.step()

            with torch.no_grad():
                acc, pr_auc, roc_auc, cm = self.val_eval.get_metrics_for_binaryclass(self.model)
                print(
                    f"\nEpoch {epoch + 1}/{self.params.epochs} : "
                    f"Loss(mean={np.mean(losses):.5f}, min={np.min(losses):.5f}, max={np.max(losses):.5f}), "
                    f"acc: {acc:.5f}, pr_auc: {pr_auc:.5f}, roc_auc: {roc_auc:.5f}, "
                    f"LR: [{self._get_lr_string()}], Time: {(timer() - start_time) / 60:.2f} mins"
                )
                print("Confusion Matrix (Val):\n", cm)

                if roc_auc > roc_auc_best:
                    print(f"  >>> [NEW BEST] Val roc_auc improved ({roc_auc_best:.5f} -> {roc_auc:.5f})! Snapshotting weights...")
                    best_f1_epoch = epoch + 1
                    acc_best = acc
                    pr_auc_best = pr_auc
                    roc_auc_best = roc_auc
                    cm_best = cm
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
                    self._save_best_so_far()
                else:
                    print(f"  ... Val roc_auc ({roc_auc:.5f}) did not beat best ({roc_auc_best:.5f} from epoch {best_f1_epoch}).")

        print(f"\n[RESTORE] Loading best model weights from Epoch {best_f1_epoch} (Val roc_auc={roc_auc_best:.5f})...")
        self.model.load_state_dict(self.best_model_states)

        with torch.no_grad():
            print("*************************** Test ************************")
            acc, pr_auc, roc_auc, cm = self.test_eval.get_metrics_for_binaryclass(self.model)
            print("*************************** Test Results ************************")
            print(f"Test Evaluation: acc: {acc:.5f}, pr_auc: {pr_auc:.5f}, roc_auc: {roc_auc:.5f}")
            print("Confusion Matrix (Test):\n", cm)

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
                print(f"[SAVE] Created directory: {self.params.model_dir}")

            model_path = os.path.join(
                self.params.model_dir,
                f"epoch{best_f1_epoch}_acc_{acc:.5f}_pr_{pr_auc:.5f}_roc_{roc_auc:.5f}.pth"
            )
            torch.save(self.model.state_dict(), model_path)
            size_mb = os.path.getsize(model_path) / (1024 ** 2)
            print(f"[SAVE] Model saved to: {model_path} ({size_mb:.2f} MB)")

    def train_for_regression(self):
        corrcoef_best = 0
        r2_best = 0
        rmse_best = 0
        best_r2_epoch = 0

        print("[START] Regression training loop initiated.")
        for epoch in range(self.params.epochs):
            self.model.train()
            start_time = timer()
            losses = []

            for batch_idx, (x, y) in enumerate(tqdm(self.data_loader['train'], mininterval=10)):
                self.optimizer.zero_grad(set_to_none=True)
                x = x.cuda(non_blocking=True)
                y = y.cuda(non_blocking=True)

                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=self.use_amp):
                    pred = self.model(x)
                    loss = self.criterion(pred, y)

                loss.backward()
                losses.append(loss.item())

                grad_norm_before = self._compute_total_grad_norm()
                grad_norm_after = grad_norm_before
                if self.params.clip_value > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.params.clip_value)
                    grad_norm_after = self._compute_total_grad_norm()

                # Trace the very first batch of Epoch 1
                if epoch == 0 and batch_idx == 0:
                    self._log_batch_diagnostics(epoch, batch_idx, x, y, pred, loss, grad_norm_before, grad_norm_after)

                self.optimizer.step()
                self.optimizer_scheduler.step()

            with torch.no_grad():
                corrcoef, r2, rmse = self.val_eval.get_metrics_for_regression(self.model)
                print(
                    f"\nEpoch {epoch + 1}/{self.params.epochs} : "
                    f"Loss(mean={np.mean(losses):.5f}, min={np.min(losses):.5f}, max={np.max(losses):.5f}), "
                    f"corrcoef: {corrcoef:.5f}, r2: {r2:.5f}, rmse: {rmse:.5f}, "
                    f"LR: [{self._get_lr_string()}], Time: {(timer() - start_time) / 60:.2f} mins"
                )

                if r2 > r2_best:
                    print(f"  >>> [NEW BEST] Val r2 improved ({r2_best:.5f} -> {r2:.5f})! Snapshotting weights...")
                    best_r2_epoch = epoch + 1
                    corrcoef_best = corrcoef
                    r2_best = r2
                    rmse_best = rmse
                    self.best_model_states = copy.deepcopy(self.model.state_dict())
                    self._save_best_so_far()
                else:
                    print(f"  ... Val r2 ({r2:.5f}) did not beat best ({r2_best:.5f} from epoch {best_r2_epoch}).")

        print(f"\n[RESTORE] Loading best model weights from Epoch {best_r2_epoch} (Val r2={r2_best:.5f})...")
        self.model.load_state_dict(self.best_model_states)

        with torch.no_grad():
            print("*************************** Test ************************")
            corrcoef, r2, rmse = self.test_eval.get_metrics_for_regression(self.model)
            print("*************************** Test Results ************************")
            print(f"Test Evaluation: corrcoef: {corrcoef:.5f}, r2: {r2:.5f}, rmse: {rmse:.5f}")

            if not os.path.isdir(self.params.model_dir):
                os.makedirs(self.params.model_dir)
                print(f"[SAVE] Created directory: {self.params.model_dir}")

            model_path = os.path.join(
                self.params.model_dir,
                f"epoch{best_r2_epoch}_corrcoef_{corrcoef:.5f}_r2_{r2:.5f}_rmse_{rmse:.5f}.pth"
            )
            torch.save(self.model.state_dict(), model_path)
            size_mb = os.path.getsize(model_path) / (1024 ** 2)
            print(f"[SAVE] Model saved to: {model_path} ({size_mb:.2f} MB)")
