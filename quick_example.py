import torch
import torch.nn as nn
import torch.nn.functional as F
from einops.layers.torch import Rearrange
from models.cbramod import CBraMod


def stats(name, t):
    """Print tensor shape and basic distribution statistics."""
    print(f"  [{name}]")
    print(f"    shape : {tuple(t.shape)}")
    print(f"    stats : min={t.min().item():.4f}, max={t.max().item():.4f}, "
          f"mean={t.mean().item():.4f}, std={t.std().item():.4f}")


def count_params(module):
    return sum(p.numel() for p in module.parameters())


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== Device: {device} ===\n")

    # 1. Load model & pretrained weights
    model = CBraMod().to(device)
    model.load_state_dict(
        torch.load("pretrained_weights/pretrained_weights.pth", map_location=device)
    )
    model.proj_out = nn.Identity()  # remove pretraining reconstruction head
    model.eval()

    classifier = nn.Sequential(
        Rearrange("b c s p -> b (c s p)"),
        nn.Linear(22 * 4 * 200, 4 * 200),
        nn.ELU(),
        nn.Dropout(0.1),
        nn.Linear(4 * 200, 200),
        nn.ELU(),
        nn.Dropout(0.1),
        nn.Linear(200, 4),
    ).to(device)
    classifier.eval()

    print("=== 0. Parameter Breakdown ===")
    print(f"  PatchEmbedding : {count_params(model.patch_embedding):,}")
    print(f"  Encoder (12x)  : {count_params(model.encoder):,}")
    print(f"  CBraMod Total  : {count_params(model):,}")
    print(f"  Classifier Head: {count_params(classifier):,}\n")

    # 2. Mock EEG input: (batch=8, channels=22, patches=4 [4s @ 200Hz], points=200)
    mock_eeg = torch.randn((8, 22, 4, 200), device=device)

    with torch.no_grad():
        print("=== 1. Input Tensor ===")
        stats("mock_eeg (B, C, n, t)", mock_eeg)
        print()

        # 3. Step-by-step inside PatchEmbedding
        print("=== 2. PatchEmbedding (Dual-Branch Time + Frequency) ===")
        pe = model.patch_embedding
        bz, ch_num, patch_num, patch_size = mock_eeg.shape

        mask_x = mock_eeg.contiguous().view(bz, 1, ch_num * patch_num, patch_size)
        stats("reshaped for 2D conv", mask_x)

        t_emb = pe.proj_in(mask_x)
        t_emb = t_emb.permute(0, 2, 1, 3).contiguous().view(bz, ch_num, patch_num, pe.d_model)
        stats("time branch (proj_in)", t_emb)

        flat_x = mock_eeg.contiguous().view(bz * ch_num * patch_num, patch_size)
        spectral = torch.abs(torch.fft.rfft(flat_x, dim=-1, norm="forward"))
        spectral = spectral.contiguous().view(bz, ch_num, patch_num, 101)
        stats("FFT magnitude (rfft -> 101 bins)", spectral)

        f_emb = pe.spectral_proj(spectral)
        stats("freq branch (spectral_proj)", f_emb)

        fused = t_emb + f_emb
        stats("fused (time + freq)", fused)

        pos_emb = pe.positional_encoding(fused.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        stats("ACPE positional encoding (19x7 conv)", pos_emb)

        patch_out = fused + pos_emb
        stats("PatchEmbedding output", patch_out)
        print()

        # 4. Peek inside Layer 0 of the Criss-Cross Transformer
        print("=== 3. Inside Encoder Layer 0 (Criss-Cross Attention Split) ===")
        layer0 = model.encoder.layers[0]
        x_norm = layer0.norm1(patch_out)
        xs = x_norm[:, :, :, :100]   # first 100 dims -> Spatial
        xt = x_norm[:, :, :, 100:]   # second 100 dims -> Temporal
        print(f"  split x_norm {tuple(x_norm.shape)} -> xs {tuple(xs.shape)} | xt {tuple(xt.shape)}")

        xs_in = xs.transpose(1, 2).contiguous().view(bz * patch_num, ch_num, 100)
        xt_in = xt.contiguous().view(bz * ch_num, patch_num, 100)
        print(f"  spatial attn input  (B*n, C, 100) = {tuple(xs_in.shape)}  [attends across {ch_num} channels]")
        print(f"  temporal attn input (B*C, n, 100) = {tuple(xt_in.shape)}  [attends across {patch_num} time patches]\n")

        # 5. Run full 12-layer encoder
        print("=== 4. Full 12-Layer Encoder Output ===")
        feats = model.encoder(patch_out)
        stats("encoder output (feats)", feats)
        print()

        # 6. Classifier head -> logits -> probabilities -> predictions
        print("=== 5. Classifier Head & Predictions ===")
        flat_feats = classifier[0](feats)
        stats("flattened (Rearrange)", flat_feats)

        logits = classifier(feats)
        stats("raw logits (B, num_classes)", logits)

        probs = F.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

        print("\n  Sample-by-sample output:")
        for i in range(bz):
            p_str = ", ".join(f"{p:.3f}" for p in probs[i].tolist())
            print(f"    Trial {i}: logits={[round(v, 3) for v in logits[i].tolist()]}  "
                  f"-> probs=[{p_str}]  -> predicted class={preds[i].item()}")


if __name__ == "__main__":
    main()
